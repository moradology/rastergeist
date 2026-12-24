import { MOSAIC_LIMITS, mosaicSceneBudget } from "./mosaic_limits.js";
import { HeaderPackClient, discoverHeaderPack, type HeaderPackOption, type PackCollection, type PackInstaller, type PackTrust, type RequestScope } from "./header-pack.js";
/**
 * Zero-dependency TypeScript STAC API client, deterministic item filter/deduplicator,
 * and builder for the `mosaic` option of `RastergeistClient.render()` (`js/rastergeist.js`).
 */

import {
  ORIGIN_SHIFT,
  WORLD,
  bounds3857ToBbox4326,
  epsg3857ToLonLat,
  lonLatTo3857Clamped as lonLatTo3857,
} from "../geo/mercator.js";

// Shared Web Mercator math (`js/geo/mercator.js`), re-exported as part of this module's API.
export { bounds3857ToBbox4326, epsg3857ToLonLat, lonLatTo3857 };

export const EARTH_SEARCH_V1_ENDPOINT =
  "https://earth-search.aws.element84.com/v1/search";

const EARTH_RADIUS_KM = 6378.137;

// Scene selection: samples over the viewport, and the smallest share of it worth one more scene.
// In fillViewport mode we sample 4x finer (~2x per axis) so narrow UTM-seam sliver scenes are not skipped.
const VIEW_SAMPLES = 7000;
const VIEW_SAMPLES_FILL = 28000;
const VIEW_MIN_GAIN = 0.0006;
const GRID_CELL_SAMPLES = 1024;
const GRID_CELL_MIN_GAIN = 0.02;
const CLOUD_HALF_WEIGHT = 8;
const AGE_HALF_WEIGHT_DAYS = 20;
const EQUIVALENT_GAIN = 0.98;
const VAGUE_NODATA_PERCENT = 20;

// Gap-fill discovery: viewport samples, the uncovered share that justifies a follow-up,
// the most points it queries, and how long a failed follow-up is left alone before a retry.
const GAP_SAMPLES = 4096;
const GAP_MAX_POINTS = 128;
const GAP_RETRY_MS = 30000;
// The follow-up's page shrinks with the uncovered share, down to this many items.
const GAP_MIN_LIMIT = 16;
const GAP_LIMIT_EXPONENT = 1.25;
// Adaptive "clear enough" threshold: the first page's clearest fifth, held within these bounds.
const GAP_CLOUD_QUANTILE = 0.2;
const GAP_CLOUD_MIN = 5;
const GAP_CLOUD_MAX = 20;
const GAP_CLOUD_UNKNOWN = 15;
// Under "cloud", a scene this many days older than the newest is worth half as much.
const CLOUD_AGE_HALF_WEIGHT_DAYS = 3650;
const DAY_MS = 86400000;

/** Max painter scenes per mosaic; mirrors `MAX_MOSAIC_SCENES` in `js/rastergeist.js`. */
export const MAX_MOSAIC_SCENES = 1024;
/** Max band inputs per mosaic scene; mirrors `MAX_SOURCES` in `js/rastergeist.js`. */
export const MAX_SCENE_INPUTS = 16;

export interface RasterBandInfo {
  nodata?: number | string | null;
  data_type?: string;
  spatial_resolution?: number;
  scale?: number;
  offset?: number;
  unit?: string;
}

export interface StacAsset {
  href: string;
  type?: string;
  title?: string;
  roles?: string[];
  "raster:bands"?: RasterBandInfo[];
  [key: string]: unknown;
}

export interface StacItemProperties {
  datetime?: string | null;
  start_datetime?: string;
  end_datetime?: string;
  "eo:cloud_cover"?: number;
  "grid:code"?: string;
  "proj:epsg"?: number;
  "proj:code"?: string;
  [key: string]: unknown;
}

export interface StacItem {
  id: string;
  type?: "Feature";
  bbox?: readonly number[];
  geometry?: unknown;
  properties: StacItemProperties;
  assets: Record<string, StacAsset>;
  collection?: string;
}

export interface StacFeatureCollection {
  complete?: boolean;
  revision?: string;
  type: "FeatureCollection";
  features: StacItem[];
  links?: Array<{ rel?: string; href?: string; [key: string]: unknown }>;
  context?: {
    matched?: number;
    returned?: number;
    limit?: number;
  };
  numberMatched?: number;
  numberReturned?: number;
}

export interface StacSearchRequest {
  collections?: string[];
  bbox?: [number, number, number, number];
  /** GeoJSON geometry results must intersect (mutually exclusive with `bbox`). */
  intersects?: { type: string; coordinates: unknown };
  datetime?: string;
  limit?: number;
  ids?: string[];
  query?: Record<string, Record<string, unknown>>;
  sortby?: Array<{ field: string; direction: "asc" | "desc" }>;
}

export interface StacDateRange {
  start?: string | Date;
  end?: string | Date;
}

export interface StacMosaicFilter {
  /** Maximum acceptable `eo:cloud_cover` percentage (0..100, inclusive). */
  maxCloudCover?: number;
  /** Inclusive datetime window for `properties.datetime`. A date-only `end` includes that whole UTC day. Compared to the microsecond. */
  dateRange?: StacDateRange;
  /** Priority criterion: `"cloud"` (lowest cloud cover on top) or `"newest"` (most recent on top). */
  sortBy?: "cloud" | "newest";
  /**
   * Drop redundant scenes (default: true): per `properties["grid:code"]`, keep the best item
   * plus any that add footprint (complementary partial swaths). With `coverageBounds3857`,
   * items that have a `geometry` are instead chosen across all grid cells to cover that area.
   * `false` keeps every matching item.
   */
  dedupeByGridCode?: boolean;
  /** Keep even a single extra sampled cell and measure the selected footprint union. */
  fillViewport?: boolean;
  /**
   * EPSG:3857 area to cover when dropping redundant scenes (`buildVisibleMosaic` sets it to
   * the viewport). Scenes are chosen to cover it with as few as possible.
   */
  coverageBounds3857?: readonly [number, number, number, number];
  /** Maximum number of scenes to retain after filtering and deduplication. */
  maxScenes?: number;
  /** Asset keys that must exist on every kept item (e.g. `["red", "nir"]`). */
  requiredAssets?: readonly string[];
  /** Require HTTPS URLs and GeoTIFF/COG asset types for required assets (default: true). */
  requireCogHttps?: boolean;
}

export interface MosaicInputSpec {
  url: string;
  band?: number;
  revision?: string;
  assetKey: string;
  scale: number;
  addOffset: number;
  offset: number;
  nodata: number | string | null;
}

export interface MosaicSceneSpec {
  /** Per-band COG inputs ordered to match formula indices `0..N-1`. */
  inputs: MosaicInputSpec[];
  /** EPSG:3857 envelope `[minX, minY, maxX, maxY]` used by the engine for off-screen scene culling. */
  bounds3857?: [number, number, number, number];
  /** STAC item identifier, unique within its collection. */
  id: string;
  /** STAC collection identifier, when supplied by the item. */
  collection?: string;
  /** Native CRS EPSG code (e.g. `32610`, `32611`), if declared on the STAC item. */
  epsg: number | null;
  /** Cloud cover percentage from `eo:cloud_cover`, if present. */
  cloudCover: number | null;
  /** ISO-8601 acquisition timestamp from `properties.datetime`, if present. */
  datetime: string | null;
  /** Grid cell code from `properties["grid:code"]` (e.g. `MGRS-10SGH`), if present. */
  gridCode: string | null;
  /** 0-based painter's order index (`0` = bottom, `scenes.length - 1` = top). */
  painterOrder: number;
  /** First `raster:bands` entry extracted for each bound asset key. */
  rasterBands: Record<string, RasterBandInfo | null>;
}

/** One band input of a client mosaic scene (`normalizeMosaic` input shape). */
export interface ClientMosaicInput {
  url: string;
  band: number;
  revision?: string;
}

/**
 * Exactly what `RastergeistClient.render({ mosaic })` / `normalizeMosaic` accept for one scene:
 * per-band inputs (formula indices `0..N-1`) and an optional EPSG:3857 culling envelope.
 */
export interface ClientMosaicScene {
  inputs: ClientMosaicInput[];
  bounds3857?: [number, number, number, number];
}

/** A STAC item the builder deliberately left out of the mosaic. */
export interface ExcludedScene {
  id: string;
  reason: "missing-asset" | "band-scaling" | "scene-cap" | "binding-budget";
}

export interface FormulaBandBinding {
  idx: number;
  scale: number;
  addOffset: number;
}

export type FormulaBandEnv = Record<string, FormulaBandBinding>;

/**
 * One band input to bind from each STAC item: either an asset key (band 0, e.g. `"red"`) or an
 * explicit `{ asset, band?, name? }` spec for multi-band COGs (e.g. `{ asset: "visual", band: 0, name: "r" }`).
 */
export interface MosaicAssetBinding {
  /** STAC asset key on each item (e.g. `"visual"`, `"image"`, `"red"`). */
  asset: string;
  /** 0-based band index within the COG (default: 0). */
  band?: number;
  /** Optional formula variable name (defaults to `bandNames[asset]` or `asset` for band 0). */
  name?: string;
}

export type MosaicAssetSpec = string | MosaicAssetBinding;

export interface BuildMosaicOptions {
  /** Ordered STAC asset keys or `{ asset, band?, name? }` specs to bind as formula inputs `0..N-1` (default: `["red", "nir"]`). */
  assets?: readonly MosaicAssetSpec[];
  /** Optional mapping from asset key to formula variable name (defaults to asset key). */
  bandNames?: Record<string, string>;
  /** Optional STAC filter; when provided, `filterAndOrderStacItems` is applied automatically. */
  filter?: StacMosaicFilter;
}

export interface BuiltMosaic {
  /**
   * The render payload: pass as `client.render({ mosaic, formula, env: formulaEnv, ... })`.
   * Painter order, bottom first, index-aligned with `scenes`; carries only the fields
   * `normalizeMosaic` reads (`inputs[].url/band/revision`, `bounds3857`).
   */
  mosaic: ClientMosaicScene[];
  /**
   * Rich scene metadata for UIs (STAC id, collection, EPSG, cloud cover, date, grid code,
   * painter index, `raster:bands`, and `inputs` with `assetKey`/`scale`/`offset`/`addOffset`/
   * `nodata`), painter order bottom first. `normalizeMosaic` also accepts these
   * objects and ignores every field other than `inputs` and `bounds3857`.
   */
  scenes: MosaicSceneSpec[];
  /**
   * Items left out: a required asset is missing, `raster:bands` scale/offset differ from the
   * mosaic's reference scaling (one formula env serves every scene, so mixed scaling would
   * mis-scale pixels), or more than `MAX_MOSAIC_SCENES` scenes (the bottom-most are dropped).
   * The reference is the most common scaling among the filtered items (ties: the higher
   * priority) when `filter.coverageBounds3857` is set and redundancy removal is on, as in
   * `buildVisibleMosaic` with a `filter`; otherwise it is the top scene's.
   */
  excluded: ExcludedScene[];
  /** Union EPSG:3857 bounding box across all selected scenes, or `null` if empty. */
  bounds3857: [number, number, number, number] | null;
  /** Sorted unique EPSG codes represented in `scenes` (e.g. `[32610, 32611]`). */
  epsgCodes: number[];
  /** Formula variable bindings (`{ idx, scale, addOffset }`) ready for `compileFormula`. */
  formulaEnv: FormulaBandEnv;
  /** Number of items received before filtering. */
  inputCount: number;
  /** Number of scenes retained in `scenes`. */
  filteredCount: number;
}

export function bboxesIntersect(
  a: readonly [number, number, number, number],
  b: readonly [number, number, number, number],
): boolean {
  return a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1];
}

export function bboxContains(
  outer: readonly [number, number, number, number],
  inner: readonly [number, number, number, number],
): boolean {
  return (
    outer[0] <= inner[0] &&
    outer[1] <= inner[1] &&
    outer[2] >= inner[2] &&
    outer[3] >= inner[3]
  );
}

/**
 * Strictly pre-filter STAC items to those whose projected EPSG:3857 bbox
 * intersects `viewportBounds3857`. Items without a valid bbox are excluded
 * so off-screen scenes never trigger TIFF header probes in WASM.
 */
export function selectVisibleItems(
  items: readonly StacItem[],
  viewportBounds3857: readonly [number, number, number, number],
): StacItem[] {
  const views = clippedViews(viewportBounds3857);
  if (!views.length) return [];
  return items.filter((item) => {
    const parts = bboxPartsTo3857(item.bbox);
    return parts.some((b) => views.some((v) => bboxesIntersect(b, v)));
  });
}

function bboxPartsTo3857(bbox: readonly number[] | undefined): Rect[] {
  if (!bbox || (bbox.length !== 4 && bbox.length !== 6)) return [];
  // A 3D STAC bbox is [west, south, minZ, east, north, maxZ].
  const three = bbox.length === 6;
  const west = bbox[0];
  const south = bbox[1];
  const east = bbox[three ? 3 : 2];
  const north = bbox[three ? 4 : 3];
  if (
    west === undefined ||
    south === undefined ||
    east === undefined ||
    north === undefined ||
    !Number.isFinite(west) ||
    !Number.isFinite(south) ||
    !Number.isFinite(east) ||
    !Number.isFinite(north) ||
    south >= north
  ) {
    return [];
  }
  const [, minY] = lonLatTo3857(0, south);
  const [, maxY] = lonLatTo3857(0, north);
  if (minY >= maxY) return [];
  if (west > east) {
    // RFC 7946 / STAC antimeridian-crossing bbox: [west, south, 180, north] U [-180, south, east, north].
    const parts: Rect[] = [];
    const [wMinX] = lonLatTo3857(west, south);
    if (wMinX < ORIGIN_SHIFT) parts.push(...clippedViews([wMinX, minY, ORIGIN_SHIFT, maxY]));
    const [eMaxX] = lonLatTo3857(east, north);
    if (eMaxX > -ORIGIN_SHIFT) parts.push(...clippedViews([-ORIGIN_SHIFT, minY, eMaxX, maxY]));
    return parts;
  }
  const [minX] = lonLatTo3857(west, south);
  const [maxX] = lonLatTo3857(east, north);
  if (minX >= maxX) return [];
  return clippedViews([minX, minY, maxX, maxY]);
}

export function bboxTo3857(
  bbox: readonly number[] | undefined,
): [number, number, number, number] | undefined {
  const parts = bboxPartsTo3857(bbox);
  return parts.length === 1 ? parts[0] : undefined;
}

export function extractEpsg(item: StacItem): number | null {
  const epsg = item.properties?.["proj:epsg"];
  if (typeof epsg === "number" && Number.isInteger(epsg) && epsg > 0) {
    return epsg;
  }
  const code = item.properties?.["proj:code"];
  if (typeof code === "string") {
    const match = /^EPSG:(\d+)$/i.exec(code.trim());
    if (match && match[1]) {
      return Number(match[1]);
    }
  }
  return null;
}

export function isCogAsset(
  asset: StacAsset | undefined,
  requireHttps = true,
): boolean {
  if (!asset || typeof asset.href !== "string" || !asset.href.trim()) {
    return false;
  }
  const href = asset.href.trim();
  if (requireHttps) {
    if (!href.toLowerCase().startsWith("https://")) return false;
  } else if (
    !href.toLowerCase().startsWith("https://") &&
    !href.toLowerCase().startsWith("http://")
  ) {
    return false;
  }

  const mime = (asset.type ?? "").toLowerCase();
  if (mime) {
    if (mime.includes("geotiff") || mime.includes("image/tiff")) {
      return true;
    }
    return false;
  }
  const cleanUrl = href.split(/[?#]/, 1)[0] ?? "";
  return /\.tiff?$/i.test(cleanUrl);
}

/** `Date.parse` that keeps microseconds, as a fraction of the result; it drops further digits. */
function parseEpochMs(text: string): number {
  let micros = 0;
  const ms = Date.parse(String(text).replace(/(\.\d{3})(\d+)/, (_, kept: string, rest: string) => {
    micros = Number(rest.slice(0, 3).padEnd(3, "0"));
    return kept;
  }));
  return ms + micros / 1000;
}

function parseTimestamp(value: string | Date | null | undefined): number | null {
  if (value === null || value === undefined) return null;
  const ms = value instanceof Date ? value.getTime() : parseEpochMs(value);
  return Number.isFinite(ms) ? ms : null;
}

function itemDatetime(item: StacItem): string | undefined {
  return item.properties?.datetime ?? item.properties?.start_datetime ?? item.properties?.end_datetime;
}

function getItemTimestamp(item: StacItem): number | null {
  return parseTimestamp(itemDatetime(item));
}

function getCloudCover(item: StacItem): number | null {
  const value = item.properties?.["eo:cloud_cover"];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * Derived per-item values that filtering, sorting and culling need. `LazyStacCatalog`
 * computes them once on insert; the free functions compute them once per call, so no
 * comparator or visibility test ever repeats `Math.log`/`Math.tan`/`Date.parse`.
 */
interface ItemMeta {
  bounds3857: [number, number, number, number] | undefined;
  boundsParts3857: Rect[];
  timestamp: number | null;
  /** Acquisition interval (`datetime`, else `start_datetime`..`end_datetime`), or null. */
  timeStart: number | null;
  timeEnd: number | null;
  cloud: number | null;
  /** Valid-data polygons in EPSG:3857 (each: exterior ring then holes), else the bbox. */
  footprint: Footprint | undefined;
  /** True when `footprint` comes from `geometry`; a bbox cannot prove a scene redundant. */
  exact: boolean;
  /** No usable `geometry` and much of the bbox is nodata, somewhere unknown. */
  vague: boolean;
}

/** Polygons of flat `[x0, y0, x1, y1, ...]` rings. */
type Footprint = Float64Array[][];

type MetaLookup = (item: StacItem) => ItemMeta;

function computeItemMeta(item: StacItem): ItemMeta {
  const instant = parseTimestamp(item.properties?.datetime);
  const start = instant ?? parseTimestamp(item.properties?.start_datetime);
  const end = instant ?? parseTimestamp(item.properties?.end_datetime);
  const boundsParts3857 = bboxPartsTo3857(item.bbox);
  const geometry = geometryFootprint(item.geometry);
  const nodata = item.properties?.["s2:nodata_pixel_percentage"];
  return {
    bounds3857: boundsParts3857.length === 1 ? boundsParts3857[0] : undefined,
    boundsParts3857,
    timestamp: getItemTimestamp(item),
    timeStart: start ?? end,
    timeEnd: end ?? start,
    cloud: getCloudCover(item),
    // An antimeridian-crossing bbox falls back to one rectangle per side.
    footprint: geometry ?? (boundsParts3857.length ? boundsParts3857.map((b) => [rectRing(b)]) : undefined),
    exact: geometry !== undefined,
    vague: !geometry && typeof nodata === "number" && nodata > VAGUE_NODATA_PERCENT,
  };
}

function rectRing(b: readonly [number, number, number, number]): Float64Array {
  return Float64Array.of(b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]);
}

/**
 * A GeoJSON `Polygon`/`MultiPolygon` as EPSG:3857 rings, or undefined when it is absent,
 * malformed, has no area, or crosses the antimeridian unsplit.
 */
function geometryFootprint(geometry: unknown): Footprint | undefined {
  const g = geometry as { type?: unknown; coordinates?: unknown } | null | undefined;
  if (!g || !Array.isArray(g.coordinates)) return undefined;
  const polygons: unknown[] =
    g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : [];
  const out: Footprint = [];
  for (const polygon of polygons) {
    if (!Array.isArray(polygon)) return undefined;
    const rings: Float64Array[] = [];
    for (const ring of polygon) {
      if (!Array.isArray(ring) || ring.length < 3) return undefined;
      const flat = new Float64Array(ring.length * 2);
      const degrees = new Float64Array(ring.length * 2);
      let prevLon: number | undefined;
      for (let i = 0; i < ring.length; i++) {
        // No coercion: `Number(null)` and `Number("")` would invent a vertex at 0.
        const lon: unknown = ring[i]?.[0];
        const lat: unknown = ring[i]?.[1];
        if (typeof lon !== "number" || typeof lat !== "number") return undefined;
        if (!Number.isFinite(lon) || !Number.isFinite(lat)) return undefined;
        if (prevLon !== undefined && Math.abs(lon - prevLon) > 180) return undefined;
        prevLon = lon;
        degrees[2 * i] = lon;
        degrees[2 * i + 1] = lat;
        const [x, y] = lonLatTo3857(lon, lat);
        flat[2 * i] = x;
        flat[2 * i + 1] = y;
      }
      // Area is judged in lon/lat: projecting bends a straight line into a sliver. An
      // exterior ring without area drops its polygon.
      if (!rings.length && !(ringArea(degrees) > 1e-12)) break;
      rings.push(flat);
    }
    if (rings.length) out.push(rings);
  }
  return out.length ? out : undefined;
}

/** Unsigned shoelace area of a flat ring, relative to its first vertex to limit rounding. */
function ringArea(ring: Float64Array): number {
  let twice = 0;
  for (let i = 2; i + 3 < ring.length; i += 2) {
    twice +=
      (ring[i]! - ring[0]!) * (ring[i + 3]! - ring[1]!) - (ring[i + 2]! - ring[0]!) * (ring[i + 1]! - ring[1]!);
  }
  return Math.abs(twice) / 2;
}

/** A regular grid of sample points (cell centers) over EPSG:3857 bounds. */
interface SampleGrid {
  bounds: readonly [number, number, number, number];
  nx: number;
  ny: number;
}

function sampleGrid(bounds: readonly [number, number, number, number], cells: number): SampleGrid {
  const aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1]);
  const side = Math.max(8, Math.min(512, Math.round(Math.sqrt(cells * aspect)) || 8));
  return { bounds, nx: side, ny: Math.max(8, Math.min(512, Math.round(cells / side))) };
}

/** Spread repeated gap searches across disconnected holes. A linear stride through row-major
 * cells can hit exactly the same few columns in every row. Keep the nearest squared distance
 * to any chosen point, then add the most isolated point. Cost is linear in points × budget. */
function spreadGapPoints(points: [number, number][], budget: number): [number, number][] {
  if (points.length <= budget) return points;
  const nearest = new Float64Array(points.length).fill(Infinity);
  const samples: [number, number][] = [];
  let point = points[0]!;
  while (samples.length < budget) {
    samples.push(point);
    const [x, y] = point;
    let farthest = 0;
    for (let i = 0; i < points.length; i++) {
      const candidate = points[i]!;
      const d = (candidate[0] - x) ** 2 + (candidate[1] - y) ** 2;
      nearest[i] = Math.min(nearest[i]!, d);
      if (nearest[i]! > farthest) {
        farthest = nearest[i]!;
        point = candidate;
      }
    }
  }
  return samples;
}

/** Last rasterization of each footprint, so filter changes over a still viewport reuse it. */
const rasterCache = new WeakMap<Footprint, { grid: string; runs: number[]; spans: number[] }>();

function rasterizeCached(footprint: Footprint, grid: SampleGrid): number[] {
  return scanCached(footprint, grid).runs;
}

function scanCached(footprint: Footprint, grid: SampleGrid) {
  const key = `${grid.bounds.join()},${grid.nx},${grid.ny}`;
  const hit = rasterCache.get(footprint);
  if (hit?.grid === key) return hit;
  const spans: number[] = [];
  const runs = rasterize(footprint, grid, true, spans);
  const scan = { grid: key, runs, spans };
  rasterCache.set(footprint, scan);
  return scan;
}

/**
 * The grid cells whose centers lie inside `footprint` (even-odd per polygon, so holes are
 * excluded), as flat `[start, end)` cell-index runs. With `snap`, a polygon narrower than a
 * cell that falls between centers takes the cell it lies in, so it cannot vanish.
 */
function rasterize(footprint: Footprint, grid: SampleGrid, snap = false, spans?: number[]): number[] {
  const { bounds, nx, ny } = grid;
  const dx = (bounds[2] - bounds[0]) / nx;
  const dy = (bounds[3] - bounds[1]) / ny;
  const runs: number[] = [];
  for (const rings of footprint) {
    const before = runs.length;
    // Walk each edge over just the rows it crosses, collecting every row's crossings.
    const rows: number[][] = [];
    for (const ring of rings) {
      for (let i = 0, j = ring.length - 2; i < ring.length; j = i, i += 2) {
        const xi = ring[i]!;
        const yi = ring[i + 1]!;
        const xj = ring[j]!;
        const yj = ring[j + 1]!;
        if (yi === yj) continue;
        // Rows whose center lies in the half-open range [min, max) of the edge.
        const from = Math.max(0, Math.ceil((Math.min(yi, yj) - bounds[1]) / dy - 0.5));
        const to = Math.min(ny, Math.ceil((Math.max(yi, yj) - bounds[1]) / dy - 0.5));
        const slope = (xj - xi) / (yj - yi);
        for (let row = from; row < to; row++) {
          (rows[row] ??= []).push(xi + slope * (bounds[1] + (row + 0.5) * dy - yi));
        }
      }
    }
    rows.forEach((xs, row) => {
      if (xs.length === 2) {
        if (xs[0]! > xs[1]!) xs.reverse();
      } else xs.sort((a, b) => a - b);
      for (let k = 0; k + 1 < xs.length; k += 2) {
        // Preserve unsnapped boundaries for fill-mode refinement, even for zero-center spans.
        const left = Math.max(bounds[0], xs[k]!);
        const right = Math.min(bounds[2], xs[k + 1]!);
        if (left < right) spans?.push(row, left, right);
        const from = Math.max(0, Math.ceil((xs[k]! - bounds[0]) / dx - 0.5));
        const to = Math.min(nx, Math.ceil((xs[k + 1]! - bounds[0]) / dx - 0.5));
        if (from < to) runs.push(row * nx + from, row * nx + to);
      }
    });
    if (!snap || runs.length > before) continue;
    const [x0, y0, x1, y1] = ringEnvelope(rings[0]!);
    if (x1 - x0 >= dx && y1 - y0 >= dy) continue;
    if (x1 <= bounds[0] || x0 >= bounds[2] || y1 <= bounds[1] || y0 >= bounds[3]) continue;
    const column = Math.floor(((Math.max(x0, bounds[0]) + Math.min(x1, bounds[2])) / 2 - bounds[0]) / dx);
    const row = Math.floor(((Math.max(y0, bounds[1]) + Math.min(y1, bounds[3])) / 2 - bounds[1]) / dy);
    const cell = Math.min(ny - 1, row) * nx + Math.min(nx - 1, column);
    runs.push(cell, cell + 1);
  }
  return runs;
}

/** Remaining horizontal intervals at each sample latitude. Only split a row where
 * a footprint cuts an existing gap. No finer grid or extra polygon intersections. */
function scanlineGaps(grid: SampleGrid) {
  const [west, , east] = grid.bounds;
  // Ignore sub-micrometre projection roundoff at coincident edges.
  const epsilon = 1e-7;
  const rows = Array.from({ length: grid.ny }, () => [west, east]);
  const subtract = (spans: number[]) => {
    let added = false;
    for (let k = 0; k < spans.length; k += 3) {
      const gaps = rows[spans[k]!]!;
      const left = spans[k + 1]!, right = spans[k + 2]!;
      for (let i = gaps.length - 2; i >= 0; i -= 2) {
        const a = gaps[i]!, b = gaps[i + 1]!;
        if (left >= b - epsilon) break;
        if (right <= a + epsilon) continue;
        added = true;
        if (left > a + epsilon && right < b - epsilon) gaps.splice(i + 1, 0, left, right);
        else if (left > a + epsilon) gaps[i + 1] = left;
        else if (right < b - epsilon) gaps[i] = right;
        else gaps.splice(i, 2);
      }
    }
    return added;
  };
  return { rows, subtract };
}

function ringEnvelope(ring: Float64Array): [number, number, number, number] {
  const out: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity];
  for (let i = 0; i < ring.length; i += 2) {
    out[0] = Math.min(out[0], ring[i]!);
    out[1] = Math.min(out[1], ring[i + 1]!);
    out[2] = Math.max(out[2], ring[i]!);
    out[3] = Math.max(out[3], ring[i + 1]!);
  }
  return out;
}

/** Upper bound on the cells `rasterize` can return: those the envelope `b` touches. */
function cellsWithin(b: readonly [number, number, number, number], grid: SampleGrid): number {
  const { bounds, nx, ny } = grid;
  const dx = (bounds[2] - bounds[0]) / nx;
  const dy = (bounds[3] - bounds[1]) / ny;
  const w = Math.min(nx, Math.ceil((b[2] - bounds[0]) / dx)) - Math.max(0, Math.floor((b[0] - bounds[0]) / dx));
  const h = Math.min(ny, Math.ceil((b[3] - bounds[1]) / dy)) - Math.max(0, Math.floor((b[1] - bounds[1]) / dy));
  return w > 0 && h > 0 ? w * h : 0;
}

function countUncovered(runs: readonly number[], covered: Uint8Array): number {
  let n = 0;
  for (let r = 0; r < runs.length; r += 2) {
    for (let c = runs[r]!; c < runs[r + 1]!; c++) n += 1 - covered[c]!;
  }
  return n;
}

function markCovered(runs: readonly number[], covered: Uint8Array): void {
  for (let r = 0; r < runs.length; r += 2) covered.fill(1, runs[r]!, runs[r + 1]!);
}

/**
 * How much a scene's newly covered area is worth, in (0, 1]: clearer scenes under `"cloud"`
 * (with a slight preference for recent ones), more recent ones under `"newest"`. Age is
 * relative to the newest candidate.
 */
function sceneWeight(meta: ItemMeta, sortBy: "cloud" | "newest", newestMs: number): number {
  const cloud = meta.cloud ?? 50;
  const ageDays = meta.timestamp === null ? 365 : (newestMs - meta.timestamp) / 86400000;
  if (sortBy === "cloud") {
    return 1 / ((1 + cloud / CLOUD_HALF_WEIGHT) * (1 + ageDays / CLOUD_AGE_HALF_WEIGHT_DAYS));
  }
  return 1 / ((1 + ageDays / AGE_HALF_WEIGHT_DAYS) * (1 + cloud / 50));
}

/**
 * Greedy weighted set cover of `bounds` by the footprints of `bestFirst` (priority order),
 * followed by removal of picks that later picks made redundant. A scene must add at least
 * `minGainFraction` of the area, except a scene itself about that small, which only has to
 * add something. Returns the chosen items, still best-first.
 */
function coverSelect(
  bestFirst: readonly StacItem[],
  bounds: readonly [number, number, number, number],
  sortBy: "cloud" | "newest",
  metaOf: MetaLookup,
  maxScenes: number,
  cells: number,
  minGainFraction: number,
  pinned?: ReadonlySet<StacItem>,
  mode: "quality" | "coverage" = "quality",
): StacItem[] {
  const grid = sampleGrid(bounds, cells);
  const total = grid.nx * grid.ny;
  const minGain = Math.max(1, Math.round(total * minGainFraction));
  let newestMs = 0;
  for (const item of bestFirst) newestMs = Math.max(newestMs, metaOf(item).timestamp ?? 0);

  interface Candidate {
    rank: number;
    footprint: Footprint;
    /** Rasterized only once the candidate could actually be chosen. */
    runs: number[] | undefined;
    weight: number;
    /** Cells it must add to be worth choosing. */
    need: number;
    /** Upper bound on the cells it can still add (gains only shrink within a fill pass). */
    gain: number;
    taken: boolean;
  }
  const candidates: Candidate[] = [];
  const cellArea = ((bounds[2] - bounds[0]) / grid.nx) * ((bounds[3] - bounds[1]) / grid.ny);
  bestFirst.forEach((item, rank) => {
    const meta = metaOf(item);
    if (!meta.footprint) return;
    // The bbox bounds the geometry; without one, any cell is possible.
    const gain = meta.bounds3857 ? cellsWithin(meta.bounds3857, grid) : total;
    const b = meta.bounds3857;
    const small = b !== undefined && (b[2] - b[0]) * (b[3] - b[1]) < 4 * minGain * cellArea;
    const need = small ? 1 : minGain;
    if (gain < need) return;
    const weight = sceneWeight(meta, sortBy, newestMs);
    candidates.push({
      rank,
      footprint: meta.footprint,
      runs: undefined,
      weight,
      need,
      gain,
      taken: false,
    });
  });

  const measure = (c: Candidate, covered: Uint8Array): number => {
    if (!c.runs) {
      c.runs = rasterizeCached(c.footprint, grid);
      // A small scene covering fewer cells than the threshold needs only what it has.
      let size = 0;
      for (let r = 0; r < c.runs.length; r += 2) size += c.runs[r + 1]! - c.runs[r]!;
      if (c.need < minGain) c.need = Math.max(1, Math.min(minGain, size));
    }
    return countUncovered(c.runs, covered);
  };

  const softPins = mode === "coverage";
  const covered = new Uint8Array(total);
  // Max-heap on `gain * weight` (quality mode) or `gain` (coverage mode), then priority.
  const before =
    mode === "coverage"
      ? (a: Candidate, b: Candidate) => a.gain - b.gain || b.rank - a.rank
      : (a: Candidate, b: Candidate) => a.gain * a.weight - b.gain * b.weight || b.rank - a.rank;
  const equiv = mode === "coverage" ? 1 : EQUIVALENT_GAIN;

  let picks: Candidate[] = [];
  // Hard-pinned scenes (sticky panning) that still add enough ground go first, in priority order.
  // This runs before the heap is built, so no heap key changes in place.
  if (!softPins && pinned?.size) {
    for (const c of candidates) {
      if (picks.length >= maxScenes) break;
      if (!pinned.has(bestFirst[c.rank]!)) continue;
      c.gain = measure(c, covered);
      if (c.gain < c.need) continue;
      c.taken = true;
      markCovered(c.runs!, covered);
      picks.push(c);
    }
  }

  let heap = candidates.filter((c) => !c.taken).sort((a, b) => before(b, a));
  const siftDown = () => {
    let i = 0;
    for (;;) {
      let top = i;
      for (let child = 2 * i + 1; child <= 2 * i + 2 && child < heap.length; child++) {
        if (before(heap[child]!, heap[top]!) > 0) top = child;
      }
      if (top === i) return;
      [heap[i], heap[top]] = [heap[top]!, heap[i]!];
      i = top;
    }
  };
  const pop = () => {
    const last = heap.pop()!;
    if (!heap.length) return;
    heap[0] = last;
    siftDown();
  };
  const runGreedy = () => {
    while (picks.length < maxScenes && heap.length) {
      let best = heap[0]!;
      if (best.taken) {
        pop();
        continue;
      }
      const bound = best.gain;
      best.gain = measure(best, covered);
      if (best.gain < best.need) {
        pop();
        continue;
      }
      if (best.gain !== bound) {
        siftDown();
        continue;
      }
      // A higher-priority scene adding (almost) the same ground wins. Its heap key is left
      // alone: changing a key in place would break the heap order.
      for (const c of candidates) {
        if (c.rank >= best.rank) break;
        if (c.taken || c.gain < bound * equiv) continue;
        const gain = measure(c, covered);
        if (gain >= bound * equiv && gain >= c.need) {
          best = c;
          break;
        }
      }
      best.taken = true;
      markCovered(best.runs!, covered);
      picks.push(best);
    }
  };

  const depth = new Uint16Array(total);
  const rebuildCovered = (): number => {
    let count = 0;
    for (let c = 0; c < total; c++) {
      const cov = depth[c]! > 0 ? 1 : 0;
      covered[c] = cov;
      count += cov;
    }
    return count;
  };
  for (;;) {
    runGreedy();
    const cappedBeforePrune = picks.length >= maxScenes;
    // Drop picks whose ground the others cover, lowest priority first (never a hard-pinned pick).
    picks.sort((a, b) => a.rank - b.rank);
    depth.fill(0);
    for (const { runs } of picks) {
      for (let r = 0; r < runs!.length; r += 2) {
        for (let c = runs![r]!; c < runs![r + 1]!; c++) depth[c]!++;
      }
    }
    const kept: Candidate[] = [];
    for (let i = picks.length - 1; i >= 0; i--) {
      const pick = picks[i]!;
      const runs = pick.runs!;
      let unique = 0;
      for (let r = 0; r < runs.length; r += 2) {
        for (let c = runs[r]!; c < runs[r + 1]!; c++) if (depth[c] === 1) unique++;
      }
      // A hard-pinned pick stays: sticky panning keeps a scene that added ground when it was chosen.
      if (unique >= pick.need || (!softPins && pinned?.has(bestFirst[pick.rank]!))) {
        kept.push(pick);
        continue;
      }
      for (let r = 0; r < runs.length; r += 2) {
        for (let c = runs[r]!; c < runs[r + 1]!; c++) depth[c]!--;
      }
    }
    kept.reverse();
    const pruned = kept.length < picks.length;
    picks = kept;
    // If the scene cap stopped greedy selection and pruning freed slots, refill uncovered ground.
    if (!cappedBeforePrune || !pruned || picks.length >= maxScenes) break;
    if (rebuildCovered() >= total) break;
    heap = [];
    for (const c of candidates) {
      if (c.taken) continue;
      if (c.runs) c.gain = countUncovered(c.runs, covered);
      if (c.gain >= c.need) heap.push(c);
    }
    if (!heap.length) break;
    heap.sort((a, b) => before(b, a));
  }

  // Coarse greedy selection and pruning can both miss a seam between centers.
  // Revisit only the remaining ground, in priority order, within the scene cap.
  if (minGainFraction === 0 && picks.length < Math.min(maxScenes, candidates.length)) {
    const gaps = scanlineGaps(grid);
    const kept = new Set(picks);
    for (const c of picks) gaps.subtract(scanCached(c.footprint, grid).spans);
    if (gaps.rows.some(row => row.length)) {
      for (const c of candidates) {
        if (kept.has(c)) continue;
        if (gaps.subtract(scanCached(c.footprint, grid).spans)) kept.add(c);
        if (kept.size >= maxScenes) break;
      }
      picks = candidates.filter(c => kept.has(c));
    }
  }
  return picks.map((p) => bestFirst[p.rank]!);
}

/**
 * Redundancy removal without a target area: within each `grid:code`, keep only scenes that
 * add footprint. Items without a code are all kept; a group without any footprint keeps its
 * best item. A mostly-nodata item of unknown shape never outranks a fuller one.
 */
function dedupeWithinGridCells(
  bestFirst: readonly StacItem[],
  sortBy: "cloud" | "newest",
  metaOf: MetaLookup,
): StacItem[] {
  const groups = new Map<string, StacItem[]>();
  const keep = new Set<StacItem>();
  for (const item of bestFirst) {
    const code = item.properties?.["grid:code"];
    if (typeof code !== "string" || !code.trim()) {
      keep.add(item);
      continue;
    }
    const group = groups.get(code);
    if (group) group.push(item);
    else groups.set(code, [item]);
  }
  for (const group of groups.values()) {
    group.sort((a, b) => Number(metaOf(a).vague) - Number(metaOf(b).vague));
    let union: [number, number, number, number] | undefined;
    for (const item of group) {
      const b = metaOf(item).bounds3857;
      if (!b) continue;
      union = union
        ? [Math.min(union[0], b[0]), Math.min(union[1], b[1]), Math.max(union[2], b[2]), Math.max(union[3], b[3])]
        : b;
    }
    const chosen =
      group.length > 1 && union
        ? coverSelect(group, union, sortBy, metaOf, group.length, GRID_CELL_SAMPLES, GRID_CELL_MIN_GAIN)
        : [];
    for (const item of chosen.length ? chosen : [group[0]!]) keep.add(item);
  }
  return bestFirst.filter((item) => keep.has(item));
}

/**
 * A STAC API `datetime` parameter (an instant, `start/end`, or an open `../end` / `start/..`
 * interval) as inclusive epoch-ms bounds, or null when it cannot be parsed. Microseconds are
 * kept as a fraction.
 */
export function parseDatetimeInterval(value: string): [number, number] | null {
  const parts = value.trim().split("/");
  if (parts.length > 2) return null;
  const ends = parts.map((part, i) => {
    const s = part.trim();
    if (parts.length === 2 && (s === "" || s === "..")) {
      return i === 0 ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
    }
    return parseEpochMs(s);
  });
  const start = ends[0]!;
  const end = ends[ends.length - 1]!;
  if (Number.isNaN(start) || Number.isNaN(end) || start > end) return null;
  return [start, end];
}

/**
 * `dateRange` as inclusive epoch-ms bounds, infinite where an end is absent or unparseable. An
 * `end` that is a date without a time covers that whole UTC day.
 */
function dateRangeBounds(dateRange: StacDateRange | undefined): [number, number] {
  const start = parseTimestamp(dateRange?.start) ?? Number.NEGATIVE_INFINITY;
  const end = parseTimestamp(dateRange?.end) ?? Number.POSITIVE_INFINITY;
  const wholeDay = typeof dateRange?.end === "string" && /^\d{4}-\d\d-\d\d$/.test(dateRange.end);
  return [start, wholeDay ? end + DAY_MS - 1 + 0.999 : end];
}

/**
 * The STAC API `datetime` interval to search for `dateRange`, narrowed to the interval `within`
 * (a catalog's own `datetime`). Undefined when `dateRange` does not narrow `within`, or leaves
 * nothing of it. The interval is widened to whole hours (minutes for ranges under a day): a range
 * that follows the clock then keeps its coverage key between searches, and the filter still
 * applies the exact bounds.
 */
export function dateRangeDatetime(dateRange: StacDateRange | undefined, within?: string): string | undefined {
  const [start, end] = dateRangeBounds(dateRange);
  const base = within ? parseDatetimeInterval(within) : [Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY];
  if (!base || start > end) return undefined;
  const step = end - start < DAY_MS ? 60000 : 3600000;
  const from = Math.max(Math.floor(start / step) * step, base[0]!);
  const to = Math.min(Math.ceil(end / step) * step, base[1]!);
  if (from > to || (from === base[0] && to === base[1])) return undefined;
  const [first, last] = datetimeEnds(within);
  const interval = `${from === base[0] ? endText(from, first) : rfc3339(from)}/${to === base[1] ? endText(to, last) : rfc3339(to)}`;
  return interval === "../.." ? undefined : interval;
}

/** A timestamp with digits below the millisecond, which `Date.parse` drops. */
const SUB_MS = /\.\d{3}\d*[1-9]/;

/** The start and end of a `datetime` parameter as written: twice the same for an instant. */
function datetimeEnds(datetime: string | undefined): [string, string] {
  const ends = (datetime ?? "../..").split("/").map((end) => end.trim() || "..");
  return [ends[0]!, ends[ends.length - 1]!];
}

/** An end parsed as `ms`, kept as `written` when it has digits below the millisecond. */
function endText(ms: number, written: string): string {
  return SUB_MS.test(written) ? written : rfc3339(ms);
}

/** Inclusive epoch-ms bounds; undefined admits everything, undated scenes included. */
type TimeRange = readonly [number, number] | undefined;

function inRange(range: TimeRange, time: number | null): boolean {
  return !range || (time !== null && time >= range[0] && time <= range[1]);
}

function sameRange(a: TimeRange, b: TimeRange): boolean {
  return a === b || (!!a && !!b && a[0] === b[0] && a[1] === b[1]);
}

/**
 * Whether what a truncated search with scenes at `times` found for the exact range `made` also
 * answers `wanted`. Not when a scene it could rely on lies outside `wanted`, nor when `wanted`
 * reaches past an end where the scenes overran `made`: follow-ups stopped there (see `exactDatetime`).
 */
function timesHold(times: readonly (number | null)[], made: TimeRange, wanted: TimeRange): boolean {
  if (sameRange(made, wanted)) return true;
  const [from, to] = wanted ?? [Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY];
  for (const time of times) {
    if (inRange(made, time)) {
      if (!inRange(wanted, time)) return false;
    } else if (made && time !== null && (time < made[0] ? from < made[0] : to > made[1])) return false;
  }
  return true;
}

/**
 * The search's datetime with each end that `times` (of scenes it returned) overran cut back to the
 * exact range, so a truncated page is not spent on scenes the filter drops. Null when the search
 * and the exact range have no time in common.
 */
function exactDatetime(params: SearchParams, times: readonly (number | null)[]): string | undefined | null {
  const { exact, request: { datetime } } = params;
  const base = datetime ? parseDatetimeInterval(datetime) : [Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY];
  if (!exact || !base) return datetime;
  const early = times.some((t) => t !== null && t < exact[0]);
  const late = times.some((t) => t !== null && t > exact[1]);
  if (!early && !late) return datetime;
  if (Math.max(base[0]!, exact[0]) > Math.min(base[1]!, exact[1])) return null;
  const [first, last] = datetimeEnds(datetime);
  const from = early && exact[0] > base[0]! ? rfc3339(exact[0]) : first;
  const to = late && exact[1] < base[1]! ? rfc3339(exact[1]) : last;
  return `${from}/${to}`;
}

/** RFC 3339 has four-digit years only; anything beyond them, like an infinite end, is open. */
function rfc3339(ms: number): string {
  const whole = Math.floor(ms), micros = Math.round((ms - whole) * 1000);
  const text = Number.isFinite(ms) ? new Date(whole).toISOString() : "";
  if (!/^\d{4}-/.test(text)) return "..";
  return micros ? text.replace("Z", `${String(micros).padStart(3, "0")}Z`) : text;
}

/** Shared bbox, acquisition-interval and cloud semantics for cached and static catalog rows. */
function matchesCoverage(meta: ItemMeta, views: Rect[] | undefined, cap: number | undefined,
    interval: readonly [number, number] | null): boolean {
  return (!views || meta.boundsParts3857.some((b) => views.some((v) => bboxesIntersect(b, v))))
    && (cap === undefined || (meta.cloud !== null && meta.cloud <= cap))
    && (!interval || (meta.timeStart !== null && meta.timeEnd !== null
      && meta.timeEnd >= interval[0] && meta.timeStart <= interval[1]));
}

export function stacRowMatcher(bbox?: readonly number[], datetime?: string, cloudCap?: number): (item: StacItem) => boolean {
  const views = bbox ? bboxPartsTo3857(bbox) : undefined;
  const interval = datetime ? parseDatetimeInterval(datetime) : null;
  return (item) => matchesCoverage(computeItemMeta(item), views, cloudCap, interval);
}

/** A lookup that memoizes `computeItemMeta` for the lifetime of one call. */
function perCallMeta(): MetaLookup {
  const cache = new Map<StacItem, ItemMeta>();
  return (item) => {
    let meta = cache.get(item);
    if (!meta) {
      meta = computeItemMeta(item);
      cache.set(item, meta);
    }
    return meta;
  };
}

/**
 * An `Error` whose `name` is `"AbortError"` or `"TimeoutError"` (a `DOMException` where the
 * runtime provides one), matching what `fetch` rejects with for aborted signals.
 */
function namedError(name: "AbortError" | "TimeoutError" | "RequestContextClosedError", message: string): Error {
  if (typeof DOMException === "function") return new DOMException(message, name);
  const err = new Error(message);
  err.name = name;
  return err;
}

/** The rejection value for an aborted caller `signal`: its `reason` when that is an error. */
function abortReason(signal: AbortSignal): unknown {
  const reason: unknown = signal.reason;
  return reason instanceof Error || (typeof DOMException === "function" && reason instanceof DOMException)
    ? reason
    : namedError("AbortError", "STAC search aborted");
}

/** True for rejections caused by an abort signal (`AbortError`), not a timeout or HTTP error. */
export function isAbortError(err: unknown): boolean {
  return typeof err === "object" && err !== null && (err as { name?: unknown }).name === "AbortError";
}

/** True for rejections caused by `timeoutMs` elapsing (`TimeoutError`). */
export function isTimeoutError(err: unknown): boolean {
  return typeof err === "object" && err !== null && (err as { name?: unknown }).name === "TimeoutError";
}

export interface SearchStacOptions {
  /**
   * Access scope (`createRequestContext` in rastergeist.js). A protected route of kind
   * `"stac-search"` signs the POST before `fetchImpl` (headers, credentials, `transformRequest`)
   * and may replay it once after a provider-approved 401/403 refresh. Asset URLs never inherit
   * these credentials: rasters are routed on their own.
   */
  requests?: RequestScope;
  /** Install inline metadata returned by static catalog readers. */
  installHeaderPack?: PackInstaller;
  packTrust?: PackTrust;
  /** Forwarded to `fetch`; aborting it rejects with the signal's reason. */
  signal?: AbortSignal;
  /**
   * Abort the request (headers and body) after this many ms and reject with a `TimeoutError`
   * (see `isTimeoutError`). `0`, `Infinity` or absent: no timeout.
   */
  timeoutMs?: number;
}

/**
 * Query any STAC API `/search` endpoint via HTTP POST. With `timeoutMs` (or an aborted
 * `signal`), the returned promise rejects promptly even if `fetchImpl` ignores its signal.
 */
export async function searchStac(
  endpoint: string,
  req: StacSearchRequest,
  fetchImpl: typeof fetch = fetch,
  opts: SearchStacOptions = {},
): Promise<StacFeatureCollection> {
  const timeoutMs = opts.timeoutMs;
  if (opts.requests?.closed) throw namedError("RequestContextClosedError", "RequestContext is closed");
  if (opts.requests?.fetcher) fetchImpl = opts.requests.fetcher("stac-search", fetchImpl);
  if (typeof timeoutMs !== "number" || !(timeoutMs > 0) || !Number.isFinite(timeoutMs)) {
    return postSearch(endpoint, req, fetchImpl, opts.signal);
  }
  const outer = opts.signal;
  if (outer?.aborted) throw abortReason(outer);
  const controller = new AbortController();
  const onAbort = () => controller.abort(abortReason(outer!));
  outer?.addEventListener("abort", onAbort, { once: true });
  const timer = setTimeout(
    () => controller.abort(namedError("TimeoutError", `STAC search timed out after ${timeoutMs} ms`)),
    timeoutMs,
  );
  const aborted = new Promise<never>((_, reject) => {
    controller.signal.addEventListener("abort", () => reject(controller.signal.reason), { once: true });
  });
  const response = postSearch(endpoint, req, fetchImpl, controller.signal);
  response.catch(() => undefined);
  try {
    return await Promise.race([response, aborted]);
  } finally {
    clearTimeout(timer);
    outer?.removeEventListener("abort", onAbort);
  }
}

function searchNetwork(method: string, status?: number, error?: unknown): Record<string, unknown> {
  const code = error instanceof TypeError ? "network-or-cors"
    : status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 429 ? "rate-limited"
    : status === 503 ? "unavailable" : "http";
  const network: Record<string, unknown> = { name: "RequestError", code, requestId: `cat-stac-${++searchSerial}`, kind: "stac-search", phase: "headers",
    method, attempt: 1, message: code === "network-or-cors" ? "network or CORS error: the request failed before a response was readable"
      : `HTTP ${status}` };
  if (status !== undefined && code !== "network-or-cors") network.status = status;
  return network;
}
let searchSerial = 0;

async function postSearch(
  endpoint: string,
  req: StacSearchRequest,
  fetchImpl: typeof fetch,
  signal: AbortSignal | undefined,
): Promise<StacFeatureCollection> {
  let resp: Response;
  try {
    resp = await fetchImpl(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/geo+json, application/json",
      },
      body: JSON.stringify(req),
      ...(signal ? { signal } : {}),
    });
  } catch (error) {
    // The scope's fetcher already attached a typed `network` to its own failures.
    if (error instanceof TypeError && !(error as { network?: unknown }).network) {
      (error as { network?: unknown }).network = searchNetwork("POST", undefined, error);
    }
    throw error;
  }
  if (!resp.ok) {
    // Never surface the server's body: it can echo credentials, tokens or private item data.
    try {
      await resp.body?.cancel();
    } catch {
      // The body is discarded either way.
    }
    throw Object.assign(new Error(`STAC search failed (HTTP ${resp.status})`), { network: searchNetwork("POST", resp.status) });
  }
  let payload: Partial<StacFeatureCollection>;
  try {
    payload = (await resp.json()) as Partial<StacFeatureCollection>;
  } catch (error) {
    // A parser message quotes the malformed body, which may echo credentials or private data.
    if ((error as { name?: unknown } | null)?.name === "SyntaxError") {
      throw new Error("Invalid STAC search response: malformed JSON");
    }
    throw error;
  }
  if (!payload || !Array.isArray(payload.features)) {
    throw new Error("Invalid STAC search response: missing features array");
  }
  return {
    type: "FeatureCollection",
    features: payload.features,
    links: Array.isArray(payload.links) ? payload.links : undefined,
    context: payload.context,
    numberMatched: payload.numberMatched,
    numberReturned: payload.numberReturned,
  };
}

/**
 * Filter, deduplicate, cap, and order STAC items into painter's order
 * (`result[0]` = lowest priority / bottom, `result[n - 1]` = highest priority / top).
 */
export function filterAndOrderStacItems(
  items: readonly StacItem[],
  filter: StacMosaicFilter = {},
): StacItem[] {
  return orderStacItems(items, filter, perCallMeta());
}

/** STAC ids are unique inside a collection. Prefix its length to keep the pair unambiguous. */
function itemKey(item: { id: string; collection?: string }): string {
  const collection = item.collection ?? "";
  return `${collection.length}:${collection}${item.id}`;
}

function comparePriority(a: StacItem, b: StacItem, sortBy: StacMosaicFilter["sortBy"], metaOf: MetaLookup): number {
  const metaA = metaOf(a);
  const metaB = metaOf(b);
  const cloudA = metaA.cloud ?? Number.POSITIVE_INFINITY;
  const cloudB = metaB.cloud ?? Number.POSITIVE_INFINITY;
  const tsA = metaA.timestamp ?? Number.NEGATIVE_INFINITY;
  const tsB = metaB.timestamp ?? Number.NEGATIVE_INFINITY;

  if (sortBy === "newest") {
    if (tsA !== tsB) return tsB - tsA;
    if (cloudA !== cloudB) return cloudA - cloudB;
  } else {
    if (cloudA !== cloudB) return cloudA - cloudB;
    if (tsA !== tsB) return tsB - tsA;
  }
  return a.id.localeCompare(b.id) || (a.collection ?? "").localeCompare(b.collection ?? "");
}

/** The formula environment has one scaling per band. Break majority ties by priority. */
function compatibleScaling(
  bestFirst: StacItem[], scalingTargets: readonly { asset: string; band: number }[], excluded?: ExcludedScene[],
): StacItem[] {
  const scaling = (item: StacItem) => {
    let out = "";
    for (const { asset, band: bandIdx } of scalingTargets) {
      const band = item.assets?.[asset]?.["raster:bands"]?.[bandIdx];
      out += `${band?.scale ?? 1},${band?.offset ?? 0};`;
    }
    return out;
  };
  const keys = bestFirst.map(scaling);
  const counts = new Map<string, number>();
  for (const key of keys) counts.set(key, (counts.get(key) ?? 0) + 1);
  let reference = "";
  for (const [key, n] of counts) if (n > (counts.get(reference) ?? 0)) reference = key;
  const usable: StacItem[] = [];
  bestFirst.forEach((item, i) => {
    if (keys[i] === reference) usable.push(item);
    else excluded?.push({ id: item.id, reason: "band-scaling" });
  });
  return usable;
}

function orderStacItems(
  items: readonly StacItem[],
  filter: StacMosaicFilter,
  metaOf: MetaLookup,
  pins?: ReadonlyMap<string, number>,
  excluded?: ExcludedScene[],
  assetSpecs?: readonly NormalizedAssetSpec[],
): StacItem[] {
  const {
    maxCloudCover,
    dateRange,
    sortBy = "cloud",
    dedupeByGridCode = true,
    maxScenes,
    requiredAssets = [],
    requireCogHttps = true,
  } = filter;

  const [startMs, endMs] = dateRangeBounds(dateRange);

  const filtered = items.filter((item) => {
    if (!item || !item.assets || !item.properties) return false;

    if (typeof maxCloudCover === "number" && Number.isFinite(maxCloudCover)) {
      const cloud = metaOf(item).cloud;
      if (cloud === null || cloud > maxCloudCover) return false;
    }

    if (Number.isFinite(startMs) || Number.isFinite(endMs)) {
      const ts = metaOf(item).timestamp;
      if (ts === null || ts < startMs || ts > endMs) return false;
    }

    for (const key of requiredAssets) {
      const asset = item.assets[key];
      if (!asset) return false;
      if (requireCogHttps) {
        if (!isCogAsset(asset, true)) return false;
      } else if (typeof asset.href !== "string" || !asset.href.trim()) {
        return false;
      }
    }

    return true;
  });

  // Sort best-first (highest priority at index 0) so deduplication and maxScenes
  // keep the highest-priority candidates deterministically.
  const bestFirst = [...filtered].sort((a, b) => {
    // Pins precede both grid-code deduplication and the scene cap.
    const pinA = pins?.get(itemKey(a)) ?? -1;
    const pinB = pins?.get(itemKey(b)) ?? -1;
    if (pinA !== pinB) return pinB - pinA;
    return comparePriority(a, b, sortBy, metaOf);
  });

  const cap =
    typeof maxScenes === "number" && Number.isFinite(maxScenes)
      ? Math.max(0, Math.floor(maxScenes))
      : Number.POSITIVE_INFINITY;
  const area = filter.coverageBounds3857;
  let selected: StacItem[];
  if (!dedupeByGridCode) {
    selected = bestFirst.slice(0, cap);
  } else if (area && area.every(Number.isFinite) && area[2] > area[0] && area[3] > area[1]) {
    const scalingTargets: readonly { asset: string; band: number }[] =
      assetSpecs ?? requiredAssets.map((asset) => ({ asset, band: 0 }));
    const usable = compatibleScaling(bestFirst, scalingTargets, excluded);
    // Sticky scenes still adding ground are chosen before newcomers, so a pan keeps them.
    const pinned = pins?.size ? new Set(usable.filter((item) => pins.has(itemKey(item)))) : undefined;
    const exact = usable.filter((item) => metaOf(item).exact);
    // A viewport across the antimeridian is covered one wrapped piece at a time.
    const pieces = clippedViews(area);
    const viewSamples = filter.fillViewport ? VIEW_SAMPLES_FILL : VIEW_SAMPLES;
    const grids = pieces.map((piece) => sampleGrid(piece, viewSamples));
    const minGainFraction = filter.fillViewport ? 0 : VIEW_MIN_GAIN;

    const measureViewport = (picks: readonly StacItem[]) => {
      let covered = 0;
      let total = 0;
      const masks: Uint8Array[] = [];
      for (const grid of grids) {
        const mask = new Uint8Array(grid.nx * grid.ny);
        for (const item of picks) {
          const fp = metaOf(item).footprint;
          if (fp) markCovered(rasterizeCached(fp, grid), mask);
        }
        total += mask.length;
        for (const cell of mask) covered += cell;
        masks.push(mask);
      }
      return { covered, total, masks };
    };

    const pickByCoverage = (pool: readonly StacItem[], limit: number, baseMasks?: readonly Uint8Array[]): StacItem[] => {
      if (pool.length <= limit) return [...pool];
      const masks = grids.map((grid, i) =>
        baseMasks ? new Uint8Array(baseMasks[i]!) : new Uint8Array(grid.nx * grid.ny),
      );
      const chosen = new Set<StacItem>();
      for (let step = 0; step < limit; step++) {
        let best: StacItem | undefined;
        let bestGain = -1;
        for (const item of pool) {
          if (chosen.has(item)) continue;
          const fp = metaOf(item).footprint;
          let gain = 0;
          if (fp) {
            for (let i = 0; i < grids.length; i++) {
              gain += countUncovered(rasterizeCached(fp, grids[i]!), masks[i]!);
            }
          }
          if (gain > bestGain) {
            bestGain = gain;
            best = item;
          }
        }
        if (!best) break;
        chosen.add(best);
        const fp = metaOf(best).footprint;
        if (fp) {
          for (let i = 0; i < grids.length; i++) {
            markCovered(rasterizeCached(fp, grids[i]!), masks[i]!);
          }
        }
      }
      return pool.filter((item) => chosen.has(item));
    };

    const buildSelection = (mode: "quality" | "coverage"): StacItem[] => {
      if (cap === 0) return [];
      const exactKeep = new Set<StacItem>();
      for (const piece of pieces) {
        for (const item of coverSelect(exact, piece, sortBy, metaOf, cap, viewSamples, minGainFraction, pinned, mode)) {
          exactKeep.add(item);
        }
      }
      const exactCandidates = usable.filter((item) => exactKeep.has(item));
      const exactSelected =
        mode === "coverage" && exactCandidates.length > cap
          ? pickByCoverage(exactCandidates, cap)
          : exactCandidates.slice(0, cap);
      const remaining = cap - exactSelected.length;
      if (remaining <= 0) return exactSelected;
      // A bbox fallback earns a remaining slot only if its bbox reaches ground the exact picks leave bare.
      const boxed = new Set<StacItem>();
      const baseMasks: Uint8Array[] = [];
      for (const grid of grids) {
        const covered = new Uint8Array(grid.nx * grid.ny);
        for (const item of exactSelected) markCovered(rasterizeCached(metaOf(item).footprint!, grid), covered);
        baseMasks.push(covered);
        for (const item of usable) {
          const { exact: isExact, footprint } = metaOf(item);
          if (!isExact && (!footprint || countUncovered(rasterizeCached(footprint, grid), covered) > 0)) {
            boxed.add(item);
          }
        }
      }
      if (!boxed.size) return exactSelected;
      const boxedDeduped = dedupeWithinGridCells(usable.filter((item) => boxed.has(item)), sortBy, metaOf);
      const boxedSelected =
        mode === "coverage" && boxedDeduped.length > remaining
          ? pickByCoverage(boxedDeduped, remaining, baseMasks)
          : boxedDeduped.slice(0, remaining);
      const keep = new Set<StacItem>([...exactSelected, ...boxedSelected]);
      return usable.filter((item) => keep.has(item));
    };

    selected = buildSelection("quality");
    if (cap > 0 && filter.fillViewport && selected.length >= cap) {
      const primary = measureViewport(selected);
      if (primary.covered < primary.total) {
        const chosen = new Set(selected);
        let reachable = false;
        for (const item of exact) {
          if (chosen.has(item)) continue;
          const fp = metaOf(item).footprint;
          if (!fp) continue;
          for (let i = 0; i < grids.length; i++) {
            if (countUncovered(rasterizeCached(fp, grids[i]!), primary.masks[i]!) > 0) {
              reachable = true;
              break;
            }
          }
          if (reachable) break;
        }
        if (reachable) {
          const retry = buildSelection("coverage");
          if (measureViewport(retry).covered > primary.covered) selected = retry;
        }
      }
    }
  } else {
    selected = dedupeWithinGridCells(bestFirst, sortBy, metaOf).slice(0, cap);
  }

  // Convert best-first into painter's order (bottom -> top), the order `render({ mosaic })` expects.
  return selected.reverse();
}

function computeAddOffset(scale: number, offset: number): number {
  if (!Number.isFinite(scale) || scale === 0 || !Number.isFinite(offset)) {
    return 0;
  }
  return offset / scale;
}

interface NormalizedAssetSpec {
  asset: string;
  band: number;
  name?: string;
}

function normalizeAssetSpecs(assets?: readonly MosaicAssetSpec[]): NormalizedAssetSpec[] {
  const raw: readonly MosaicAssetSpec[] = assets && assets.length > 0 ? assets : ["red", "nir"];
  if (raw.length > MAX_SCENE_INPUTS) {
    throw new RangeError(`At most ${MAX_SCENE_INPUTS} assets per mosaic scene (got ${raw.length})`);
  }
  return raw.map((spec) => {
    if (typeof spec === "string") {
      if (!spec.trim()) throw new TypeError("Asset key must be a non-empty string");
      return { asset: spec, band: 0 };
    }
    if (!spec || typeof spec.asset !== "string" || !spec.asset.trim()) {
      throw new TypeError("Asset spec must be a non-empty string or { asset, band?, name? }");
    }
    const band = spec.band ?? 0;
    if (!Number.isInteger(band) || band < 0) {
      throw new RangeError(`Asset band must be a non-negative integer (got ${spec.band})`);
    }
    const name = typeof spec.name === "string" && spec.name.trim() ? spec.name.trim() : undefined;
    return name !== undefined ? { asset: spec.asset, band, name } : { asset: spec.asset, band };
  });
}

type Candidate = Omit<MosaicSceneSpec, "painterOrder">;

function sceneCandidate(item: StacItem, specs: readonly NormalizedAssetSpec[], metaOf: MetaLookup): Candidate | null {
  const inputs: MosaicInputSpec[] = [];
  const rasterBands: Record<string, RasterBandInfo | null> = {};

  for (const { asset: key, band } of specs) {
    const asset = item.assets?.[key];
    if (!asset || typeof asset.href !== "string" || !asset.href.trim()) {
      return null;
    }
    const rb = asset["raster:bands"]?.[band] ?? null;
    if (!(key in rasterBands)) rasterBands[key] = asset["raster:bands"]?.[0] ?? null;
    const scale = typeof rb?.scale === "number" && Number.isFinite(rb.scale) ? rb.scale : 1.0;
    const offset = typeof rb?.offset === "number" && Number.isFinite(rb.offset) ? rb.offset : 0.0;
    inputs.push({
      url: asset.href.trim(),
      band,
      assetKey: key,
      scale,
      offset,
      addOffset: computeAddOffset(scale, offset),
      nodata: rb?.nodata ?? null,
    });
  }

  const meta = metaOf(item);
  // Copied: cached catalog metadata must never be aliased into caller-visible results.
  const bounds3857 = meta.bounds3857
    ? ([...meta.bounds3857] as [number, number, number, number])
    : undefined;
  return {
    inputs,
    ...(bounds3857 ? { bounds3857 } : {}),
    id: item.id,
    ...(item.collection ? { collection: item.collection } : {}),
    epsg: extractEpsg(item),
    cloudCover: meta.cloud,
    datetime: item.properties?.datetime ?? null,
    gridCode: item.properties?.["grid:code"] ?? null,
    rasterBands,
  };
}

/** Select a dated stack of observations. Revisits of a grid cell carry distinct acquisitions. */
export function buildStack(
  items: readonly StacItem[],
  { order = "datetime", ...opts }: BuildMosaicOptions & { order?: "datetime" | "painter" } = {},
): MosaicSceneSpec[] {
  if (order !== "datetime" && order !== "painter") throw new RangeError("Unknown stack order");
  const specs = normalizeAssetSpecs(opts.assets);
  const requiredKeys = Array.from(new Set(specs.map((s) => s.asset)));
  const unique = new Map<string, StacItem>();
  for (const item of items) unique.set(itemKey(item), item);
  const metaOf = perCallMeta();
  const selected = orderStacItems([...unique.values()], {
    dedupeByGridCode: false,
    ...opts.filter,
    requiredAssets: [...new Set([...requiredKeys, ...(opts.filter?.requiredAssets ?? [])])],
  }, metaOf, undefined, undefined, specs);
  if (order === "datetime") {
    selected.sort((a, b) =>
      (metaOf(a).timestamp ?? -Infinity) - (metaOf(b).timestamp ?? -Infinity) ||
      a.id.localeCompare(b.id) || (a.collection ?? "").localeCompare(b.collection ?? ""));
  }
  return selected.map((item, painterOrder) => ({ ...sceneCandidate(item, specs, metaOf)!, painterOrder }));
}

/**
 * Convert painter-ordered STAC items (bottom first, as `filterAndOrderStacItems` returns
 * them) into the `mosaic` option of `RastergeistClient.render()`, plus scene metadata, union
 * EPSG:3857 bounds, unique EPSG codes, and `compileFormula`-ready band bindings.
 *
 * The client applies one formula env to every scene, so scenes whose `raster:bands`
 * scale/offset differ from the reference scaling are excluded rather than mis-scaled (see
 * `BuiltMosaic.excluded`: the most common scaling for a footprint cover, else the top
 * scene's). At most `MAX_MOSAIC_SCENES` scenes are kept (the top-most), and never more than `MOSAIC_LIMITS.maxMosaicInputs` total bindings
 * (`binding-budget` exclusions).
 */
export function buildRastergeistMosaic(
  items: readonly StacItem[],
  opts: BuildMosaicOptions = {},
): BuiltMosaic {
  return buildMosaicWithMeta(items, opts, perCallMeta());
}

function buildMosaicWithMeta(
  items: readonly StacItem[],
  opts: BuildMosaicOptions,
  metaOf: MetaLookup,
  pins?: ReadonlyMap<string, number>,
): BuiltMosaic {
  const specs = normalizeAssetSpecs(opts.assets);
  const requiredKeys = Array.from(new Set(specs.map((s) => s.asset)));
  const bandNames = opts.bandNames ?? {};
  const excluded: ExcludedScene[] = [];

  // Fixed-width scenes: the engine's total binding ceiling bounds how many scenes fit.
  const sceneCap = mosaicSceneBudget(specs.length, opts.filter?.maxScenes);
  const area = opts.filter?.coverageBounds3857;
  const coveragePath = !!opts.filter && opts.filter.dedupeByGridCode !== false &&
    !!area && area.every(Number.isFinite) && area[2] > area[0] && area[3] > area[1];
  const ordered = opts.filter
    ? (() => {
        const run = (maxScenes: number | undefined, sink: ExcludedScene[]) =>
          orderStacItems(
            items,
            {
              ...opts.filter,
              ...(maxScenes !== undefined ? { maxScenes } : {}),
              requiredAssets: opts.filter!.requiredAssets
                ? Array.from(new Set([...opts.filter!.requiredAssets, ...requiredKeys]))
                : requiredKeys,
            },
            metaOf,
            pins,
            sink,
            specs,
          );
        // Non-coverage paths trim after the missing-asset and band-scaling drops, below.
        if (!coveragePath) return run(opts.filter!.maxScenes, excluded);
        const picked = run(sceneCap, excluded);
        const userCap = opts.filter!.maxScenes;
        if (sceneCap < MOSAIC_LIMITS.maxScenes && sceneCap < (userCap ?? Infinity) && picked.length >= sceneCap) {
          const keep = new Set(picked);
          for (const item of run(userCap, [])) if (!keep.has(item)) excluded.push({ id: item.id, reason: "binding-budget" });
        }
        return picked;
      })()
    : pins?.size
      ? [...items].sort((a, b) => (pins.get(itemKey(a)) ?? -1) - (pins.get(itemKey(b)) ?? -1))
      : [...items];

  const candidates: Candidate[] = [];
  for (const item of ordered) {
    const scene = sceneCandidate(item, specs, metaOf);
    if (scene) candidates.push(scene);
    else excluded.push({ id: item.id, reason: "missing-asset" });
  }

  // Every kept scene shares the top scene's band scaling. After a footprint cover this drops
  // nothing: `orderStacItems` already reduced the items to the most common scaling.
  const top = candidates[candidates.length - 1];
  const sameScaling = (c: Candidate) =>
    c.inputs.every((input, i) => {
      const ref = top?.inputs[i];
      return ref !== undefined && input.scale === ref.scale && input.addOffset === ref.addOffset;
    });
  let kept: Candidate[] = [];
  for (const c of candidates) {
    if (sameScaling(c)) kept.push(c);
    else excluded.push({ id: c.id, reason: "band-scaling" });
  }
  if (kept.length > sceneCap) {
    const reason = sceneCap < MOSAIC_LIMITS.maxScenes && sceneCap < (opts.filter?.maxScenes ?? Infinity)
      ? "binding-budget" : "scene-cap";
    for (const c of kept.slice(0, kept.length - sceneCap)) excluded.push({ id: c.id, reason });
    kept = kept.slice(kept.length - sceneCap);
  }

  const scenes: MosaicSceneSpec[] = kept.map((c, painterOrder) => ({ ...c, painterOrder }));
  const mosaic: ClientMosaicScene[] = scenes.map((sc) => ({
    inputs: sc.inputs.map(({ url, band, revision }) => ({
      url,
      band: band ?? 0,
      ...(revision !== undefined ? { revision } : {}),
    })),
    ...(sc.bounds3857 ? { bounds3857: [...sc.bounds3857] as [number, number, number, number] } : {}),
  }));

  const epsgSet = new Set<number>();
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const sc of scenes) {
    if (sc.epsg !== null) epsgSet.add(sc.epsg);
    if (sc.bounds3857) {
      minX = Math.min(minX, sc.bounds3857[0]);
      minY = Math.min(minY, sc.bounds3857[1]);
      maxX = Math.max(maxX, sc.bounds3857[2]);
      maxY = Math.max(maxY, sc.bounds3857[3]);
    }
  }

  // Formula bindings from the top scene's raster:bands (shared by every kept scene).
  const topScene = scenes[scenes.length - 1];
  const formulaEnv: FormulaBandEnv = {};
  specs.forEach((spec, idx) => {
    const input = topScene?.inputs[idx];
    const binding: FormulaBandBinding = {
      idx,
      scale: input?.scale ?? 1.0,
      addOffset: input?.addOffset ?? 0.0,
    };
    const varName =
      spec.name ??
      bandNames[spec.asset] ??
      (spec.band === 0 ? spec.asset : `${spec.asset}_${spec.band}`);
    if (!(varName in formulaEnv)) formulaEnv[varName] = binding;
    formulaEnv[`b${idx}`] = binding;
  });

  const unionBounds: [number, number, number, number] | null =
    Number.isFinite(minX) &&
    Number.isFinite(minY) &&
    Number.isFinite(maxX) &&
    Number.isFinite(maxY)
      ? [minX, minY, maxX, maxY]
      : null;

  return {
    mosaic,
    scenes,
    excluded,
    bounds3857: unionBounds,
    epsgCodes: Array.from(epsgSet).sort((a, b) => a - b),
    formulaEnv,
    inputCount: items.length,
    filteredCount: scenes.length,
  };
}

export interface StacSearchBackend {
  search(req: StacSearchRequest, opts: SearchStacOptions): Promise<StacFeatureCollection>;
}
export class StacApiBackend implements StacSearchBackend {
  private readonly endpoint: string;
  private readonly fetchImpl: typeof fetch;
  private readonly requests: RequestScope | undefined;
  constructor(endpoint = EARTH_SEARCH_V1_ENDPOINT, fetchImpl: typeof fetch = fetch, requests?: RequestScope) {
    this.endpoint = endpoint;
    this.fetchImpl = fetchImpl;
    this.requests = requests;
  }
  search(req: StacSearchRequest, opts: SearchStacOptions): Promise<StacFeatureCollection> {
    return searchStac(this.endpoint, req, this.fetchImpl, this.requests && !opts.requests ? { ...opts, requests: this.requests } : opts);
  }
}

export interface LazyStacCatalogOptions {
  /**
   * Access scope (`createRequestContext` in rastergeist.js). Closing it clears every cached
   * item, region and header-pack page, aborts in-flight searches and rejects later calls;
   * packs install with the scope's id so a worker of another scope refuses them. Its routes
   * sign the default backend's searches (`"stac-search"`) and header-pack reads
   * (`"header-pack"`) before `fetchImpl`.
   */
  requests?: RequestScope;
  backend?: StacSearchBackend;
  headerPack?: HeaderPackOption;
  collection?: PackCollection;
  packTrust?: PackTrust;
  installHeaderPack?: PackInstaller;
  endpoint?: string;
  collections?: string[];
  limit?: number;
  query?: Record<string, Record<string, unknown>>;
  datetime?: string;
  /** Prefetch margin for an uncovered viewport (default: 0.25). Covered cells never trigger padding-only queries. */
  padFraction?: number;
  fetchImpl?: typeof fetch;
  /**
   * Maximum cached items (default: 2000). Beyond it the least-recently-used items (inserted,
   * re-fetched or returned by `visibleItems` least recently) are evicted. An evicted
   * footprint invalidates its cells in every search that returned the item.
   */
  maxItems?: number;
  /**
   * Maximum remembered covered regions (default: 256). Regions contained in a newer region are
   * merged into it; beyond the cap the least-recently-hit region is forgotten (a later pan there
   * simply re-queries).
   */
  maxRegions?: number;
  /**
   * Deadline per discovery in ms (default: 15000; `0` or `Infinity` disables). If the first page
   * has not arrived, every caller waiting on it rejects with a `TimeoutError`; later expiry
   * keeps what was found.
   */
  timeoutMs?: number;
  /**
   * `0` disables gap-fill. Maximum number of targeted follow-up searches (default: 1) per
   * discovery, when the first page was truncated and part of the viewport has no clear scene.
   */
  maxGapRequests?: number;
  /**
   * Cloud cover (%) a scene may have to count as filling a gap, and the cap of the follow-up
   * search; never looser than the search's own cap. Default: adaptive, the 20th percentile of
   * the first page's cloud cover held within 5..20 (15 when the page reports none).
   */
  gapCloudCover?: number;
}

/**
 * The search parameters (besides the bbox) that key coverage and in-flight sharing. Pass the
 * same values to `isCovered`, `ensureCoverage` and `visibleItems`.
 */
export interface CoverageQuery {
  /** Optional cloud cover upper bound pushed down to the STAC API query. */
  maxCloudCover?: number;
  /** Optional STAC datetime filter string (default: the catalog's `datetime`). */
  datetime?: string;
  /**
   * The exact window that `datetime` was widened from (see `dateRangeDatetime`). It is not part of
   * the coverage key, but only scenes inside it count as covering the viewport.
   */
  dateRange?: StacDateRange;
  /** Override the discovery pass limit, including zero to disable follow-ups. */
  maxGapRequests?: number;
  /** Target visible gaps at this cloud threshold instead of the adaptive threshold. */
  gapCloudCover?: number;
  /** Asset bands used to assess fill-mode holes (default: red and nir). */
  gapAssets?: readonly MosaicAssetSpec[];
  /** Override per-request feature limit. */
  limit?: number;
}

export interface EnsureCoverageOptions extends CoverageQuery {
  /** Force a fresh STAC API request even if the viewport is already covered. */
  force?: boolean;
  /**
   * Abandons this call: it rejects at once with the signal's reason (an `AbortError` unless the
   * signal carries another error). The underlying search is aborted only once every caller
   * sharing it has abandoned it; callers that passed no signal keep it alive.
   */
  signal?: AbortSignal;
  /**
   * Deadline for a discovery this call starts (default: the catalog's `timeoutMs`). Once the
   * first page has arrived, expiry keeps what was found instead of rejecting.
   */
  timeoutMs?: number;
  /**
   * Called after page 1 arrives when gap-fill follow-ups are about to run. Page-1 items are
   * staged into the cache (without marking the region covered yet) before invoking `onPage`,
   * allowing callers to pipeline COG header fetches during follow-up STAC RTTs.
   */
  onPage?: (features: readonly StacItem[]) => void;
}

export interface BuildVisibleMosaicOptions extends BuildMosaicOptions {
  /** Pin visible scenes above newcomers (default: false for direct builds, true in the viewport controller). */
  sticky?: boolean;
  /** Formula identity; changing it resets scene pins. */
  formula?: string;
  /** Additional caller identity for a ranking configuration or formula. */
  rankKey?: string | number;
  /** Restrict the cached items to those matching these search parameters (see `visibleItems`). */
  query?: CoverageQuery;
  /**
   * One viewport's own painter stack (from an earlier build's `painterStack`; `null` starts
   * fresh). When given, the build neither reads nor writes the catalog-wide stack, so builds for
   * other viewports cannot destabilize this one. Absent: the catalog-wide stack is used.
   */
  painterStack?: PainterStack | null;
  /**
   * This build is an explicit re-rank: it ignores pins (as `sticky: false`) and reports
   * `stack.reason: "rerank"`. The owner of a per-viewport `painterStack` passes it for as long
   * as its re-rank is pending; the catalog keeps no re-rank state for such stacks.
   */
  rerank?: boolean;
}

/** The sticky ranking a build leaves behind: painter order by scene key, and its ranking identity. */
export interface PainterStack {
  key: string;
  pins: ReadonlyMap<string, number>;
}

export interface SceneStackInfo {
  mode: "sticky" | "ranked";
  reason: "initial" | "pan" | "rank-change" | "rerank" | "ranked";
  /** Number of active scenes retained in their previous priority order. */
  kept: number;
  /** Alias of kept for telemetry. */
  pinned: number;
  /** Displayed scenes without a retained pin in this build. */
  appended: number;
  /** Previously displayed scenes absent from this build. */
  dropped: number;
  /** Displayed scenes below at least one worse-ranked displayed scene. */
  outranked: number;
  pinnedIds: string[];
  appendedIds: string[];
  /** Painter indices are unambiguous even when two collections share a STAC item id. */
  pinnedOrders: number[];
  appendedOrders: number[];
}

export interface BuiltVisibleMosaic extends BuiltMosaic {
  /** Fraction of sampled viewport cells inside selected footprints when fillViewport is on. */
  footprintCoverage?: number;
  stack: SceneStackInfo;
  /** Pass to the next build of the same viewport as `painterStack` to keep its ranking sticky. */
  painterStack: PainterStack;
}

/** Counts use the grid of the request. A zoom-out can count child cells when
 * combining cached coverage from different levels (up to two levels deeper). */
export interface StacCellDelta {
  /** Cells served from cache or an existing search. */
  cellsSaved: number;
  /** Cells already covered by cached search results. */
  cellsHit: number;
  /** Newly requested cells (adjacent cells may share a POST). */
  cellsQueried: number;
  /** Cells served by an existing in-flight request. */
  cellsShared: number;
}

export interface EnsureCoverageResult extends StacCellDelta {
  fetched: boolean;
  /** True when this call joined a search another caller had already started. */
  shared: boolean;
  added: number;
  totalCached: number;
  stacQueries: number;
  cacheHits: number;
  /**
   * True when bounded gap-fill left holes or a follow-up failed. Successful pages stay
   * cached. Revisit to resume remaining holes. Failures and capacity limits impose a
   * short cooldown before retrying (`force: true` bypasses it).
   */
  partial: boolean;
}

/** Resolved search parameters of a `CoverageQuery` against the catalog's defaults. */
interface SearchParams {
  /** Exact request parameters other than the bbox: in-flight sharing and exact coverage. */
  key: string;
  /** `key` without the pushed-down cloud cap and the limit. */
  familyKey: string;
  /** `familyKey` without the datetime. */
  scopeKey: string;
  /** Pushed-down `eo:cloud_cover` upper bound; `Infinity` when none is pushed down. */
  cloud: number;
  /** The query's exact `dateRange`. Not in `key`: it can differ between searches that share one. */
  exact: TimeRange;
  gapCloudCover?: number;
  gapAssets?: readonly MosaicAssetSpec[];
  maxGapRequests: number;
  request: Omit<StacSearchRequest, "bbox">;
}

type Rect = [number, number, number, number];

/** Finest discovery grid: 2^14 cells per side, each approximately 2.45 km wide. */
export const MAX_STAC_GRID_LEVEL = 14;

function rectsEqual(a: readonly number[], b: readonly number[]): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3];
}

function footprintsEqual(a: Footprint | undefined, b: Footprint | undefined): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const pa = a[i]!, pb = b[i]!;
    if (pa.length !== pb.length) return false;
    for (let j = 0; j < pa.length; j++) {
      const ra = pa[j]!, rb = pb[j]!;
      if (ra.length !== rb.length) return false;
      for (let k = 0; k < ra.length; k++) {
        if (ra[k] !== rb[k]) return false;
      }
    }
  }
  return true;
}

function itemMetaSemanticallyEqual(a: ItemMeta, b: ItemMeta): boolean {
  if (a === b) return true;
  if (
    a.boundsParts3857.length !== b.boundsParts3857.length ||
    a.boundsParts3857.some((p, i) => !rectsEqual(p, b.boundsParts3857[i]!))
  ) {
    return false;
  }
  if (
    a.cloud !== b.cloud ||
    a.timeStart !== b.timeStart ||
    a.timeEnd !== b.timeEnd ||
    a.timestamp !== b.timestamp ||
    a.vague !== b.vague ||
    a.exact !== b.exact
  ) {
    return false;
  }
  return footprintsEqual(a.footprint, b.footprint);
}

function clippedViews(view: readonly number[]): Rect[] {
  if (!view.every(Number.isFinite) || view[0]! > view[2]! || view[1]! > view[3]!) {
    throw new RangeError("Expected finite, ordered viewport bounds in EPSG:3857");
  }
  const y0 = Math.max(-ORIGIN_SHIFT, view[1]!);
  const y1 = Math.min(ORIGIN_SHIFT, view[3]!);
  if (y0 >= y1 || view[0]! >= view[2]!) return [];
  if (view[2]! - view[0]! >= WORLD) {
    return [[-ORIGIN_SHIFT, y0, ORIGIN_SHIFT, y1]];
  }
  const shift = Math.floor((view[0]! + ORIGIN_SHIFT) / WORLD) * WORLD;
  let x0 = view[0]! - shift;
  let x1 = view[2]! - shift;
  if (x0 >= ORIGIN_SHIFT) {
    x0 -= WORLD;
    x1 -= WORLD;
  } else if (x0 < -ORIGIN_SHIFT) {
    x0 += WORLD;
    x1 += WORLD;
  }
  if (x1 <= ORIGIN_SHIFT) {
    return x0 < x1 ? [[x0, y0, x1, y1]] : [];
  }
  const out: Rect[] = [];
  if (x0 < ORIGIN_SHIFT) out.push([x0, y0, ORIGIN_SHIFT, y1]);
  const westEnd = Math.min(ORIGIN_SHIFT, x1 - WORLD);
  if (westEnd > -ORIGIN_SHIFT) out.push([-ORIGIN_SHIFT, y0, westEnd, y1]);
  return out;
}

function gridLevel(view: Rect): number {
  const extent = Math.max(view[2] - view[0], view[3] - view[1]);
  // An unpadded viewport intersects at most two cells per axis.
  return Math.min(MAX_STAC_GRID_LEVEL, Math.max(0, Math.floor(Math.log2(WORLD / extent))));
}

function cellBounds(cells: Rect, level: number): Rect {
  const count = 2 ** level, size = WORLD / count;
  const meters = (i: number) => (i - count / 2) * size;
  return [meters(cells[0]), meters(cells[1]), meters(cells[2]), meters(cells[3])];
}

function cellRect(bounds: readonly number[], level: number, contained = false): Rect {
  const count = 2 ** level, size = WORLD / count;
  const edge = (meters: number, ceil: boolean) => {
    // Verify candidate edges in world coordinates. Adding count/2 to a float
    // can otherwise erase tiny remainders immediately west of a grid line.
    let i = Math.floor(meters / size + count / 2);
    if ((i - count / 2) * size > meters) i--;
    if ((i + 1 - count / 2) * size <= meters) i++;
    if (ceil && (i - count / 2) * size < meters) i++;
    return Math.max(0, Math.min(count, i));
  };
  return [edge(bounds[0]!, contained), edge(bounds[1]!, contained),
    edge(bounds[2]!, !contained), edge(bounds[3]!, !contained)];
}

/** Move a dyadic rectangle between levels, retaining only complete cells on coarsening. */
function atLevel(rect: Rect, from: number, to: number): Rect {
  const scale = 2 ** (to - from);
  return [Math.ceil(rect[0] * scale), Math.ceil(rect[1] * scale),
    Math.floor(rect[2] * scale), Math.floor(rect[3] * scale)];
}

function cellCount(rectangles: Rect[]): number {
  return rectangles.reduce((sum, [w, s, e, n]) => sum + Math.max(0, e - w) * Math.max(0, n - s), 0);
}

/** Disjoint horizontal strips above/below the overlap and side strips alongside it. */
function subtractCells(rectangles: Rect[], covered: Rect): Rect[] {
  const remaining: Rect[] = [];
  for (const rect of rectangles) {
    const [w, s, e, n] = rect;
    const left = Math.max(w, covered[0]), right = Math.min(e, covered[2]);
    const bottom = Math.max(s, covered[1]), top = Math.min(n, covered[3]);
    if (left >= right || bottom >= top) {
      remaining.push(rect);
      continue;
    }
    if (s < bottom) remaining.push([w, s, e, bottom]);
    if (top < n) remaining.push([w, top, e, n]);
    if (w < left) remaining.push([w, bottom, left, top]);
    if (right < e) remaining.push([right, bottom, e, top]);
  }
  return remaining;
}

/** Merge each row's adjacent runs, then extend matching runs into the next row.
 * Sweep only the y edges where membership changes, even on a world-wide query. */
function rowRuns(rects: Rect[]): Rect[] {
  if (rects.length < 2) return rects;
  const cuts = [...new Set(rects.flatMap(r => [r[1], r[3]]))].sort((a, b) => a - b);
  const out: Rect[] = [];
  let previous = new Map<string, Rect>();
  for (let i = 1; i < cuts.length; i++) {
    const south = cuts[i - 1]!, north = cuts[i]!;
    const intervals = rects.filter(r => r[1] <= south && r[3] >= north).sort((a, b) => a[0] - b[0]);
    const current = new Map<string, Rect>();
    for (let j = 0; j < intervals.length;) {
      const first = intervals[j++]!;
      const west = first[0];
      let east = first[2];
      while (j < intervals.length && intervals[j]![0] <= east) east = Math.max(east, intervals[j++]![2]);
      const key = west + "/" + east;
      const run = previous.get(key);
      if (run) {
        run[3] = north;
        current.set(key, run);
      } else {
        const next: Rect = [west, south, east, north];
        out.push(next);
        current.set(key, next);
      }
    }
    previous = current;
  }
  return out;
}

/** The overlap of `a` and `b` when it has area, else undefined. */
function intersectRects(a: readonly number[], b: readonly number[]): Rect | undefined {
  const out: Rect = [Math.max(a[0]!, b[0]!), Math.max(a[1]!, b[1]!), Math.min(a[2]!, b[2]!), Math.min(a[3]!, b[3]!)];
  return out[2] > out[0] && out[3] > out[1] ? out : undefined;
}

/**
 * Whether gap-fill has looked at `area` of a truncated region: yes, no, or only through a failed
 * attempt. `holds` tells whether an assessment made for another exact range answers this one.
 */
function assessedState(region: CoveredRegion, area: Rect, holds: (made: TimeRange) => boolean): "yes" | "no" | "partial" {
  if (!region.assessed) return "yes";
  const now = Date.now();
  for (const a of region.assessed) {
    if (!bboxContains(a.rect, area)) continue;
    if (a.retryAt === undefined) {
      if (holds(a.exact)) return "yes";
    } else if (now < a.retryAt && holds(a.exact)) return "partial";
  }
  return "no";
}

function emptyDelta(): StacCellDelta {
  return { cellsHit: 0, cellsQueried: 0, cellsShared: 0, cellsSaved: 0 };
}

interface CoveredRegion {
  level?: number;
  /** Remaining covered grid rectangles. Absent for caller-seeded, exact bounds. */
  cells?: Rect[];
  bounds: [number, number, number, number];
  /** Ids the region's search returned; eviction invalidates the item's overlapping cells. */
  itemIds: Set<string>;
  params: SearchParams;
  /** The search returned every match (not truncated by its `limit`). */
  complete: boolean;
  /** Set when the follow-up failed: the region stops counting as covered at this time. */
  retryAt?: number;
  /**
   * Truncated regions only: the viewport areas whose holes gap-fill has assessed. The first page
   * answers for the whole snapped request rectangle, but only these parts were checked for holes.
   */
  assessed?: Array<{ rect: Rect; exact: TimeRange; retryAt?: number }>;
  /** Rotate supplemental searches across remaining holes on repeated visits. */
  gapPass?: number;
  /** Oldest timestamp of the first page (the cursor for the first gap-fill follow-up), if it was ordered and not cut to an exact range. */
  cursor?: number | null;
}

interface CachedItem {
  item: StacItem;
  meta: ItemMeta;
  regions: Set<CoveredRegion>;
  /** Changes whenever the cache replaces this item, so claims built on the old one can be voided. */
  revision: number;
}

/** Remembered gap-assessment areas per truncated region. */
const MAX_ASSESSED = 16;

interface SearchOutcome {
  added: number;
  complete: boolean;
  partial: boolean;
}

/** A truncated region whose first page is reusable but whose `view` has not been assessed. */
interface AssessTask {
  region: CoveredRegion;
  view: Rect;
}

interface InFlightSearch {
  level: number;
  /** Request parameters other than the bbox; only identical searches (`params.key`) are shared. */
  params: SearchParams;
  /** Half-open integer cell rectangle reserved by this request. */
  cells: Rect;
  /** Viewport area whose holes this discovery will assess if its first page is truncated. */
  gapView?: Rect;
  controller: AbortController;
  waiters: number;
  settled: boolean;
  complete: boolean;
  /** Gap-fill stopped before the holes were resolved. */
  partial: boolean;
  promise: Promise<number>;
  /** Set for a gap-assessment of a cached truncated page rather than a bbox discovery. */
  assess?: AssessTask;
  /** Waiter callbacks notified when page 1 arrives before gap-fill follow-ups. */
  onPageListeners: Set<(features: readonly StacItem[]) => void>;
  /** Staged page-1 features if page 1 already arrived while gap-fill is still running. */
  stagedPage?: readonly StacItem[];
}

/**
 * In-memory spatial cache of discovered `StacItem`s keyed by collection and id for lazy global
 * pan/zoom coverage. Subtracts previously searched Web Mercator cells from the viewport
 * before making STAC API calls, and strictly pre-filters items by bbox intersection
 * before building `render({ mosaic })` payloads so the engine never probes off-screen COGs.
 *
 * Invariants:
 * - Bounded memory: at most `maxItems` items (true LRU, touched on insert and visibility) and
 *   `maxRegions` covered regions.
 * - Coverage never lies: coverage is keyed by the search parameters (`CoverageQuery`: cloud
 *   cap, datetime, limit, plus the catalog's collections and query). A region covers a request
 *   only if it was searched with exactly the same parameters, or if its search was complete (not
 *   truncated by `limit`) with the same collections/datetime/query and a cloud cap at least as
 *   loose, so its results are a superset. A stricter search never covers a looser one. A region
 *   covers a cell only while the matching items returned there remain cached. A truncated search
 *   also has to have been checked for the query's exact `dateRange`, which can be narrower than
 *   its `datetime`: scenes between the two never count as covering anything.
 * - Gap-fill discovery: when the first page is truncated and part of the viewport has
 *   no scene with cloud cover <= `gapCloudCover`, each follow-up search queries a fresh `MultiPoint`
 *   sample of just those holes. Its `limit` shrinks with the uncovered share and never exceeds
 *   the room `maxItems` leaves beside the scenes the region relies on (no room: no follow-up).
 *   The padding around the viewport is not gap-filled.
 *   A failed or timed-out follow-up keeps earlier pages and marks the result `partial`; the
 *   region then covers only its exact parameters, for 30 s, before being searched again.
 * - Concurrent `ensureCoverage` calls with identical parameters join searches for overlapping
 *   cells. The uncovered cells become disjoint rectangular discoveries (each a POST, plus its
 *   gap-fill follow-ups).
 * - Abort semantics: each caller may abandon its own wait (`signal`); the HTTP request is
 *   aborted only when every waiter has abandoned it, or when `timeoutMs` elapses
 *   (`TimeoutError`), `abort()` or `clear()` is called. Aborted discoveries never enter the cache.
 * - Items are treated as immutable: their EPSG:3857 bbox, timestamp and cloud cover are derived
 *   once on insert, so culling and sorting never repeat projection or date parsing.
 */
export class LazyStacCatalog {
  private readonly requests: RequestScope | null;
  private readonly backend: StacSearchBackend;
  private readonly pack?: HeaderPackClient;
  private readonly embeddedHeaders: Pick<SearchStacOptions, "installHeaderPack" | "packTrust">;
  private collections: string[];
  private readonly limit: number;
  private readonly baseQuery?: Record<string, Record<string, unknown>>;
  /** The constructor's `datetime`, which applies to every query that sets none. */
  readonly baseDatetime?: string;
  private readonly padFraction: number;
  private readonly maxItems: number;
  private readonly maxRegions: number;
  private readonly timeoutMs: number;
  private readonly maxGapRequests: number;
  private readonly gapCloudCover: number | undefined;

  /** Insertion order is recency order: the first entry is the least recently used. */
  private readonly itemsById = new Map<string, CachedItem>();
  /** Least recently hit first. */
  private fetchedRegions: CoveredRegion[] = [];
  private readonly inFlight = new Set<InFlightSearch>();
  private readonly metaOf: MetaLookup = (item) => {
    const entry = this.itemsById.get(itemKey(item));
    return entry && entry.item === item ? entry.meta : computeItemMeta(item);
  };
  private painterStack: PainterStack | null = null;
  // Associate recent per-viewport rankings with the returned stack so independent controllers
  // and speculative previews cannot advance each other's priorities. Exact or high-overlap
  // (IoU >= 0.65, similar zoom) revisits restore that viewport's pins without leaking side-trip
  // pins into unrelated zoom-outs.
  private histories = new WeakMap<
    PainterStack,
    Map<string, { bounds: readonly [number, number, number, number]; pins: PainterStack["pins"] }>
  >();
  /** Bumped by `clear()`: a discovery started under an older generation must not commit. */
  private catalogGeneration = 0;
  private revisionSeq = 0;
  /** `rerank()` was called and the catalog-wide stack has not been rebuilt since. Never read or written by builds with their own `painterStack`. */
  private rerankRequested = false;
  private recentDelta = emptyDelta();
  private totalDelta = emptyDelta();
  /** Cell counts for the most recently started ensureCoverage call. */
  get lastDelta(): Readonly<StacCellDelta> { return { ...this.recentDelta }; }
  /** Cumulative cell counts since the last clear(). */
  get deltaStats(): Readonly<StacCellDelta> { return { ...this.totalDelta }; }
  private requestsMade = 0;
  private cacheOnlyCalls = 0;
  private sharedCalls = 0;
  private evictionCount = 0;
  get stacQueries(): number { return this.requestsMade; }
  get cacheHits(): number { return this.cacheOnlyCalls; }
  /** `ensureCoverage` calls that joined an in-flight search instead of issuing a POST. */
  get sharedRequests(): number { return this.sharedCalls; }
  /** Items evicted by the `maxItems` bound. */
  get evictedItems(): number { return this.evictionCount; }

  constructor(opts: LazyStacCatalogOptions = {}) {
    const requests = opts.requests;
    if (requests?.closed) throw namedError("RequestContextClosedError", "RequestContext is closed");
    this.requests = requests ?? null;
    this.backend = opts.backend ?? new StacApiBackend(opts.endpoint, opts.fetchImpl, requests ?? undefined);
    const install = opts.installHeaderPack;
    const scoped: PackInstaller | undefined = install && requests
      ? (bytes, trust) => (requests.closed ? false : install(bytes, trust, { scopeId: requests.scopeId }))
      : install;
    this.embeddedHeaders = scoped ? { installHeaderPack: scoped, packTrust: opts.packTrust } : {};
    const packUrl = discoverHeaderPack(opts.headerPack, opts.collection);
    if (packUrl && install) this.pack = new HeaderPackClient(packUrl, {
      fetchImpl: opts.fetchImpl, install, trust: opts.packTrust, ...(requests ? { requests } : {}),
    });
    requests?.onClose(() => this.clear());
    this.collections = [...new Set(opts.collections ?? ["sentinel-2-l2a"])].sort();
    this.limit = opts.limit ?? 40;
    this.baseQuery = opts.query;
    this.baseDatetime = opts.datetime;
    this.padFraction =
      typeof opts.padFraction === "number" && Number.isFinite(opts.padFraction) && opts.padFraction >= 0
        ? opts.padFraction
        : 0.25;

    this.maxItems = positiveInteger(opts.maxItems, 2000);
    this.maxRegions = positiveInteger(opts.maxRegions, 256);
    this.timeoutMs =
      typeof opts.timeoutMs === "number" && opts.timeoutMs >= 0 ? opts.timeoutMs : 15000;
    this.maxGapRequests =
      typeof opts.maxGapRequests === "number" && opts.maxGapRequests >= 0
        ? Math.floor(opts.maxGapRequests)
        : 1;
    this.gapCloudCover =
      typeof opts.gapCloudCover === "number" && Number.isFinite(opts.gapCloudCover)
        ? opts.gapCloudCover
        : undefined;
  }

  get size(): number {
    return this.itemsById.size;
  }

  /** Number of remembered covered regions. */
  get regionCount(): number {
    return this.fetchedRegions.length;
  }

  /** Number of STAC searches currently in flight. */
  get pendingRequests(): number {
    return this.inFlight.size;
  }

  allItems(): StacItem[] {
    return Array.from(this.itemsById.values(), (entry) => entry.item);
  }

  /** Switch the discovery collections, dropping old coverage, cached scenes and sticky priority. */
  setCollections(collections: readonly string[]): void {
    const next = [...new Set(collections)].sort();
    if (next.length === this.collections.length && next.every((id, i) => id === this.collections[i])) return;
    this.clear();
    this.collections = next;
  }

  /** Aborts every in-flight search (waiters reject with an `AbortError`) and empties the cache. */
  clear(): void {
    this.catalogGeneration++;
    this.pack?.invalidate();
    this.abort();
    this.rerank();
    this.histories = new WeakMap();
    this.rerankRequested = false;
    this.recentDelta = emptyDelta();
    this.totalDelta = emptyDelta();
    this.itemsById.clear();
    this.fetchedRegions = [];
    this.requestsMade = 0;
    this.cacheOnlyCalls = 0;
    this.sharedCalls = 0;
    this.evictionCount = 0;
  }

  /** Aborts every in-flight search; all of their waiters reject with an `AbortError`. */
  abort(): void {
    for (const search of [...this.inFlight]) {
      this.inFlight.delete(search);
      search.controller.abort(namedError("AbortError", "STAC search aborted"));
    }
  }

  /**
   * True when every viewport cell has cached coverage for these search parameters, or the
   * caller explicitly seeded coverage of the viewport using `addItems`.
   */
  isCovered(
    viewportBounds3857: readonly [number, number, number, number],
    query: CoverageQuery = {},
  ): boolean {
    const views = clippedViews(viewportBounds3857);
    if (!views.length) return false;
    const params = this.searchParams(query);
    // Mirrors ensureCoverage: a truncated search answers only for the exact (padded) cells it was.
    return views.every((view) => {
      const level = gridLevel(view);
      const own = this.coverage(view, level, params, false, view);
      if (!own.missing.length) return !own.assess.length;
      if (!(this.padFraction > 0)) return false;
      const wide = this.coverage(this.padded(view), level, params, false, view);
      return !wide.missing.length && !wide.assess.length;
    });
  }

  async readHeaderPacks(bounds: readonly [number, number, number, number], opts: CoverageQuery, signal: AbortSignal): Promise<void> {
    if (!this.pack) return;
    await Promise.all(clippedViews(bounds).map(view => this.pack!.read(bounds3857ToBbox4326(this.padded(view)),
      { datetime: opts.datetime ?? this.baseDatetime, signal })));
  }

  /** The view grown by `padFraction` on every side, clamped to the Web Mercator square. */
  private padded(view: Rect): Rect {
    const dx = (view[2] - view[0]) * this.padFraction;
    const dy = (view[3] - view[1]) * this.padFraction;
    return [
      Math.max(-ORIGIN_SHIFT, view[0] - dx),
      Math.max(-ORIGIN_SHIFT, view[1] - dy),
      Math.min(ORIGIN_SHIFT, view[2] + dx),
      Math.min(ORIGIN_SHIFT, view[3] + dy),
    ];
  }

  /** Forget regions whose failed gap-fill follow-up has waited long enough to be retried. */
  private expireRetries(): void {
    const now = Date.now();
    const expired = this.fetchedRegions.filter((r) => r.retryAt !== undefined && now >= r.retryAt);
    if (!expired.length) return;
    this.fetchedRegions = this.fetchedRegions.filter((r) => !expired.includes(r));
    for (const region of expired) this.detachRegion(region);
  }

  /**
   * The view's cells at the finest level any claim needs, and which of them are still missing.
   * Complete regions are subtracted first; what remains is the residual, and each residual
   * rectangle (or the whole view) may be answered by a truncated search of exactly that
   * rectangle. `partial` is set when only a region whose gap-fill follow-up failed answers.
   * `assess` lists truncated first pages that answer for the cells but whose gap-fill never
   * looked at `assessView` (the viewport itself, without padding).
   */
  private coverage(view: Rect, target: number, params: SearchParams, force = false, assessView: Rect = view) {
    this.expireRetries();
    const targetCells = cellRect(view, target);
    const envelope = cellBounds(targetCells, target);
    // Compare mixed-scale claims on one integer lattice. Descend at most two
    // generations on zoom-out; complete ancestors always satisfy descendants.
    // Truncated (complete === false) regions may only satisfy their exact
    // identical search bbox and params, never spatial containment or subdivision.
    const limit = Math.min(MAX_STAC_GRID_LEVEL, target + 2);
    let level = target;
    for (const r of this.fetchedRegions) {
      if (r.complete && regionCovers(r, params) && bboxesIntersect(envelope, r.bounds)) {
        // Exact addItems seeds may cover only some children of the target cell.
        const stored = r.level ?? (bboxContains(r.bounds, view) ? target : limit);
        level = Math.max(level, Math.min(limit, stored));
      }
    }
    for (const s of this.inFlight) {
      if (s.assess) continue;
      if (s.params.key === params.key && bboxesIntersect(envelope, cellBounds(s.cells, s.level))) {
        level = Math.max(level, Math.min(limit, s.level));
      }
    }
    const cells = atLevel(targetCells, target, level);
    let missing = [cells];
    const assess: AssessTask[] = [];
    if (force) return { cells, missing, level, partial: false, assess };
    const touched = new Set<CoveredRegion>();
    for (let i = this.fetchedRegions.length - 1; i >= 0 && missing.length; i--) {
      const r = this.fetchedRegions[i]!;
      if (!r.complete || !regionCovers(r, params) || !bboxesIntersect(envelope, r.bounds)) continue;
      const before = cellCount(missing);
      if (r.level === undefined && bboxContains(r.bounds, view)) {
        missing = []; // addItems() may explicitly seed an exact sub-cell viewport.
      } else if (r.cells && r.level !== undefined) {
        for (const covered of r.cells) missing = subtractCells(missing, atLevel(covered, r.level, level));
      } else {
        missing = subtractCells(missing, cellRect(r.bounds, level, true));
      }
      if (cellCount(missing) < before) touched.add(r);
    }
    let partial = false;
    if (missing.length) {
      // One residual planner for every claim: a truncated search answers only its exact rectangle.
      const exact = (rect: Rect): CoveredRegion | undefined => {
        let retry: CoveredRegion | undefined;
        for (let i = this.fetchedRegions.length - 1; i >= 0; i--) {
          const r = this.fetchedRegions[i]!;
          if (r.complete || r.params.key !== params.key || r.level !== level) continue;
          if (r.cells?.length !== 1 || !rectsEqual(r.cells[0]!, rect)) continue;
          if (r.retryAt === undefined) return r;
          // A failed follow-up holds back only searches for the range it was made for.
          if (this.assessmentHolds(r, r.params.exact, params.exact)) retry ??= r;
        }
        return retry;
      };
      const answer = (r: CoveredRegion): void => {
        touched.add(r);
        if (r.retryAt !== undefined) {
          partial = true;
          return;
        }
        const area = intersectRects(assessView, r.bounds);
        if (!area || params.maxGapRequests <= 0) return;
        const state = assessedState(r, area, (made) => this.assessmentHolds(r, made, params.exact));
        if (state === "partial") partial = true;
        else if (state === "no") assess.push({ region: r, view: area });
      };
      const whole = exact(cells);
      if (whole) {
        answer(whole);
        missing = [];
      } else {
        const rest: Rect[] = [];
        for (const run of rowRuns(missing)) {
          const r = exact(run);
          if (r) answer(r);
          else rest.push(run);
        }
        missing = rest;
      }
    }
    if (touched.size) {
      this.fetchedRegions = [...this.fetchedRegions.filter((r) => !touched.has(r)), ...Array.from(touched).reverse()];
    }
    return { cells, missing, level, partial, assess };
  }

  /**
   * Insert `items` into the cache. With `coveredBounds3857`, the caller asserts they are every
   * item matching `query` (default: the catalog's base search) inside those bounds, so the
   * region then counts as covered for `query` and any stricter cloud cap or narrower datetime.
   */
  addItems(
    items: readonly StacItem[],
    coveredBounds3857?: readonly [number, number, number, number],
    query: CoverageQuery = {},
  ): number {
    if (!coveredBounds3857) return this.cacheItems(items, undefined);
    const params = this.searchParams(query);
    const pieces = clippedViews(coveredBounds3857);
    if (!pieces.length) return this.cacheItems(items, undefined);
    let added = 0;
    for (const bounds of pieces) {
      added += this.cacheItems(items, this.newRegion(bounds, params, true));
    }
    return added;
  }

  private newRegion(
    bounds: readonly [number, number, number, number],
    params: SearchParams,
    complete: boolean,
  ): CoveredRegion {
    return { bounds: [bounds[0], bounds[1], bounds[2], bounds[3]], itemIds: new Set<string>(), params, complete };
  }

  /** `existing`: `region` is already registered, so only link its items. */
  private cacheItems(
    items: readonly StacItem[],
    region: CoveredRegion | undefined,
    metas?: ReadonlyMap<StacItem, ItemMeta>,
    existing = false,
    force = false,
  ): number {
    const retireAbsent = Boolean(force && region && !existing && region.complete && region.retryAt === undefined);
    const preRetiredCandidates = retireAbsent ? new Set<string>() : undefined;
    if (preRetiredCandidates && region) {
      for (const r of this.fetchedRegions) {
        if (!replacesRegion(region, r)) continue;
        for (const id of r.itemIds) preRetiredCandidates.add(id);
      }
    }
    let added = 0;
    for (const item of items) {
      if (!item || typeof item.id !== "string" || !item.id) continue;
      const key = itemKey(item);
      const prev = this.itemsById.get(key);
      const meta = prev && prev.item === item ? prev.meta : (metas?.get(item) ?? computeItemMeta(item));
      if (prev) {
        // A replacement can change drawable coverage without moving its footprint.
        const eligibilityChanged = prev.item.assets !== item.assets && [...prev.regions].some(r =>
          normalizeAssetSpecs(r.params.gapAssets).some(({ asset, band }) => {
            const a = prev.item.assets?.[asset], b = item.assets?.[asset];
            const x = a?.["raster:bands"]?.[band], y = b?.["raster:bands"]?.[band];
            return isCogAsset(a) !== isCogAsset(b) || x?.scale !== y?.scale || x?.offset !== y?.offset;
          }));
        if (eligibilityChanged || !itemMetaSemanticallyEqual(prev.meta, meta)) {
          this.invalidateItem(prev);
        }
        this.itemsById.delete(key);
      } else added++;
      const entry: CachedItem = {
        item,
        meta,
        regions: prev ? prev.regions : new Set<CoveredRegion>(),
        revision: prev && prev.item === item ? prev.revision : ++this.revisionSeq,
      };
      this.itemsById.set(key, entry);
      if (region) {
        region.itemIds.add(key);
        entry.regions.add(region);
      }
    }
    if (region && !existing) this.addRegion(region, force);
    if (preRetiredCandidates && region) {
      for (const id of preRetiredCandidates) {
        if (region.itemIds.has(id)) continue;
        const entry = this.itemsById.get(id);
        if (entry && entry.regions.size === 0) this.itemsById.delete(id);
      }
    }
    this.evictItems();
    return added;
  }

  async ensureCoverage(
    viewportBounds3857: readonly [number, number, number, number],
    opts: EnsureCoverageOptions = {},
  ): Promise<EnsureCoverageResult> {
    if (this.requests?.closed) throw namedError("RequestContextClosedError", "RequestContext is closed");
    if (opts.signal?.aborted) throw abortReason(opts.signal);
    const params = this.searchParams(opts);
    const views = clippedViews(viewportBounds3857);
    const delta = emptyDelta();
    if (!views.length) {
      this.recentDelta = delta;
      return this.result(false, false, 0, delta, false);
    }
    // Set when a region whose gap-fill follow-up failed answers for part of the viewport, or a
    // search this call relies on ends that way.
    let partial = false;
    const relied: InFlightSearch[] = [];
    const timeoutMs = opts.timeoutMs ?? this.timeoutMs;
    // The single residual planner: initial planning and the re-plan after a joined search turns
    // out truncated both subtract complete coverage, honour exact residual cooldowns, and join
    // an in-flight reservation before starting one.
    const plan = (force: boolean) => {
      const waits: Promise<number>[] = [];
      const sharedNonExact: InFlightSearch[] = [];
      const toStart: Array<{ cells: Rect; level: number; view: Rect; force: boolean }> = [];
      const toAssess: AssessTask[] = [];
      const counts = { hit: 0, shared: 0, queried: 0 };
      for (const view of views) {
        const targetLevel = gridLevel(view);
        let grid = this.coverage(view, targetLevel, params, force, view);
        if (this.padFraction && grid.missing.length) {
          grid = this.coverage(this.padded(view), targetLevel, params, force, view);
        }
        if (grid.partial) partial = true;
        let missing = grid.missing;
        counts.hit += cellCount([grid.cells]) - cellCount(missing);
        for (const task of grid.assess) {
          const running = [...this.inFlight].find(
            (s) => s.assess?.region === task.region && bboxContains(s.assess.view, task.view),
          );
          if (running) {
            if (!sameRange(running.params.exact, params.exact)) sharedNonExact.push(running);
            relied.push(running);
            waits.push(this.wait(running, opts.signal));
          } else if (!toAssess.some((t) => t.region === task.region && bboxContains(t.view, task.view))) {
            toAssess.push(task);
          }
        }
        for (const search of this.inFlight) {
          if (!missing.length) break;
          if (search.assess || search.params.key !== params.key) continue;
          const isExact = search.level === grid.level && rectsEqual(search.cells, grid.cells);
          const rest = subtractCells(missing, atLevel(search.cells, search.level, grid.level));
          const shared = cellCount(missing) - cellCount(rest);
          if (!shared) continue;
          counts.shared += shared;
          const waiterGapView = isExact ? intersectRects(view, cellBounds(search.cells, search.level)) : undefined;
          const sameGapView =
            isExact &&
            (params.maxGapRequests <= 0 ||
              !waiterGapView ||
              (sameRange(search.params.exact, params.exact) &&
                search.gapView !== undefined && bboxContains(search.gapView, waiterGapView)));
          if (!sameGapView) sharedNonExact.push(search);
          relied.push(search);
          waits.push(this.wait(search, opts.signal, opts.onPage));
          missing = rest;
        }
        counts.queried += cellCount(missing);
        for (const cells of rowRuns(missing)) {
          toStart.push({ cells, level: grid.level, view, force });
        }
      }
      return { waits, sharedNonExact, toStart, toAssess, counts };
    };
    const launch = (planned: ReturnType<typeof plan>) => {
      for (const task of planned.toAssess) {
        const search = this.startAssess(params, task, timeoutMs);
        if (search === null) partial = true;
        if (!search) continue;
        relied.push(search);
        planned.waits.push(this.wait(search, opts.signal));
      }
      for (const { cells, level, view, force } of planned.toStart) {
        const search = this.startSearch(params, cells, level, view, timeoutMs, force);
        relied.push(search);
        planned.waits.push(this.wait(search, opts.signal, opts.onPage));
      }
    };

    let planned = plan(Boolean(opts.force));
    delta.cellsHit += planned.counts.hit;
    delta.cellsShared += planned.counts.shared;
    delta.cellsQueried += planned.counts.queried;
    if (delta.cellsShared) this.sharedCalls++;
    delta.cellsSaved = delta.cellsHit + delta.cellsShared;
    this.recentDelta = delta;
    this.totalDelta.cellsHit += delta.cellsHit;
    this.totalDelta.cellsQueried += delta.cellsQueried;
    this.totalDelta.cellsShared += delta.cellsShared;
    this.totalDelta.cellsSaved += delta.cellsSaved;
    launch(planned);
    if (!planned.toStart.length && !planned.waits.length) {
      this.cacheOnlyCalls++;
      return this.result(false, false, 0, delta, partial);
    }
    let added = (await Promise.all(planned.waits)).reduce((sum, n) => sum + n, 0);

    // If we joined a broader in-flight search that turned out to be truncated, plan again now
    // that its completeness is known: the same planner joins or starts what is still missing.
    for (let pass = 0; pass < 4 && planned.sharedNonExact.some((s) => !s.complete); pass++) {
      if (opts.signal?.aborted) throw abortReason(opts.signal);
      planned = plan(false);
      const queried = planned.counts.queried;
      if (queried) {
        delta.cellsQueried += queried;
        this.recentDelta = { ...delta };
        this.totalDelta.cellsQueried += queried;
      }
      launch(planned);
      if (!planned.waits.length) break;
      added += (await Promise.all(planned.waits)).reduce((sum, n) => sum + n, 0);
    }
    if (relied.some((search) => search.partial)) partial = true;
    return this.result(true, delta.cellsShared > 0, added, delta, partial);
  }

  /**
   * Cached items whose bbox intersects the viewport and that match `query` as the STAC API would
   * filter them: `maxCloudCover` drops items above the cap or without `eo:cloud_cover`, and
   * `datetime` (an instant or `start/end` interval, open ends `..`) drops items whose acquisition
   * time lies outside it, as does `dateRange`. Absent fields do not filter. Returned items are LRU-touched.
   */
  visibleItems(
    viewportBounds3857: readonly [number, number, number, number],
    query: CoverageQuery = {},
  ): StacItem[] {
    const views = clippedViews(viewportBounds3857);
    if (!views.length) return [];
    const cap =
      typeof query.maxCloudCover === "number" && Number.isFinite(query.maxCloudCover)
        ? query.maxCloudCover
        : undefined;
    const interval = query.datetime !== undefined ? parseDatetimeInterval(query.datetime) : null;
    const { exact } = this.searchParams(query);
    const hits: CachedItem[] = [];
    for (const entry of this.itemsById.values()) {
      if (!matchesCoverage(entry.meta, views, cap, interval) || !inRange(exact, entry.meta.timestamp)) continue;
      hits.push(entry);
    }
    // LRU touch after the scan: re-inserting during iteration would revisit entries.
    for (const entry of hits) {
      const key = itemKey(entry.item);
      this.itemsById.delete(key);
      this.itemsById.set(key, entry);
    }
    return hits.map((entry) => entry.item);
  }

  buildVisibleMosaic(
    viewportBounds3857: readonly [number, number, number, number],
    opts: BuildVisibleMosaicOptions = {},
  ): BuiltVisibleMosaic {
    const visible = this.visibleItems(viewportBounds3857, opts.query);
    const filter = opts.filter;
    const key = JSON.stringify([filter, opts.query, opts.assets, opts.bandNames, opts.formula, opts.rankKey], (_, value: unknown) => {
      if (value && typeof value === "object" && !Array.isArray(value)) {
        return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)));
      }
      return value;
    });
    // An explicit painter stack belongs to one viewport; the catalog-wide one is the legacy default.
    const isolated = opts.painterStack !== undefined;
    // Re-rank intent has one owner per stack: the caller's `rerank` option, or for the
    // catalog-wide stack `rerank()`. A catalog-wide request never leaks into isolated builds.
    const reranking = opts.rerank === true || (!isolated && this.rerankRequested);
    const sticky = opts.sticky === true && opts.rerank !== true;
    const prev = (isolated ? opts.painterStack : this.painterStack) ?? { key: "", pins: new Map<string, number>() };
    const sameRank = prev.key === key;
    // Ignore sub-micrometre roundoff from an inverse camera movement, and fall back to the
    // highest-overlap recent view at a similar zoom (IoU >= 0.65) for approximate pan-backs.
    // Only priority is restored: eligibility, coverage and gap filling still use live items.
    const viewKey = viewportBounds3857.map(x => Math.round(x * 1e6)).join(",");
    const history = sticky && sameRank ? this.histories.get(prev) : undefined;
    const exactPins = history?.get(viewKey)?.pins;
    let matchedPins = exactPins;
    if (!matchedPins && history) {
      const [vx0, vy0, vx1, vy1] = viewportBounds3857;
      const vw = vx1 - vx0, vh = vy1 - vy0, vArea = vw * vh;
      const worldWidth = 2 * 20037508.342789244;
      if (vw > 0 && vh > 0) {
        let bestIou = 0.65;
        for (const entry of history.values()) {
          const [ex0, ey0, ex1, ey1] = entry.bounds;
          const ew = ex1 - ex0, eh = ey1 - ey0;
          if (ew <= 0 || eh <= 0) continue;
          const wr = ew / vw, hr = eh / vh;
          if (wr < 0.8 || wr > 1.25 || hr < 0.8 || hr > 1.25) continue;
          const shift = Math.round(((vx0 + vx1) - (ex0 + ex1)) / (2 * worldWidth)) * worldWidth;
          const ix = Math.min(vx1, ex1 + shift) - Math.max(vx0, ex0 + shift);
          const iy = Math.min(vy1, ey1) - Math.max(vy0, ey0);
          if (ix <= 0 || iy <= 0) continue;
          const inter = ix * iy;
          const iou = inter / (vArea + ew * eh - inter);
          if (iou >= bestIou) {
            bestIou = iou;
            matchedPins = entry.pins;
          }
        }
      }
    }
    const approxMatch = !exactPins && matchedPins !== undefined;
    let pins = sticky && sameRank ? matchedPins ?? prev.pins : undefined;
    // Scenes are chosen to cover the viewport; the caller's filter can still name another area.
    const coverFilter = filter && { coverageBounds3857: viewportBounds3857, ...filter };
    const buildOpts = coverFilter ? { ...opts, filter: coverFilter } : opts;
    let built = buildMosaicWithMeta(visible, buildOpts, this.metaOf, pins);
    const measureCoverage = (scenes: BuiltMosaic["scenes"]): number => {
      let total = 0, missing = 0;
      for (const view of clippedViews(viewportBounds3857)) {
        const grid = sampleGrid(view, VIEW_SAMPLES_FILL);
        const gaps = scanlineGaps(grid);
        for (const scene of scenes) {
          const footprint = this.itemsById.get(itemKey(scene))!.meta.footprint;
          if (footprint) gaps.subtract(scanCached(footprint, grid).spans);
        }
        // Wrapped fragments share a height but sample it with different row counts.
        total += view[2] - view[0];
        let missingWidth = 0;
        for (const row of gaps.rows) {
          for (let i = 0; i < row.length; i += 2) missingWidth += row[i + 1]! - row[i]!;
        }
        missing += missingWidth / grid.ny;
      }
      return total ? Math.max(0, 1 - missing / total) : 0;
    };
    let footprintCoverage: number | undefined;
    if (filter?.fillViewport) {
      footprintCoverage = measureCoverage(built.scenes);
      // Never let an approximate historical match sacrifice viewport coverage vs. prev.pins.
      if (approxMatch && footprintCoverage < 1) {
        const fallback = buildMosaicWithMeta(visible, buildOpts, this.metaOf, prev.pins);
        const fallbackCov = measureCoverage(fallback.scenes);
        if (fallbackCov > footprintCoverage) {
          built = fallback;
          pins = prev.pins;
          footprintCoverage = fallbackCov;
        }
      }
    }
    const reason = reranking ? "rerank" : !prev.key ? "initial" :
      !sameRank ? "rank-change" : sticky ? "pan" : "ranked";
    const stack: SceneStackInfo = { mode: sticky ? "sticky" : "ranked", reason,
      kept: 0, pinned: 0, appended: 0, dropped: 0, outranked: 0,
      pinnedIds: [], appendedIds: [], pinnedOrders: [], appendedOrders: [] };
    const next = new Map<string, number>();
    // With no filter, input order is the caller's painter priority. Explicit
    // filter:{} selects the default cloud ranking, including grid deduplication.
    const inputOrder = filter ? null : new Map(visible.map((item, index) => [itemKey(item), index]));
    let worstAbove: StacItem | undefined;
    // Inspect the final, drawable stack, after caps, grid dedup and scale
    // exclusions. A scene remains outranked on repeated builds if still buried.
    for (let i = built.scenes.length - 1; i >= 0; i--) {
      const scene = built.scenes[i]!;
      const id = itemKey(scene);
      const item = this.itemsById.get(id)!.item;
      next.set(id, scene.painterOrder);
      if (pins?.has(id)) {
        stack.pinnedIds.push(scene.id);
        stack.pinnedOrders.push(scene.painterOrder);
      } else {
        stack.appendedIds.push(scene.id);
        stack.appendedOrders.push(scene.painterOrder);
      }
      const better = worstAbove && (inputOrder
        ? inputOrder.get(id)! > inputOrder.get(itemKey(worstAbove))!
        : comparePriority(item, worstAbove, filter?.sortBy, this.metaOf) < 0);
      if (better) stack.outranked++;
      else worstAbove = item;
    }
    stack.kept = stack.pinned = stack.pinnedIds.length;
    if (!stack.pinned) stack.mode = "ranked";
    stack.appended = stack.appendedIds.length;
    for (const id of prev.pins.keys()) if (!next.has(id)) stack.dropped++;
    const touched = next.size > 0 || prev.pins.size > 0;
    const painterStack: PainterStack = { key: touched ? key : prev.key, pins: next };
    if (next.size || history) {
      const recent = new Map(history);
      recent.delete(viewKey);
      if (next.size) recent.set(viewKey, { bounds: [...viewportBounds3857], pins: next });
      if (recent.size > 32) recent.delete(recent.keys().next().value!);
      this.histories.set(painterStack, recent);
    }
    if (!isolated) {
      if (touched) this.rerankRequested = false;
      this.painterStack = painterStack;
    }
    if (!filter?.fillViewport) return { ...built, stack, painterStack };
    return { ...built, stack, painterStack, footprintCoverage };
  }

  /**
   * Discard the catalog-wide stack. The next build on it uses the current ranking from scratch.
   * Builds with their own `painterStack` are unaffected: their owner passes `rerank: true`.
   */
  rerank(): void {
    this.painterStack = null;
    this.rerankRequested = true;
  }

  /** Resolve `query` against the catalog's collections, limit, datetime and base query. */
  private searchParams(query: CoverageQuery): SearchParams {
    const cap =
      typeof query.maxCloudCover === "number" && Number.isFinite(query.maxCloudCover)
        ? query.maxCloudCover
        : undefined;
    // A pushed-down cap replaces any base `eo:cloud_cover` constraint.
    let rest = this.baseQuery;
    if (cap !== undefined && rest && "eo:cloud_cover" in rest) {
      const others: Record<string, Record<string, unknown>> = {};
      for (const [field, constraint] of Object.entries(rest)) {
        if (field !== "eo:cloud_cover") others[field] = constraint;
      }
      rest = others;
    }
    const stacQuery = cap !== undefined ? { ...(rest ?? {}), "eo:cloud_cover": { lte: cap } } : rest;
    const datetime = query.datetime ?? this.baseDatetime;
    const exact = dateRangeBounds(query.dateRange);
    const limit = query.limit ?? this.limit;
    const gapCloudCover = Number.isFinite(query.gapCloudCover) ? query.gapCloudCover : this.gapCloudCover;
    const maxGapRequests = Number.isFinite(query.maxGapRequests) && query.maxGapRequests! >= 0
      ? Math.floor(query.maxGapRequests!) : this.maxGapRequests;
    return {
      maxGapRequests, gapCloudCover, gapAssets: query.gapAssets,
      key: JSON.stringify([this.collections, limit, datetime ?? null, stacQuery ?? null, gapCloudCover, maxGapRequests, query.gapAssets]),
      familyKey: JSON.stringify([this.collections, datetime ?? null, rest ?? null]),
      scopeKey: JSON.stringify([this.collections, rest ?? null]),
      cloud: cap ?? Number.POSITIVE_INFINITY,
      exact: exact.some(Number.isFinite) ? exact : undefined,
      request: {
        collections: this.collections,
        limit,
        ...(datetime ? { datetime } : {}),
        ...(stacQuery ? { query: stacQuery } : {}),
      },
    };
  }

  private result(
    fetched: boolean,
    shared: boolean,
    added: number,
    delta: StacCellDelta,
    partial: boolean,
  ): EnsureCoverageResult {
    return {
      ...delta,
      fetched,
      shared,
      added,
      totalCached: this.itemsById.size,
      stacQueries: this.stacQueries,
      cacheHits: this.cacheHits,
      partial,
    };
  }

  private startSearch(
    params: SearchParams,
    cells: Rect,
    level: number,
    view: Rect,
    timeoutMs: number,
    force = false,
  ): InFlightSearch {
    const bounds = cellBounds(cells, level);
    // Gap-fill covers only the viewport part of this search, never its padding.
    const gapView: Rect = [
      Math.max(bounds[0], view[0]),
      Math.max(bounds[1], view[1]),
      Math.min(bounds[2], view[2]),
      Math.min(bounds[3], view[3]),
    ];
    const req: StacSearchRequest = { ...params.request, bbox: bounds3857ToBbox4326(bounds) };
    return this.launch(
      params,
      cells,
      level,
      timeoutMs,
      undefined,
      (signal, stagePage) => this.discover(params, cells, level, gapView, req, signal, force, stagePage),
      gapView[2] > gapView[0] && gapView[3] > gapView[1] ? gapView : undefined,
    );
  }

  /**
   * A truncated first page already cached for exactly these cells answers for `task.view` once
   * its holes were assessed. Starts that assessment (a gap-fill follow-up) when it needs a
   * request. Returns undefined for a covered view and null when capacity blocks assessment.
   */
  private startAssess(params: SearchParams, task: AssessTask, timeoutMs: number): InFlightSearch | null | undefined {
    const { region, view } = task;
    const reused = new Map<string, number>();
    const metas = new Map<StacItem, ItemMeta>();
    const page: StacItem[] = [];
    for (const id of region.itemIds) {
      const entry = this.itemsById.get(id);
      if (entry) page.push(entry.item);
    }
    const request = this.gapRequest(params, view, page, region.cursor ?? null, reused, metas, region.gapPass);
    if (!request) {
      if (request === null) region.retryAt = Date.now() + GAP_RETRY_MS;
      else {
        this.linkReused(region, reused);
        this.markAssessed(region, view, params.exact);
      }
      return request;
    }
    return this.launch(params, region.cells![0]!, region.level!, timeoutMs, task, (signal) =>
      this.assessRegion(params, region, view, request, reused, metas, signal),
    );
  }

  private launch(
    params: SearchParams,
    cells: Rect,
    level: number,
    timeoutMs: number,
    assess: AssessTask | undefined,
    run: (
      signal: AbortSignal,
      stagePage: (features: readonly StacItem[], metas: ReadonlyMap<StacItem, ItemMeta>) => number,
    ) => Promise<SearchOutcome>,
    gapView?: Rect,
  ): InFlightSearch {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
      timer = setTimeout(
        () => controller.abort(namedError("TimeoutError", `STAC search timed out after ${timeoutMs} ms`)),
        timeoutMs,
      );
    }
    const onPageListeners = new Set<(features: readonly StacItem[]) => void>();
    const stagePage = (features: readonly StacItem[], metas: ReadonlyMap<StacItem, ItemMeta>): number => {
      if (!onPageListeners.size || !features.length) return 0;
      const added = this.cacheItems(features, undefined, metas);
      search.stagedPage = features;
      for (const cb of [...onPageListeners]) cb(features);
      return added;
    };
    const search: InFlightSearch = {
      params,
      cells,
      level,
      ...(gapView ? { gapView } : {}),
      controller,
      waiters: 0,
      settled: false,
      complete: false,
      partial: false,
      onPageListeners,
      ...(assess ? { assess } : {}),
      promise: run(controller.signal, stagePage)
        .then((found) => {
          search.complete = found.complete;
          search.partial = found.partial;
          return found.added;
        })
        .finally(() => {
        search.settled = true;
        search.onPageListeners.clear();
        clearTimeout(timer);
        this.inFlight.delete(search);
      }),
    };
    search.promise.catch(() => undefined);
    this.inFlight.add(search);
    return search;
  }

  /** One counted POST that rejects as soon as `signal` aborts, even if `fetchImpl` ignores it. */
  private async request(req: StacSearchRequest, signal: AbortSignal): Promise<StacFeatureCollection> {
    if (this.requests?.closed) throw namedError("RequestContextClosedError", "RequestContext is closed");
    if (signal.aborted) throw signal.reason;
    let onAbort = () => {};
    const aborted = new Promise<never>((_, reject) => {
      onAbort = () => reject(signal.reason);
      signal.addEventListener("abort", onAbort, { once: true });
    });
    try {
      const collection = await Promise.race([this.backend.search(req, { ...this.embeddedHeaders, signal }), aborted]);
      if (signal.aborted) throw signal.reason;
      this.requestsMade++;
      return collection;
    } finally {
      signal.removeEventListener("abort", onAbort);
    }
  }

  /**
   * One discovery of a cell rectangle: the search itself, repeated with exact time bounds if its page
   * was truncated and overran them, then bounded gap-fill searches if holes remain in `view`. Everything is cached at once; an abort caches
   * nothing.
   */
  private async discover(
    params: SearchParams,
    cells: Rect,
    level: number,
    view: Rect,
    req: StacSearchRequest,
    signal: AbortSignal,
    force = false,
    stagePage?: (features: readonly StacItem[], metas: ReadonlyMap<StacItem, ItemMeta>) => number,
  ): Promise<SearchOutcome> {
    const generation = this.catalogGeneration;
    let first = await this.request(req, signal);
    this.assertLive(generation, signal);
    // A short page without matched counts can also reflect a server-side cap.
    // In fill mode check its drawable extent before trusting it as exhaustive.
    const exhaustive = (page: StacFeatureCollection) => {
      const uncertain = (params.gapCloudCover !== undefined || params.gapAssets !== undefined) && page.features.length > 0 &&
        page.complete === undefined && page.numberMatched === undefined && page.context?.matched === undefined;
      return !uncertain && isComplete(page, req.limit);
    };
    const complete = exhaustive(first);
    let found = [...first.features];
    let failed = false, remaining = false, pass = 0;
    // Scenes the filter will drop took up a truncated page: search the exact range for the rest.
    const datetime = complete ? undefined
      : exactDatetime(params, first.features.map((item) => (item ? getItemTimestamp(item) : null)));
    const retry = Boolean(datetime) && datetime !== req.datetime;
    if (retry) {
      try {
        first = await this.request({ ...req, datetime: datetime! }, signal);
        // Both pages hold the scenes inside the range: count each once against `maxItems`.
        const again = new Set(first.features.filter(Boolean).map(itemKey));
        found = [...found.filter((item) => item && !again.has(itemKey(item))), ...first.features];
      } catch {
        if (signal.aborted && !isTimeoutError(signal.reason)) throw signal.reason;
        failed = true;
      }
      this.assertLive(generation, signal);
    }
    // One scene shows no order, so its time could hide newer ones. With `limit: 1` it bounds the
    // follow-up all the same if the server says that more match and the budget lets another ask
    // without it, or if the server says nothing and the budget is that one follow-up.
    const lone = first.features.length === 1;
    const more = lone && !isComplete(first, undefined);
    const bounded = !lone || (req.limit === 1 && more === (params.maxGapRequests > 1));
    const cursor = bounded ? oldestIfDescending(first.features) : null;
    let stagedAdded = 0;
    const reused = new Map<string, number>();
    const metas = new Map<StacItem, ItemMeta>();
    const gapEnabled = params.maxGapRequests > 0 && view[2] > view[0] && view[3] > view[1];
    if (!complete && !failed && !(retry && exhaustive(first)) && gapEnabled) {
      const followUp = this.gapRequest(params, view, found, cursor, reused, metas);
      if (followUp === null) failed = true;
      else if (followUp) {
        if (stagePage && first.features.length) {
          stagedAdded = stagePage(first.features, metas);
        }
        ({ failed, remaining, pass } = await this.fillGaps(
          params, view, found, followUp, reused, metas, signal, generation, 0, more && cursor !== null));
      }
    }
    // One synchronous commit: nothing below the guard awaits. A catalog that was reset (or a
    // search that was aborted) while this resumed must not receive anything; a gap-fill timeout
    // deliberately still commits all successful pages.
    this.assertLive(generation, signal);
    // Cached scenes that made the follow-up smaller or unnecessary are part of the claim:
    // evicting or replacing one invalidates the region, and one already changed voids it.
    // A disabled follow-up budget cannot certify a truncated page. Keep the
    // items for previews, but let the next visit issue a new bbox request.
    const claim = (params.maxGapRequests > 0 || complete) && this.reusedHolds(reused);
    const region = claim ? this.newRegion(cellBounds(cells, level), params, complete) : undefined;
    if (region) {
      region.cells = [cells];
      region.level = level;
      if (!complete) {
        if (remaining) {
          region.assessed = [];
          region.gapPass = pass;
        } else this.markAssessed(region, view, params.exact);
        // A page cut to one exact range says nothing about scenes just outside it, nor one scene about order.
        region.cursor = retry || remaining || lone ? null : cursor;
      }
      if (failed) region.retryAt = Date.now() + GAP_RETRY_MS;
      this.linkReused(region, reused);
    }
    return { added: stagedAdded + this.cacheItems(found, region, metas, false, force), complete, partial: failed || remaining };
  }

  /** Throws when the catalog was reset since `generation` or `signal` aborted for any reason but its deadline. */
  private assertLive(generation: number, signal: AbortSignal): void {
    if (generation !== this.catalogGeneration) throw namedError("AbortError", "STAC catalog changed during search");
    if (signal.aborted && !isTimeoutError(signal.reason)) throw signal.reason;
  }

  /** True while every cached scene a claim relied on is still the one it was planned against. */
  private reusedHolds(reused: ReadonlyMap<string, number>): boolean {
    for (const [id, revision] of reused) if (this.itemsById.get(id)?.revision !== revision) return false;
    return true;
  }

  private linkReused(region: CoveredRegion, reused: ReadonlyMap<string, number>): void {
    for (const id of reused.keys()) {
      const entry = this.itemsById.get(id)!;
      region.itemIds.add(id);
      entry.regions.add(region);
      // Most recently used, so making room for this discovery evicts unrelated scenes first.
      this.itemsById.delete(id);
      this.itemsById.set(id, entry);
    }
  }

  /**
   * Whether the search just made for `searched` also answers `live`, the same query with another
   * `dateRange`. When that search certified nothing (its follow-ups are disabled or ran out), the
   * scenes it could have returned decide.
   */
  rangeHolds(
    viewportBounds3857: readonly [number, number, number, number], searched: CoverageQuery, live: CoverageQuery,
  ): boolean {
    if (this.isCovered(viewportBounds3857, live)) return true;
    if (this.isCovered(viewportBounds3857, searched)) return false;
    const made = this.searchParams(searched).exact, wanted = this.searchParams(live).exact;
    const areas = clippedViews(viewportBounds3857).map((view) => {
      const level = gridLevel(view);
      return cellBounds(cellRect(this.padded(view), level), level);
    });
    const times: (number | null)[] = [];
    for (const { meta } of this.itemsById.values()) if (matchesCoverage(meta, areas, undefined, null)) times.push(meta.timestamp);
    return timesHold(times, made, wanted);
  }

  /**
   * Whether an assessment of truncated `region` for the exact range `made` also answers `wanted`.
   */
  private assessmentHolds(region: CoveredRegion, made: TimeRange, wanted: TimeRange): boolean {
    return timesHold(Array.from(region.itemIds, (id) => this.itemsById.get(id)?.meta.timestamp ?? null), made, wanted);
  }

  private markAssessed(region: CoveredRegion, rect: Rect, exact: TimeRange, retryAt?: number): void {
    const now = Date.now();
    const kept = (region.assessed ?? []).filter(
      (a) => (a.retryAt === undefined || a.retryAt > now) && !(rectsEqual(a.rect, rect)),
    );
    kept.push(retryAt === undefined ? { rect, exact } : { rect, exact, retryAt });
    region.assessed = kept.slice(-MAX_ASSESSED);
  }

  /**
   * Distinguish a failed request (cooldown) from a spent budget (resume at `pass` on revisit). A
   * last page for one side of the holes (see `gapRequest`) settles only that side, so all of them
   * are asked for next, as they are after a first page that `guessed` its time bound.
   */
  private async fillGaps(
    params: SearchParams, view: Rect, found: StacItem[], request: StacSearchRequest,
    reused: Map<string, number>, metas: Map<StacItem, ItemMeta>, signal: AbortSignal, generation: number,
    pass = 0, guessed = false,
  ): Promise<{ failed: boolean; remaining: boolean; pass: number }> {
    const seen = new Set(found.filter(Boolean).map(itemKey));
    for (let n = 0; n < params.maxGapRequests; n++) {
      let page: StacFeatureCollection;
      try {
        page = await this.request(request, signal);
      } catch {
        if (signal.aborted && !isTimeoutError(signal.reason)) throw signal.reason;
        return { failed: true, remaining: false, pass };
      }
      this.assertLive(generation, signal);
      const before = found.length;
      for (const item of page.features) {
        if (!item || seen.has(itemKey(item))) continue;
        seen.add(itemKey(item));
        found.push(item);
      }
      // Resume only if a truncated page made progress and left a different request.
      const spent = found.length === before || isComplete(page, request.limit);
      if (spent && !pass && !guessed) return { failed: false, remaining: false, pass };
      guessed = false;
      pass = spent ? 0 : pass + 1;
      const next = this.gapRequest(params, view, found, null, reused, metas, pass);
      if (!next) return { failed: next === null, remaining: false, pass };
      if (JSON.stringify(next) === JSON.stringify(request)) return { failed: false, remaining: false, pass };
      request = next;
    }
    return { failed: false, remaining: true, pass };
  }

  /** Gap-fill the holes of `view` beside the cached first page of `region`. */
  private async assessRegion(
    params: SearchParams,
    region: CoveredRegion,
    view: Rect,
    request: StacSearchRequest,
    reused: Map<string, number>,
    metas: Map<StacItem, ItemMeta>,
    signal: AbortSignal,
  ): Promise<SearchOutcome> {
    const generation = this.catalogGeneration;
    const page = [...metas.keys()];
    const initial = page.length;
    const { failed, remaining, pass } = await this.fillGaps(
      params, view, page, request, reused, metas, signal, generation, region.gapPass,
    );
    const found = page.slice(initial);
    this.assertLive(generation, signal);
    if (!this.fetchedRegions.includes(region)) {
      // The page this assessment extended is gone; discard stale results rather than resurrecting scenes.
      return { added: 0, complete: false, partial: failed };
    }
    if (this.reusedHolds(reused)) {
      if (remaining) {
        region.gapPass = pass;
        region.cursor = null;
      } else this.markAssessed(region, view, params.exact, failed ? Date.now() + GAP_RETRY_MS : undefined);
      this.linkReused(region, reused);
    }
    return { added: this.cacheItems(found, region, metas, true), complete: false, partial: failed || remaining };
  }

  /**
   * The follow-up search for the parts of `view` that no clear scene covers yet: a `MultiPoint`
   * sample of those holes. Undefined means covered, null means a capacity limit
   * prevents further discovery. Records in `reused` the cached
   * scenes it relied on (with their revisions), and in `metas` what it derived from `first`.
   * `cursor` is the oldest timestamp of the first page.
   */
  private gapRequest(
    params: SearchParams,
    view: Rect,
    first: readonly StacItem[],
    cursor: number | null,
    reused: Map<string, number>,
    metas: Map<StacItem, ItemMeta>,
    pass = 0,
  ): StacSearchRequest | null | undefined {
    for (const item of first) if (item && !metas.has(item)) metas.set(item, this.metaOf(item));
    const specs = normalizeAssetSpecs(params.gapAssets);
    // An area needing more scenes than one mosaic can hold is not worth filling in.
    const sizes = Array.from(metas.values()).flatMap((m) =>
      m.boundsParts3857.length ? [m.boundsParts3857.reduce((sum, b) => sum + groundAreaKm2(b), 0)] : [],
    );
    const typical = sizes.sort((a, b) => a - b)[sizes.length >> 1];
    if (params.gapCloudCover === undefined && typical !== undefined &&
        groundAreaKm2(view) > mosaicSceneBudget(specs.length) * typical) return null;
    const grid = sampleGrid(view, GAP_SAMPLES);
    const covered = new Uint8Array(grid.nx * grid.ny);
    // Collections without cloud cover (radar, elevation) are never filtered by it.
    const clouds = Array.from(metas.values())
      .flatMap((m) => (m.cloud === null ? [] : [m.cloud]))
      .sort((a, b) => a - b);
    const optical = clouds.length > 0 || params.gapCloudCover !== undefined;
    const target = Math.min(params.cloud, params.gapCloudCover ?? localClearCloud(clouds));
    const interval = params.request.datetime ? parseDatetimeInterval(params.request.datetime) : null;
    const pool = new Map<string, StacItem>();
    for (const item of metas.keys()) if (item) pool.set(itemKey(item), item);
    for (const [id, entry] of this.itemsById) {
      if (pool.has(id) || ![...entry.regions].some(r => r.params.familyKey === params.familyKey)) continue;
      const meta = entry.meta;
      if (interval && (meta.timeStart === null || meta.timeEnd! < interval[0] || meta.timeStart > interval[1])) continue;
      pool.set(id, entry.item);
    }
    // Count eligible scenes before the display cap, excluding padding from the
    // scaling vote. A cached or searched item need not be drawable.
    const metaOf = (item: StacItem) => metas.get(item) ?? this.metaOf(item);
    const eligible = [...pool.values()].filter(item => {
      const meta = metaOf(item);
      if (!inRange(params.exact, meta.timestamp)) return false;
      if (!meta.footprint || meta.vague || !meta.boundsParts3857.some(b => bboxesIntersect(b, view))) return false;
      if (optical && (meta.cloud === null || meta.cloud > target)) return false;
      return (params.gapCloudCover === undefined && !params.gapAssets) ||
        specs.every(s => isCogAsset(item.assets?.[s.asset]));
    }).sort((a, b) => comparePriority(a, b, "cloud", metaOf));
    const gaps = scanlineGaps(grid);
    for (const item of compatibleScaling(eligible, specs)) {
      const spans: number[] = [];
      const runs = rasterize(metaOf(item).footprint!, grid, false, spans);
      if (!gaps.subtract(spans)) continue;
      markCovered(runs, covered);
      if (!metas.has(item)) {
        const id = itemKey(item);
        reused.set(id, this.itemsById.get(id)!.revision);
      }
    }

    const holes: number[] = [];
    for (let c = 0; c < covered.length; c++) if (!covered[c]) holes.push(c);
    const dx = (view[2] - view[0]) / grid.nx;
    const dy = (view[3] - view[1]) / grid.ny;
    const seams: [number, number][] = [];
    // Match rasterize's half-open center test. Only sample intervals that
    // the cell mask misses, ignoring roundoff along shared polygon edges.
    for (const [row, intervals] of gaps.rows.entries()) {
      for (let i = 0; i < intervals.length; i += 2) {
        const a = intervals[i]!, b = intervals[i + 1]!;
        if (b - a <= dx * 1e-6) continue;
        if (Math.ceil((a - view[0]) / dx - 0.5) < Math.ceil((b - view[0]) / dx - 0.5)) continue;
        seams.push([(a + b) / 2, view[1] + (row + 0.5) * dy]);
      }
    }
    if (!holes.length && !seams.length) return undefined;
    const pageLimit = params.request.limit ?? this.limit;
    // In multi-pass mode, fragmented holes still intersect many distinct scenes. Shrink
    // more gradually to avoid serial round trips for small pages of overlapping imagery.
    // Each missed interval can require a different scene even with no empty centers.
    const fraction = Math.min(1, (holes.length + seams.length) / covered.length);
    const scaled = Math.ceil(pageLimit * (params.maxGapRequests > 1 ? Math.sqrt(fraction) : fraction ** GAP_LIMIT_EXPONENT));
    const limit = Math.min(
      pageLimit,
      Math.max(GAP_MIN_LIMIT, scaled),
      this.maxItems - first.length - reused.size,
    );
    if (limit <= 0) return null;
    // Query the whole distribution first. Later passes isolate alternating
    // sides so a backend returning western matches first cannot starve the east.
    let west = grid.nx, east = 0;
    for (const cell of holes) {
      west = Math.min(west, cell % grid.nx);
      east = Math.max(east, cell % grid.nx);
    }
    const mid = (west + east) / 2;
    const targets = pass && west < east
      ? holes.filter(cell => pass % 2 ? cell % grid.nx >= mid : cell % grid.nx <= mid)
      : holes;
    // Alternate seams independently so a large ocean hole cannot bias their split.
    const center = (view[0] + view[2]) / 2;
    const side = pass ? seams.filter(([x]) => pass % 2 ? x >= center : x < center) : seams;
    const seamBudget = targets.length ? Math.floor(GAP_MAX_POINTS / 2) : GAP_MAX_POINTS;
    const seamPoints = spreadGapPoints(side.length ? side : seams, seamBudget);
    const cells = spreadGapPoints(
      targets.map(cell => [cell % grid.nx, Math.floor(cell / grid.nx)]),
      GAP_MAX_POINTS - seamPoints.length,
    );
    const coordinates = cells.map(([column, row]) =>
      epsg3857ToLonLat(view[0] + (column + 0.5) * dx, view[1] + (row + 0.5) * dy));
    for (const [x, y] of seamPoints) coordinates.push(epsg3857ToLonLat(x, y));
    const query =
      optical && Number.isFinite(target)
        ? { ...(params.request.query ?? {}), "eo:cloud_cover": { lte: target } }
        : params.request.query;
    const exact = exactDatetime(params, Array.from(metas.values(), (m) => m.timestamp));
    if (exact === null) return undefined;
    const datetime = olderThan(exact, cursor);
    return {
      ...params.request,
      limit,
      ...(query ? { query } : {}),
      ...(datetime ? { datetime } : {}),
      intersects: { type: "MultiPoint", coordinates },
    };
  }

  private wait(
    search: InFlightSearch,
    signal: AbortSignal | undefined,
    onPage?: (features: readonly StacItem[]) => void,
  ): Promise<number> {
    search.waiters++;
    if (onPage) {
      if (search.stagedPage) onPage(search.stagedPage);
      else if (!search.settled) search.onPageListeners.add(onPage);
    }
    const unregister = () => {
      if (onPage) search.onPageListeners.delete(onPage);
    };
    if (!signal) return search.promise.finally(unregister);
    return new Promise<number>((resolve, reject) => {
      let done = false;
      const onAbort = () => {
        if (done) return;
        done = true;
        unregister();
        reject(abortReason(signal));
        this.release(search);
      };
      signal.addEventListener("abort", onAbort, { once: true });
      search.promise.then(
        (r) => {
          if (done) return;
          done = true;
          unregister();
          signal.removeEventListener("abort", onAbort);
          resolve(r);
        },
        (err: unknown) => {
          if (done) return;
          done = true;
          unregister();
          signal.removeEventListener("abort", onAbort);
          reject(err);
        },
      );
    });
  }

  /** One waiter abandoned `search`; abort the request once nobody is waiting for it. */
  private release(search: InFlightSearch): void {
    search.waiters--;
    if (search.waiters > 0 || search.settled) return;
    this.inFlight.delete(search);
    search.controller.abort(namedError("AbortError", "STAC search abandoned by every caller"));
  }

  private addRegion(region: CoveredRegion, force = false): void {
    const kept: CoveredRegion[] = [];
    const retiredCandidates = new Set<string>();
    const retireAbsent = force && region.complete && region.retryAt === undefined;
    for (const r of this.fetchedRegions) {
      if (!replacesRegion(region, r)) {
        kept.push(r);
        continue;
      }
      // Subsumed: its claims move to the containing region, so evictions still invalidate it.
      // For a forced complete refresh, items absent from the fresh complete response have
      // disappeared from this scope: detach them and retire if no other region backs them.
      for (const id of r.itemIds) {
        const entry = this.itemsById.get(id);
        if (retireAbsent && !region.itemIds.has(id)) {
          if (entry) {
            entry.regions.delete(r);
            if (entry.regions.size === 0) retiredCandidates.add(id);
          }
          continue;
        }
        region.itemIds.add(id);
        if (entry) {
          entry.regions.delete(r);
          entry.regions.add(region);
        }
      }
    }
    for (const id of retiredCandidates) {
      const entry = this.itemsById.get(id);
      if (entry && entry.regions.size === 0) this.itemsById.delete(id);
    }
    kept.push(region);
    while (kept.length > this.maxRegions) this.detachRegion(kept.shift()!);
    this.fetchedRegions = kept;
  }

  private detachRegion(region: CoveredRegion): void {
    for (const id of region.itemIds) this.itemsById.get(id)?.regions.delete(region);
  }

  private invalidateItem(entry: CachedItem): void {
    const invalid = new Set<CoveredRegion>();
    const parts = entry.meta.boundsParts3857;
    for (const region of entry.regions) {
      region.itemIds.delete(itemKey(entry.item));
      if (region.complete && region.cells && region.level !== undefined && parts.length) {
        // Invalidate the original cell(s), including a shared boundary if the
        // item ends exactly on a grid line. Other cells in the POST remain valid.
        for (const bounds of parts) {
          const contained = cellRect(bounds, region.level, true);
          const touched: Rect = [contained[0] - 1, contained[1] - 1, contained[2] + 1, contained[3] + 1];
          region.cells = subtractCells(region.cells, touched);
        }
        if (region.cells.length) continue;
      }
      invalid.add(region);
    }
    entry.regions.clear();
    if (!invalid.size) return;
    this.fetchedRegions = this.fetchedRegions.filter((region) => !invalid.has(region));
    for (const region of invalid) this.detachRegion(region);
  }

  private evictItems(): void {
    for (const [id, entry] of this.itemsById) {
      if (this.itemsById.size <= this.maxItems) break;
      this.invalidateItem(entry);
      this.itemsById.delete(id);
      this.evictionCount++;
    }
  }
}

/**
 * True when a complete `region`'s search answers a search with `params`: identical parameters, or a
 * complete (untruncated) search of the same scope whose cloud cap and datetime are at least as loose.
 */
function regionCovers(region: CoveredRegion, params: SearchParams): boolean {
  if (!region.complete) return false;
  if (region.params.key === params.key) return true;
  return region.params.scopeKey === params.scopeKey && region.params.cloud >= params.cloud &&
    datetimeContains(region.params.request.datetime, params.request.datetime);
}

/** Whether a search over the `outer` datetime (absent: all times) finds everything one over `inner` does. */
function datetimeContains(outer: string | undefined, inner: string | undefined): boolean {
  if (!outer || outer === inner) return true;
  const a = parseDatetimeInterval(outer);
  const b = inner ? parseDatetimeInterval(inner) : null;
  if (!a || !b) return false;
  // Bounds are whole microseconds. Ends within the same one must not differ below it.
  const [start, end] = datetimeEnds(outer), [innerStart, innerEnd] = datetimeEnds(inner);
  return (a[0] < b[0] || (a[0] === b[0] && (start === innerStart || !SUB_MS.test(start)))) &&
    (a[1] > b[1] || (a[1] === b[1] && (end === innerEnd || !SUB_MS.test(innerEnd))));
}

function replacesRegion(region: CoveredRegion, r: CoveredRegion): boolean {
  // A complete region subsumes what it contains. A truncated one answers only its exact
  // search, so it replaces just an earlier run of that search, unless it is partial (it
  // expires) and the earlier run is not.
  const rerun =
    region.params.key === r.params.key &&
    region.level === r.level &&
    rectsEqual(region.bounds, r.bounds) &&
    (region.retryAt === undefined || r.retryAt !== undefined);
  const subsumes =
    region.complete &&
    region.retryAt === undefined &&
    bboxContains(region.bounds, r.bounds) &&
    regionCovers(region, r.params);
  return rerun || subsumes;
}

/**
 * True when a search returned every match rather than a page cut off by its `limit`. A `next`
 * link means more pages exist, whatever the counts say.
 */
function isComplete(page: StacFeatureCollection, limit: number | undefined): boolean {
  if (typeof page.complete === "boolean") return page.complete;
  if (Array.isArray(page.links) && page.links.some((link) => link && link.rel === "next")) return false;
  const returned = page.features.length;
  const matched = page.numberMatched ?? page.context?.matched;
  return typeof matched === "number" && Number.isFinite(matched)
    ? matched <= returned
    : returned < Math.min(limit ?? Infinity, page.context?.limit ?? Infinity);
}

/** The cloud cover that counts as clear around here, from a page's ascending `clouds`. */
function localClearCloud(clouds: readonly number[]): number {
  const quantile = clouds[Math.floor((clouds.length - 1) * GAP_CLOUD_QUANTILE)];
  if (quantile === undefined) return GAP_CLOUD_UNKNOWN;
  return Math.min(GAP_CLOUD_MAX, Math.max(GAP_CLOUD_MIN, quantile));
}

/**
 * The oldest timestamp of a newest-first page, or null if the page is not ordered that way. One
 * below the millisecond is rounded up to the next: other scenes may share that millisecond.
 */
function oldestIfDescending(items: readonly StacItem[]): number | null {
  let previous = Number.POSITIVE_INFINITY;
  for (const item of items) {
    const ts = item ? getItemTimestamp(item) : null;
    if (ts === null || ts > previous) return null;
    previous = ts;
  }
  // Several scenes of one time show no order.
  if (!Number.isFinite(previous) || (items.length > 1 && previous === getItemTimestamp(items[0]!))) return null;
  return SUB_MS.test(itemDatetime(items[items.length - 1]!)!) ? Math.floor(previous) + 1 : previous;
}

/** `datetime` narrowed to end at `before`; unchanged when that cannot be expressed. */
function olderThan(datetime: string | undefined, before: number | null): string | undefined {
  if (before === null) return datetime;
  const [start, end] = (datetime ? parseDatetimeInterval(datetime) : null) ?? [
    Number.NEGATIVE_INFINITY,
    Number.POSITIVE_INFINITY,
  ];
  if (before < start || before >= end) return datetime;
  return `${endText(start, datetimeEnds(datetime)[0])}/${new Date(before).toISOString()}`;
}

function groundAreaKm2(b: readonly [number, number, number, number]): number {
  const lat = epsg3857ToLonLat(0, (b[1] + b[3]) / 2)[1];
  const km = (EARTH_RADIUS_KM / ORIGIN_SHIFT) * Math.PI * Math.cos((lat * Math.PI) / 180);
  return (b[2] - b[0]) * km * (b[3] - b[1]) * km;
}

function positiveInteger(value: number | undefined, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value >= 1 ? Math.floor(value) : fallback;
}
