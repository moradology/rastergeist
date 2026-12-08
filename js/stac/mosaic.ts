/**
 * Zero-dependency TypeScript STAC API client, deterministic item filter/deduplicator,
 * and builder for the `mosaic` option of `RastergeistClient.render()` (`js/rastergeist.js`).
 */

export const EARTH_SEARCH_V1_ENDPOINT =
  "https://earth-search.aws.element84.com/v1/search";

const ORIGIN_SHIFT = 20037508.342789244;
const MAX_MERCATOR_LAT = 85.0511287798066;

/** Max painter scenes per mosaic; mirrors `MAX_MOSAIC_SCENES` in `js/rastergeist.js`. */
export const MAX_MOSAIC_SCENES = 256;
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
  type: "FeatureCollection";
  features: StacItem[];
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
  /** Inclusive datetime window for `properties.datetime`. */
  dateRange?: StacDateRange;
  /** Priority criterion: `"cloud"` (lowest cloud cover on top) or `"newest"` (most recent on top). */
  sortBy?: "cloud" | "newest";
  /** Keep only the highest-priority item per `properties["grid:code"]` (default: true). */
  dedupeByGridCode?: boolean;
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
  /** STAC item identifier. */
  id: string;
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
  reason: "missing-asset" | "band-scaling" | "scene-cap";
}

export interface FormulaBandBinding {
  idx: number;
  scale: number;
  addOffset: number;
}

export type FormulaBandEnv = Record<string, FormulaBandBinding>;

export interface BuildMosaicOptions {
  /** Ordered STAC asset keys to bind as formula inputs `0..N-1` (default: `["red", "nir"]`). */
  assets?: readonly string[];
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
   * Scene metadata for UIs (STAC id, EPSG, cloud cover, date, grid code, painter index,
   * `raster:bands`), painter order bottom first. `normalizeMosaic` also accepts these
   * objects and ignores every field other than `inputs` and `bounds3857`.
   */
  scenes: MosaicSceneSpec[];
  /**
   * Items left out: a required asset is missing, `raster:bands` scale/offset differ from the
   * top scene (a mosaic shares one formula env, so mixed scaling would mis-scale pixels), or
   * more than `MAX_MOSAIC_SCENES` scenes (the bottom-most are dropped).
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

export function lonLatTo3857(lon: number, lat: number): [number, number] {
  const clampedLat = Math.max(-MAX_MERCATOR_LAT, Math.min(MAX_MERCATOR_LAT, lat));
  const x = (lon * ORIGIN_SHIFT) / 180.0;
  const y =
    (Math.log(Math.tan(((90.0 + clampedLat) * Math.PI) / 360.0)) /
      (Math.PI / 180.0)) *
    (ORIGIN_SHIFT / 180.0);
  return [x, y];
}

export function epsg3857ToLonLat(x: number, y: number): [number, number] {
  const lon = (x / ORIGIN_SHIFT) * 180.0;
  const latRad =
    2.0 * Math.atan(Math.exp((y / ORIGIN_SHIFT) * Math.PI)) - Math.PI / 2.0;
  const lat = (latRad * 180.0) / Math.PI;
  return [
    Math.max(-180, Math.min(180, lon)),
    Math.max(-MAX_MERCATOR_LAT, Math.min(MAX_MERCATOR_LAT, lat)),
  ];
}

export function bounds3857ToBbox4326(
  bounds3857: readonly [number, number, number, number],
): [number, number, number, number] {
  const [west, south] = epsg3857ToLonLat(bounds3857[0], bounds3857[1]);
  const [east, north] = epsg3857ToLonLat(bounds3857[2], bounds3857[3]);
  return [west, south, east, north];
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
  return items.filter((item) => {
    const b = bboxTo3857(item.bbox);
    return b !== undefined && bboxesIntersect(b, viewportBounds3857);
  });
}

export function bboxTo3857(
  bbox: readonly number[] | undefined,
): [number, number, number, number] | undefined {
  if (!bbox || (bbox.length !== 4 && bbox.length !== 6)) return undefined;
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
    !Number.isFinite(north)
  ) {
    return undefined;
  }
  const [minX, minY] = lonLatTo3857(west, south);
  const [maxX, maxY] = lonLatTo3857(east, north);
  if (minX >= maxX || minY >= maxY) return undefined;
  return [minX, minY, maxX, maxY];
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

function parseTimestamp(value: string | Date | null | undefined): number | null {
  if (value === null || value === undefined) return null;
  const ms = value instanceof Date ? value.getTime() : Date.parse(value);
  return Number.isFinite(ms) ? ms : null;
}

function getItemTimestamp(item: StacItem): number | null {
  return parseTimestamp(
    item.properties?.datetime ??
      item.properties?.start_datetime ??
      item.properties?.end_datetime,
  );
}

function getCloudCover(item: StacItem): number | null {
  const value = item.properties?.["eo:cloud_cover"];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * Query any STAC API `/search` endpoint via HTTP POST.
 */
export async function searchStac(
  endpoint: string,
  req: StacSearchRequest,
  fetchImpl: typeof fetch = fetch,
): Promise<StacFeatureCollection> {
  const resp = await fetchImpl(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/geo+json, application/json",
    },
    body: JSON.stringify(req),
  });
  if (!resp.ok) {
    let detail = "";
    try {
      detail = (await resp.text()).slice(0, 200);
    } catch {
      detail = "";
    }
    throw new Error(
      `STAC search failed (${resp.status} ${resp.statusText})${detail ? `: ${detail}` : ""}`,
    );
  }
  const payload = (await resp.json()) as Partial<StacFeatureCollection>;
  if (!payload || !Array.isArray(payload.features)) {
    throw new Error("Invalid STAC search response: missing features array");
  }
  return {
    type: "FeatureCollection",
    features: payload.features,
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
  const {
    maxCloudCover,
    dateRange,
    sortBy = "cloud",
    dedupeByGridCode = true,
    maxScenes,
    requiredAssets = [],
    requireCogHttps = true,
  } = filter;

  const startMs = parseTimestamp(dateRange?.start);
  const endMs = parseTimestamp(dateRange?.end);

  const filtered = items.filter((item) => {
    if (!item || !item.assets || !item.properties) return false;

    if (typeof maxCloudCover === "number" && Number.isFinite(maxCloudCover)) {
      const cloud = getCloudCover(item);
      if (cloud === null || cloud > maxCloudCover) return false;
    }

    if (startMs !== null || endMs !== null) {
      const ts = getItemTimestamp(item);
      if (ts === null) return false;
      if (startMs !== null && ts < startMs) return false;
      if (endMs !== null && ts > endMs) return false;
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
    const cloudA = getCloudCover(a) ?? Number.POSITIVE_INFINITY;
    const cloudB = getCloudCover(b) ?? Number.POSITIVE_INFINITY;
    const tsA = getItemTimestamp(a) ?? Number.NEGATIVE_INFINITY;
    const tsB = getItemTimestamp(b) ?? Number.NEGATIVE_INFINITY;

    if (sortBy === "newest") {
      if (tsA !== tsB) return tsB - tsA;
      if (cloudA !== cloudB) return cloudA - cloudB;
    } else {
      if (cloudA !== cloudB) return cloudA - cloudB;
      if (tsA !== tsB) return tsB - tsA;
    }
    return a.id.localeCompare(b.id);
  });

  let selected: StacItem[];
  if (dedupeByGridCode) {
    const seenGridCodes = new Set<string>();
    selected = [];
    for (const item of bestFirst) {
      const code = item.properties?.["grid:code"];
      if (typeof code === "string" && code.trim()) {
        if (seenGridCodes.has(code)) continue;
        seenGridCodes.add(code);
      }
      selected.push(item);
    }
  } else {
    selected = bestFirst;
  }

  if (typeof maxScenes === "number" && Number.isFinite(maxScenes)) {
    selected = selected.slice(0, Math.max(0, Math.floor(maxScenes)));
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

/**
 * Convert painter-ordered STAC items (bottom first, as `filterAndOrderStacItems` returns
 * them) into the `mosaic` option of `RastergeistClient.render()`, plus scene metadata, union
 * EPSG:3857 bounds, unique EPSG codes, and `compileFormula`-ready band bindings.
 *
 * The client applies one formula env to every scene, so scenes whose `raster:bands`
 * scale/offset differ from the top scene's are excluded rather than mis-scaled. At most
 * `MAX_MOSAIC_SCENES` scenes are kept (the top-most).
 */
export function buildRastergeistMosaic(
  items: readonly StacItem[],
  opts: BuildMosaicOptions = {},
): BuiltMosaic {
  const assetKeys = opts.assets && opts.assets.length > 0 ? [...opts.assets] : ["red", "nir"];
  if (assetKeys.length > MAX_SCENE_INPUTS) {
    throw new RangeError(`At most ${MAX_SCENE_INPUTS} assets per mosaic scene (got ${assetKeys.length})`);
  }
  const bandNames = opts.bandNames ?? {};

  const ordered = opts.filter
    ? filterAndOrderStacItems(items, {
        ...opts.filter,
        requiredAssets: opts.filter.requiredAssets
          ? Array.from(new Set([...opts.filter.requiredAssets, ...assetKeys]))
          : assetKeys,
      })
    : [...items];

  const excluded: ExcludedScene[] = [];
  type Candidate = Omit<MosaicSceneSpec, "painterOrder">;
  const candidates: Candidate[] = [];
  for (const item of ordered) {
    const inputs: MosaicInputSpec[] = [];
    const rasterBands: Record<string, RasterBandInfo | null> = {};
    let validItem = true;

    for (const key of assetKeys) {
      const asset = item.assets?.[key];
      if (!asset || typeof asset.href !== "string" || !asset.href.trim()) {
        validItem = false;
        break;
      }
      const rb = asset["raster:bands"]?.[0] ?? null;
      rasterBands[key] = rb;
      const scale = typeof rb?.scale === "number" && Number.isFinite(rb.scale) ? rb.scale : 1.0;
      const offset = typeof rb?.offset === "number" && Number.isFinite(rb.offset) ? rb.offset : 0.0;
      inputs.push({
        url: asset.href.trim(),
        band: 0,
        assetKey: key,
        scale,
        offset,
        addOffset: computeAddOffset(scale, offset),
        nodata: rb?.nodata ?? null,
      });
    }

    if (!validItem) {
      excluded.push({ id: item.id, reason: "missing-asset" });
      continue;
    }
    const bounds3857 = bboxTo3857(item.bbox);
    candidates.push({
      inputs,
      ...(bounds3857 ? { bounds3857 } : {}),
      id: item.id,
      epsg: extractEpsg(item),
      cloudCover: getCloudCover(item),
      datetime: item.properties?.datetime ?? null,
      gridCode: item.properties?.["grid:code"] ?? null,
      rasterBands,
    });
  }

  // The top scene is the highest priority: it defines the shared band scaling.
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
  if (kept.length > MAX_MOSAIC_SCENES) {
    for (const c of kept.slice(0, kept.length - MAX_MOSAIC_SCENES)) {
      excluded.push({ id: c.id, reason: "scene-cap" });
    }
    kept = kept.slice(kept.length - MAX_MOSAIC_SCENES);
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
  assetKeys.forEach((key, idx) => {
    const input = topScene?.inputs[idx];
    const binding: FormulaBandBinding = {
      idx,
      scale: input?.scale ?? 1.0,
      addOffset: input?.addOffset ?? 0.0,
    };
    const varName = bandNames[key] ?? key;
    formulaEnv[varName] = binding;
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

export interface LazyStacCatalogOptions {
  endpoint?: string;
  collections?: string[];
  limit?: number;
  query?: Record<string, Record<string, unknown>>;
  datetime?: string;
  /** Fractional padding added to each queried EPSG:3857 viewport (default: 0.25). */
  padFraction?: number;
  fetchImpl?: typeof fetch;
}

export interface EnsureCoverageOptions {
  /** Force a fresh STAC API request even if the viewport is already covered. */
  force?: boolean;
  /** Optional cloud cover upper bound pushed down to the STAC API query. */
  maxCloudCover?: number;
  /** Optional STAC datetime filter string. */
  datetime?: string;
  /** Override per-request feature limit. */
  limit?: number;
}

export interface EnsureCoverageResult {
  fetched: boolean;
  added: number;
  totalCached: number;
  stacQueries: number;
  cacheHits: number;
}

/**
 * In-memory spatial cache of discovered `StacItem`s keyed by `id` for lazy global
 * pan/zoom coverage. Tracks queried EPSG:3857 regions so panning within already-covered
 * bounds makes 0 STAC API calls, and strictly pre-filters items by bbox intersection
 * before building `render({ mosaic })` payloads so the engine never probes off-screen COGs.
 */
export class LazyStacCatalog {
  private readonly endpoint: string;
  private readonly collections: string[];
  private readonly limit: number;
  private readonly baseQuery?: Record<string, Record<string, unknown>>;
  private readonly baseDatetime?: string;
  private readonly padFraction: number;
  private readonly fetchImpl: typeof fetch;

  private readonly itemsById = new Map<string, StacItem>();
  private readonly fetchedRegions: Array<[number, number, number, number]> = [];
  public stacQueries = 0;
  public cacheHits = 0;

  constructor(opts: LazyStacCatalogOptions = {}) {
    this.endpoint = opts.endpoint ?? EARTH_SEARCH_V1_ENDPOINT;
    this.collections = opts.collections ?? ["sentinel-2-l2a"];
    this.limit = opts.limit ?? 40;
    this.baseQuery = opts.query;
    this.baseDatetime = opts.datetime;
    this.padFraction =
      typeof opts.padFraction === "number" && Number.isFinite(opts.padFraction) && opts.padFraction >= 0
        ? opts.padFraction
        : 0.25;
    this.fetchImpl = opts.fetchImpl ?? fetch;
  }

  get size(): number {
    return this.itemsById.size;
  }

  allItems(): StacItem[] {
    return Array.from(this.itemsById.values());
  }

  clear(): void {
    this.itemsById.clear();
    this.fetchedRegions.length = 0;
    this.stacQueries = 0;
    this.cacheHits = 0;
  }

  isCovered(viewportBounds3857: readonly [number, number, number, number]): boolean {
    return this.fetchedRegions.some((region) => bboxContains(region, viewportBounds3857));
  }

  addItems(
    items: readonly StacItem[],
    coveredBounds3857?: readonly [number, number, number, number],
  ): number {
    let added = 0;
    for (const item of items) {
      if (!item || typeof item.id !== "string" || !item.id) continue;
      if (!this.itemsById.has(item.id)) added++;
      this.itemsById.set(item.id, item);
    }
    if (coveredBounds3857) {
      this.fetchedRegions.push([
        coveredBounds3857[0],
        coveredBounds3857[1],
        coveredBounds3857[2],
        coveredBounds3857[3],
      ]);
    }
    return added;
  }

  async ensureCoverage(
    viewportBounds3857: readonly [number, number, number, number],
    opts: EnsureCoverageOptions = {},
  ): Promise<EnsureCoverageResult> {
    if (!opts.force && this.isCovered(viewportBounds3857)) {
      this.cacheHits++;
      return {
        fetched: false,
        added: 0,
        totalCached: this.itemsById.size,
        stacQueries: this.stacQueries,
        cacheHits: this.cacheHits,
      };
    }

    const spanX = viewportBounds3857[2] - viewportBounds3857[0];
    const spanY = viewportBounds3857[3] - viewportBounds3857[1];
    const padX = spanX * this.padFraction;
    const padY = spanY * this.padFraction;
    const paddedBounds: [number, number, number, number] = [
      Math.max(-ORIGIN_SHIFT, viewportBounds3857[0] - padX),
      Math.max(-ORIGIN_SHIFT, viewportBounds3857[1] - padY),
      Math.min(ORIGIN_SHIFT, viewportBounds3857[2] + padX),
      Math.min(ORIGIN_SHIFT, viewportBounds3857[3] + padY),
    ];

    const query: Record<string, Record<string, unknown>> | undefined =
      this.baseQuery || typeof opts.maxCloudCover === "number"
        ? {
            ...(this.baseQuery ?? {}),
            ...(typeof opts.maxCloudCover === "number" && Number.isFinite(opts.maxCloudCover)
              ? { "eo:cloud_cover": { lte: opts.maxCloudCover } }
              : {}),
          }
        : undefined;

    const req: StacSearchRequest = {
      collections: this.collections,
      bbox: bounds3857ToBbox4326(paddedBounds),
      limit: opts.limit ?? this.limit,
      ...(opts.datetime ?? this.baseDatetime ? { datetime: opts.datetime ?? this.baseDatetime } : {}),
      ...(query ? { query } : {}),
    };

    const collection = await searchStac(this.endpoint, req, this.fetchImpl);
    this.stacQueries++;
    const added = this.addItems(collection.features, paddedBounds);

    return {
      fetched: true,
      added,
      totalCached: this.itemsById.size,
      stacQueries: this.stacQueries,
      cacheHits: this.cacheHits,
    };
  }

  visibleItems(viewportBounds3857: readonly [number, number, number, number]): StacItem[] {
    return selectVisibleItems(this.allItems(), viewportBounds3857);
  }

  buildVisibleMosaic(
    viewportBounds3857: readonly [number, number, number, number],
    opts: BuildMosaicOptions = {},
  ): BuiltMosaic {
    const visible = this.visibleItems(viewportBounds3857);
    return buildRastergeistMosaic(visible, opts);
  }
}
