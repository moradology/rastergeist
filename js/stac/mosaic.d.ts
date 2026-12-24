import { type HeaderPackOption, type PackCollection, type PackInstaller, type PackTrust, type RequestScope } from "./header-pack.js";
/**
 * Zero-dependency TypeScript STAC API client, deterministic item filter/deduplicator,
 * and builder for the `mosaic` option of `RastergeistClient.render()` (`js/rastergeist.js`).
 */
import { bounds3857ToBbox4326, epsg3857ToLonLat, lonLatTo3857Clamped as lonLatTo3857 } from "../geo/mercator.js";
export { bounds3857ToBbox4326, epsg3857ToLonLat, lonLatTo3857 };
export declare const EARTH_SEARCH_V1_ENDPOINT = "https://earth-search.aws.element84.com/v1/search";
/** Max painter scenes per mosaic; mirrors `MAX_MOSAIC_SCENES` in `js/rastergeist.js`. */
export declare const MAX_MOSAIC_SCENES = 1024;
/** Max band inputs per mosaic scene; mirrors `MAX_SOURCES` in `js/rastergeist.js`. */
export declare const MAX_SCENE_INPUTS = 16;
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
    links?: Array<{
        rel?: string;
        href?: string;
        [key: string]: unknown;
    }>;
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
    intersects?: {
        type: string;
        coordinates: unknown;
    };
    datetime?: string;
    limit?: number;
    ids?: string[];
    query?: Record<string, Record<string, unknown>>;
    sortby?: Array<{
        field: string;
        direction: "asc" | "desc";
    }>;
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
export declare function bboxesIntersect(a: readonly [number, number, number, number], b: readonly [number, number, number, number]): boolean;
export declare function bboxContains(outer: readonly [number, number, number, number], inner: readonly [number, number, number, number]): boolean;
/**
 * Strictly pre-filter STAC items to those whose projected EPSG:3857 bbox
 * intersects `viewportBounds3857`. Items without a valid bbox are excluded
 * so off-screen scenes never trigger TIFF header probes in WASM.
 */
export declare function selectVisibleItems(items: readonly StacItem[], viewportBounds3857: readonly [number, number, number, number]): StacItem[];
export declare function bboxTo3857(bbox: readonly number[] | undefined): [number, number, number, number] | undefined;
export declare function extractEpsg(item: StacItem): number | null;
export declare function isCogAsset(asset: StacAsset | undefined, requireHttps?: boolean): boolean;
/**
 * A STAC API `datetime` parameter (an instant, `start/end`, or an open `../end` / `start/..`
 * interval) as inclusive epoch-ms bounds, or null when it cannot be parsed. Microseconds are
 * kept as a fraction.
 */
export declare function parseDatetimeInterval(value: string): [number, number] | null;
/**
 * The STAC API `datetime` interval to search for `dateRange`, narrowed to the interval `within`
 * (a catalog's own `datetime`). Undefined when `dateRange` does not narrow `within`, or leaves
 * nothing of it. The interval is widened to whole hours (minutes for ranges under a day): a range
 * that follows the clock then keeps its coverage key between searches, and the filter still
 * applies the exact bounds.
 */
export declare function dateRangeDatetime(dateRange: StacDateRange | undefined, within?: string): string | undefined;
export declare function stacRowMatcher(bbox?: readonly number[], datetime?: string, cloudCap?: number): (item: StacItem) => boolean;
/** True for rejections caused by an abort signal (`AbortError`), not a timeout or HTTP error. */
export declare function isAbortError(err: unknown): boolean;
/** True for rejections caused by `timeoutMs` elapsing (`TimeoutError`). */
export declare function isTimeoutError(err: unknown): boolean;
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
export declare function searchStac(endpoint: string, req: StacSearchRequest, fetchImpl?: typeof fetch, opts?: SearchStacOptions): Promise<StacFeatureCollection>;
/**
 * Filter, deduplicate, cap, and order STAC items into painter's order
 * (`result[0]` = lowest priority / bottom, `result[n - 1]` = highest priority / top).
 */
export declare function filterAndOrderStacItems(items: readonly StacItem[], filter?: StacMosaicFilter): StacItem[];
/** Select a dated stack of observations. Revisits of a grid cell carry distinct acquisitions. */
export declare function buildStack(items: readonly StacItem[], { order, ...opts }?: BuildMosaicOptions & {
    order?: "datetime" | "painter";
}): MosaicSceneSpec[];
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
export declare function buildRastergeistMosaic(items: readonly StacItem[], opts?: BuildMosaicOptions): BuiltMosaic;
export interface StacSearchBackend {
    search(req: StacSearchRequest, opts: SearchStacOptions): Promise<StacFeatureCollection>;
}
export declare class StacApiBackend implements StacSearchBackend {
    private readonly endpoint;
    private readonly fetchImpl;
    private readonly requests;
    constructor(endpoint?: string, fetchImpl?: typeof fetch, requests?: RequestScope);
    search(req: StacSearchRequest, opts: SearchStacOptions): Promise<StacFeatureCollection>;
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
/** Finest discovery grid: 2^14 cells per side, each approximately 2.45 km wide. */
export declare const MAX_STAC_GRID_LEVEL = 14;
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
export declare class LazyStacCatalog {
    private readonly requests;
    private readonly backend;
    private readonly pack?;
    private readonly embeddedHeaders;
    private collections;
    private readonly limit;
    private readonly baseQuery?;
    /** The constructor's `datetime`, which applies to every query that sets none. */
    readonly baseDatetime?: string;
    private readonly padFraction;
    private readonly maxItems;
    private readonly maxRegions;
    private readonly timeoutMs;
    private readonly maxGapRequests;
    private readonly gapCloudCover;
    /** Insertion order is recency order: the first entry is the least recently used. */
    private readonly itemsById;
    /** Least recently hit first. */
    private fetchedRegions;
    private readonly inFlight;
    private readonly metaOf;
    private painterStack;
    private histories;
    /** Bumped by `clear()`: a discovery started under an older generation must not commit. */
    private catalogGeneration;
    private revisionSeq;
    /** `rerank()` was called and the catalog-wide stack has not been rebuilt since. Never read or written by builds with their own `painterStack`. */
    private rerankRequested;
    private recentDelta;
    private totalDelta;
    /** Cell counts for the most recently started ensureCoverage call. */
    get lastDelta(): Readonly<StacCellDelta>;
    /** Cumulative cell counts since the last clear(). */
    get deltaStats(): Readonly<StacCellDelta>;
    private requestsMade;
    private cacheOnlyCalls;
    private sharedCalls;
    private evictionCount;
    get stacQueries(): number;
    get cacheHits(): number;
    /** `ensureCoverage` calls that joined an in-flight search instead of issuing a POST. */
    get sharedRequests(): number;
    /** Items evicted by the `maxItems` bound. */
    get evictedItems(): number;
    constructor(opts?: LazyStacCatalogOptions);
    get size(): number;
    /** Number of remembered covered regions. */
    get regionCount(): number;
    /** Number of STAC searches currently in flight. */
    get pendingRequests(): number;
    allItems(): StacItem[];
    /** Switch the discovery collections, dropping old coverage, cached scenes and sticky priority. */
    setCollections(collections: readonly string[]): void;
    /** Aborts every in-flight search (waiters reject with an `AbortError`) and empties the cache. */
    clear(): void;
    /** Aborts every in-flight search; all of their waiters reject with an `AbortError`. */
    abort(): void;
    /**
     * True when every viewport cell has cached coverage for these search parameters, or the
     * caller explicitly seeded coverage of the viewport using `addItems`.
     */
    isCovered(viewportBounds3857: readonly [number, number, number, number], query?: CoverageQuery): boolean;
    readHeaderPacks(bounds: readonly [number, number, number, number], opts: CoverageQuery, signal: AbortSignal): Promise<void>;
    /** The view grown by `padFraction` on every side, clamped to the Web Mercator square. */
    private padded;
    /** Forget regions whose failed gap-fill follow-up has waited long enough to be retried. */
    private expireRetries;
    /**
     * The view's cells at the finest level any claim needs, and which of them are still missing.
     * Complete regions are subtracted first; what remains is the residual, and each residual
     * rectangle (or the whole view) may be answered by a truncated search of exactly that
     * rectangle. `partial` is set when only a region whose gap-fill follow-up failed answers.
     * `assess` lists truncated first pages that answer for the cells but whose gap-fill never
     * looked at `assessView` (the viewport itself, without padding).
     */
    private coverage;
    /**
     * Insert `items` into the cache. With `coveredBounds3857`, the caller asserts they are every
     * item matching `query` (default: the catalog's base search) inside those bounds, so the
     * region then counts as covered for `query` and any stricter cloud cap or narrower datetime.
     */
    addItems(items: readonly StacItem[], coveredBounds3857?: readonly [number, number, number, number], query?: CoverageQuery): number;
    private newRegion;
    /** `existing`: `region` is already registered, so only link its items. */
    private cacheItems;
    ensureCoverage(viewportBounds3857: readonly [number, number, number, number], opts?: EnsureCoverageOptions): Promise<EnsureCoverageResult>;
    /**
     * Cached items whose bbox intersects the viewport and that match `query` as the STAC API would
     * filter them: `maxCloudCover` drops items above the cap or without `eo:cloud_cover`, and
     * `datetime` (an instant or `start/end` interval, open ends `..`) drops items whose acquisition
     * time lies outside it, as does `dateRange`. Absent fields do not filter. Returned items are LRU-touched.
     */
    visibleItems(viewportBounds3857: readonly [number, number, number, number], query?: CoverageQuery): StacItem[];
    buildVisibleMosaic(viewportBounds3857: readonly [number, number, number, number], opts?: BuildVisibleMosaicOptions): BuiltVisibleMosaic;
    /**
     * Discard the catalog-wide stack. The next build on it uses the current ranking from scratch.
     * Builds with their own `painterStack` are unaffected: their owner passes `rerank: true`.
     */
    rerank(): void;
    /** Resolve `query` against the catalog's collections, limit, datetime and base query. */
    private searchParams;
    private result;
    private startSearch;
    /**
     * A truncated first page already cached for exactly these cells answers for `task.view` once
     * its holes were assessed. Starts that assessment (a gap-fill follow-up) when it needs a
     * request. Returns undefined for a covered view and null when capacity blocks assessment.
     */
    private startAssess;
    private launch;
    /** One counted POST that rejects as soon as `signal` aborts, even if `fetchImpl` ignores it. */
    private request;
    /**
     * One discovery of a cell rectangle: the search itself, repeated with exact time bounds if its page
     * was truncated and overran them, then bounded gap-fill searches if holes remain in `view`. Everything is cached at once; an abort caches
     * nothing.
     */
    private discover;
    /** Throws when the catalog was reset since `generation` or `signal` aborted for any reason but its deadline. */
    private assertLive;
    /** True while every cached scene a claim relied on is still the one it was planned against. */
    private reusedHolds;
    private linkReused;
    /**
     * Whether the search just made for `searched` also answers `live`, the same query with another
     * `dateRange`. When that search certified nothing (its follow-ups are disabled or ran out), the
     * scenes it could have returned decide.
     */
    rangeHolds(viewportBounds3857: readonly [number, number, number, number], searched: CoverageQuery, live: CoverageQuery): boolean;
    /**
     * Whether an assessment of truncated `region` for the exact range `made` also answers `wanted`.
     */
    private assessmentHolds;
    private markAssessed;
    /**
     * Distinguish a failed request (cooldown) from a spent budget (resume at `pass` on revisit). A
     * last page for one side of the holes (see `gapRequest`) settles only that side, so all of them
     * are asked for next, as they are after a first page that `guessed` its time bound.
     */
    private fillGaps;
    /** Gap-fill the holes of `view` beside the cached first page of `region`. */
    private assessRegion;
    /**
     * The follow-up search for the parts of `view` that no clear scene covers yet: a `MultiPoint`
     * sample of those holes. Undefined means covered, null means a capacity limit
     * prevents further discovery. Records in `reused` the cached
     * scenes it relied on (with their revisions), and in `metas` what it derived from `first`.
     * `cursor` is the oldest timestamp of the first page.
     */
    private gapRequest;
    private wait;
    /** One waiter abandoned `search`; abort the request once nobody is waiting for it. */
    private release;
    private addRegion;
    private detachRegion;
    private invalidateItem;
    private evictItems;
}
