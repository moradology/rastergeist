/**
 * Zero-dependency TypeScript STAC API client, deterministic item filter/deduplicator,
 * and builder for the `mosaic` option of `RastergeistClient.render()` (`js/rastergeist.js`).
 */
export const EARTH_SEARCH_V1_ENDPOINT = "https://earth-search.aws.element84.com/v1/search";
const ORIGIN_SHIFT = 20037508.342789244;
const MAX_MERCATOR_LAT = 85.0511287798066;
/** Max painter scenes per mosaic; mirrors `MAX_MOSAIC_SCENES` in `js/rastergeist.js`. */
export const MAX_MOSAIC_SCENES = 256;
/** Max band inputs per mosaic scene; mirrors `MAX_SOURCES` in `js/rastergeist.js`. */
export const MAX_SCENE_INPUTS = 16;
export function lonLatTo3857(lon, lat) {
    const clampedLat = Math.max(-MAX_MERCATOR_LAT, Math.min(MAX_MERCATOR_LAT, lat));
    const x = (lon * ORIGIN_SHIFT) / 180.0;
    const y = (Math.log(Math.tan(((90.0 + clampedLat) * Math.PI) / 360.0)) /
        (Math.PI / 180.0)) *
        (ORIGIN_SHIFT / 180.0);
    return [x, y];
}
export function epsg3857ToLonLat(x, y) {
    const lon = (x / ORIGIN_SHIFT) * 180.0;
    const latRad = 2.0 * Math.atan(Math.exp((y / ORIGIN_SHIFT) * Math.PI)) - Math.PI / 2.0;
    const lat = (latRad * 180.0) / Math.PI;
    return [
        Math.max(-180, Math.min(180, lon)),
        Math.max(-MAX_MERCATOR_LAT, Math.min(MAX_MERCATOR_LAT, lat)),
    ];
}
export function bounds3857ToBbox4326(bounds3857) {
    const [west, south] = epsg3857ToLonLat(bounds3857[0], bounds3857[1]);
    const [east, north] = epsg3857ToLonLat(bounds3857[2], bounds3857[3]);
    return [west, south, east, north];
}
export function bboxesIntersect(a, b) {
    return a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1];
}
export function bboxContains(outer, inner) {
    return (outer[0] <= inner[0] &&
        outer[1] <= inner[1] &&
        outer[2] >= inner[2] &&
        outer[3] >= inner[3]);
}
/**
 * Strictly pre-filter STAC items to those whose projected EPSG:3857 bbox
 * intersects `viewportBounds3857`. Items without a valid bbox are excluded
 * so off-screen scenes never trigger TIFF header probes in WASM.
 */
export function selectVisibleItems(items, viewportBounds3857) {
    return items.filter((item) => {
        const b = bboxTo3857(item.bbox);
        return b !== undefined && bboxesIntersect(b, viewportBounds3857);
    });
}
export function bboxTo3857(bbox) {
    if (!bbox || (bbox.length !== 4 && bbox.length !== 6))
        return undefined;
    // A 3D STAC bbox is [west, south, minZ, east, north, maxZ].
    const three = bbox.length === 6;
    const west = bbox[0];
    const south = bbox[1];
    const east = bbox[three ? 3 : 2];
    const north = bbox[three ? 4 : 3];
    if (west === undefined ||
        south === undefined ||
        east === undefined ||
        north === undefined ||
        !Number.isFinite(west) ||
        !Number.isFinite(south) ||
        !Number.isFinite(east) ||
        !Number.isFinite(north)) {
        return undefined;
    }
    const [minX, minY] = lonLatTo3857(west, south);
    const [maxX, maxY] = lonLatTo3857(east, north);
    if (minX >= maxX || minY >= maxY)
        return undefined;
    return [minX, minY, maxX, maxY];
}
export function extractEpsg(item) {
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
export function isCogAsset(asset, requireHttps = true) {
    if (!asset || typeof asset.href !== "string" || !asset.href.trim()) {
        return false;
    }
    const href = asset.href.trim();
    if (requireHttps) {
        if (!href.toLowerCase().startsWith("https://"))
            return false;
    }
    else if (!href.toLowerCase().startsWith("https://") &&
        !href.toLowerCase().startsWith("http://")) {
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
function parseTimestamp(value) {
    if (value === null || value === undefined)
        return null;
    const ms = value instanceof Date ? value.getTime() : Date.parse(value);
    return Number.isFinite(ms) ? ms : null;
}
function getItemTimestamp(item) {
    return parseTimestamp(item.properties?.datetime ??
        item.properties?.start_datetime ??
        item.properties?.end_datetime);
}
function getCloudCover(item) {
    const value = item.properties?.["eo:cloud_cover"];
    return typeof value === "number" && Number.isFinite(value) ? value : null;
}
function computeItemMeta(item) {
    const instant = parseTimestamp(item.properties?.datetime);
    const start = instant ?? parseTimestamp(item.properties?.start_datetime);
    const end = instant ?? parseTimestamp(item.properties?.end_datetime);
    return {
        bounds3857: bboxTo3857(item.bbox),
        timestamp: getItemTimestamp(item),
        timeStart: start ?? end,
        timeEnd: end ?? start,
        cloud: getCloudCover(item),
    };
}
/**
 * A STAC API `datetime` parameter (an instant, `start/end`, or an open `../end` / `start/..`
 * interval) as inclusive epoch-ms bounds, or null when it cannot be parsed.
 */
function parseDatetimeInterval(value) {
    const parts = value.trim().split("/");
    if (parts.length > 2)
        return null;
    const ends = parts.map((part, i) => {
        const s = part.trim();
        if (parts.length === 2 && (s === "" || s === "..")) {
            return i === 0 ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
        }
        return Date.parse(s);
    });
    const start = ends[0];
    const end = ends[ends.length - 1];
    if (Number.isNaN(start) || Number.isNaN(end) || start > end)
        return null;
    return [start, end];
}
/** A lookup that memoizes `computeItemMeta` for the lifetime of one call. */
function perCallMeta() {
    const cache = new Map();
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
function namedError(name, message) {
    if (typeof DOMException === "function")
        return new DOMException(message, name);
    const err = new Error(message);
    err.name = name;
    return err;
}
/** The rejection value for an aborted caller `signal`: its `reason` when that is an error. */
function abortReason(signal) {
    const reason = signal.reason;
    return reason instanceof Error || (typeof DOMException === "function" && reason instanceof DOMException)
        ? reason
        : namedError("AbortError", "STAC search aborted");
}
/** True for rejections caused by an abort signal (`AbortError`), not a timeout or HTTP error. */
export function isAbortError(err) {
    return typeof err === "object" && err !== null && err.name === "AbortError";
}
/** True for rejections caused by `timeoutMs` elapsing (`TimeoutError`). */
export function isTimeoutError(err) {
    return typeof err === "object" && err !== null && err.name === "TimeoutError";
}
/**
 * Query any STAC API `/search` endpoint via HTTP POST. With `timeoutMs` (or an aborted
 * `signal`), the returned promise rejects promptly even if `fetchImpl` ignores its signal.
 */
export async function searchStac(endpoint, req, fetchImpl = fetch, opts = {}) {
    const timeoutMs = opts.timeoutMs;
    if (typeof timeoutMs !== "number" || !(timeoutMs > 0) || !Number.isFinite(timeoutMs)) {
        return postSearch(endpoint, req, fetchImpl, opts.signal);
    }
    const outer = opts.signal;
    if (outer?.aborted)
        throw abortReason(outer);
    const controller = new AbortController();
    const onAbort = () => controller.abort(abortReason(outer));
    outer?.addEventListener("abort", onAbort, { once: true });
    const timer = setTimeout(() => controller.abort(namedError("TimeoutError", `STAC search timed out after ${timeoutMs} ms`)), timeoutMs);
    const aborted = new Promise((_, reject) => {
        controller.signal.addEventListener("abort", () => reject(controller.signal.reason), { once: true });
    });
    const response = postSearch(endpoint, req, fetchImpl, controller.signal);
    response.catch(() => undefined);
    try {
        return await Promise.race([response, aborted]);
    }
    finally {
        clearTimeout(timer);
        outer?.removeEventListener("abort", onAbort);
    }
}
async function postSearch(endpoint, req, fetchImpl, signal) {
    const resp = await fetchImpl(endpoint, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            Accept: "application/geo+json, application/json",
        },
        body: JSON.stringify(req),
        ...(signal ? { signal } : {}),
    });
    if (!resp.ok) {
        let detail = "";
        try {
            detail = (await resp.text()).slice(0, 200);
        }
        catch {
            detail = "";
        }
        throw new Error(`STAC search failed (${resp.status} ${resp.statusText})${detail ? `: ${detail}` : ""}`);
    }
    const payload = (await resp.json());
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
export function filterAndOrderStacItems(items, filter = {}) {
    return orderStacItems(items, filter, perCallMeta());
}
function orderStacItems(items, filter, metaOf) {
    const { maxCloudCover, dateRange, sortBy = "cloud", dedupeByGridCode = true, maxScenes, requiredAssets = [], requireCogHttps = true, } = filter;
    const startMs = parseTimestamp(dateRange?.start);
    const endMs = parseTimestamp(dateRange?.end);
    const filtered = items.filter((item) => {
        if (!item || !item.assets || !item.properties)
            return false;
        if (typeof maxCloudCover === "number" && Number.isFinite(maxCloudCover)) {
            const cloud = metaOf(item).cloud;
            if (cloud === null || cloud > maxCloudCover)
                return false;
        }
        if (startMs !== null || endMs !== null) {
            const ts = metaOf(item).timestamp;
            if (ts === null)
                return false;
            if (startMs !== null && ts < startMs)
                return false;
            if (endMs !== null && ts > endMs)
                return false;
        }
        for (const key of requiredAssets) {
            const asset = item.assets[key];
            if (!asset)
                return false;
            if (requireCogHttps) {
                if (!isCogAsset(asset, true))
                    return false;
            }
            else if (typeof asset.href !== "string" || !asset.href.trim()) {
                return false;
            }
        }
        return true;
    });
    // Sort best-first (highest priority at index 0) so deduplication and maxScenes
    // keep the highest-priority candidates deterministically.
    const bestFirst = [...filtered].sort((a, b) => {
        const metaA = metaOf(a);
        const metaB = metaOf(b);
        const cloudA = metaA.cloud ?? Number.POSITIVE_INFINITY;
        const cloudB = metaB.cloud ?? Number.POSITIVE_INFINITY;
        const tsA = metaA.timestamp ?? Number.NEGATIVE_INFINITY;
        const tsB = metaB.timestamp ?? Number.NEGATIVE_INFINITY;
        if (sortBy === "newest") {
            if (tsA !== tsB)
                return tsB - tsA;
            if (cloudA !== cloudB)
                return cloudA - cloudB;
        }
        else {
            if (cloudA !== cloudB)
                return cloudA - cloudB;
            if (tsA !== tsB)
                return tsB - tsA;
        }
        return a.id.localeCompare(b.id);
    });
    let selected;
    if (dedupeByGridCode) {
        const seenGridCodes = new Set();
        selected = [];
        for (const item of bestFirst) {
            const code = item.properties?.["grid:code"];
            if (typeof code === "string" && code.trim()) {
                if (seenGridCodes.has(code))
                    continue;
                seenGridCodes.add(code);
            }
            selected.push(item);
        }
    }
    else {
        selected = bestFirst;
    }
    if (typeof maxScenes === "number" && Number.isFinite(maxScenes)) {
        selected = selected.slice(0, Math.max(0, Math.floor(maxScenes)));
    }
    // Convert best-first into painter's order (bottom -> top), the order `render({ mosaic })` expects.
    return selected.reverse();
}
function computeAddOffset(scale, offset) {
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
export function buildRastergeistMosaic(items, opts = {}) {
    return buildMosaicWithMeta(items, opts, perCallMeta());
}
function buildMosaicWithMeta(items, opts, metaOf) {
    const assetKeys = opts.assets && opts.assets.length > 0 ? [...opts.assets] : ["red", "nir"];
    if (assetKeys.length > MAX_SCENE_INPUTS) {
        throw new RangeError(`At most ${MAX_SCENE_INPUTS} assets per mosaic scene (got ${assetKeys.length})`);
    }
    const bandNames = opts.bandNames ?? {};
    const ordered = opts.filter
        ? orderStacItems(items, {
            ...opts.filter,
            requiredAssets: opts.filter.requiredAssets
                ? Array.from(new Set([...opts.filter.requiredAssets, ...assetKeys]))
                : assetKeys,
        }, metaOf)
        : [...items];
    const excluded = [];
    const candidates = [];
    for (const item of ordered) {
        const inputs = [];
        const rasterBands = {};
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
        const meta = metaOf(item);
        // Copied: cached catalog metadata must never be aliased into caller-visible results.
        const bounds3857 = meta.bounds3857
            ? [...meta.bounds3857]
            : undefined;
        candidates.push({
            inputs,
            ...(bounds3857 ? { bounds3857 } : {}),
            id: item.id,
            epsg: extractEpsg(item),
            cloudCover: meta.cloud,
            datetime: item.properties?.datetime ?? null,
            gridCode: item.properties?.["grid:code"] ?? null,
            rasterBands,
        });
    }
    // The top scene is the highest priority: it defines the shared band scaling.
    const top = candidates[candidates.length - 1];
    const sameScaling = (c) => c.inputs.every((input, i) => {
        const ref = top?.inputs[i];
        return ref !== undefined && input.scale === ref.scale && input.addOffset === ref.addOffset;
    });
    let kept = [];
    for (const c of candidates) {
        if (sameScaling(c))
            kept.push(c);
        else
            excluded.push({ id: c.id, reason: "band-scaling" });
    }
    if (kept.length > MAX_MOSAIC_SCENES) {
        for (const c of kept.slice(0, kept.length - MAX_MOSAIC_SCENES)) {
            excluded.push({ id: c.id, reason: "scene-cap" });
        }
        kept = kept.slice(kept.length - MAX_MOSAIC_SCENES);
    }
    const scenes = kept.map((c, painterOrder) => ({ ...c, painterOrder }));
    const mosaic = scenes.map((sc) => ({
        inputs: sc.inputs.map(({ url, band, revision }) => ({
            url,
            band: band ?? 0,
            ...(revision !== undefined ? { revision } : {}),
        })),
        ...(sc.bounds3857 ? { bounds3857: [...sc.bounds3857] } : {}),
    }));
    const epsgSet = new Set();
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const sc of scenes) {
        if (sc.epsg !== null)
            epsgSet.add(sc.epsg);
        if (sc.bounds3857) {
            minX = Math.min(minX, sc.bounds3857[0]);
            minY = Math.min(minY, sc.bounds3857[1]);
            maxX = Math.max(maxX, sc.bounds3857[2]);
            maxY = Math.max(maxY, sc.bounds3857[3]);
        }
    }
    // Formula bindings from the top scene's raster:bands (shared by every kept scene).
    const topScene = scenes[scenes.length - 1];
    const formulaEnv = {};
    assetKeys.forEach((key, idx) => {
        const input = topScene?.inputs[idx];
        const binding = {
            idx,
            scale: input?.scale ?? 1.0,
            addOffset: input?.addOffset ?? 0.0,
        };
        const varName = bandNames[key] ?? key;
        formulaEnv[varName] = binding;
        formulaEnv[`b${idx}`] = binding;
    });
    const unionBounds = Number.isFinite(minX) &&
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
/**
 * In-memory spatial cache of discovered `StacItem`s keyed by `id` for lazy global
 * pan/zoom coverage. Tracks queried EPSG:3857 regions so panning within already-covered
 * bounds makes 0 STAC API calls, and strictly pre-filters items by bbox intersection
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
 *   also counts only while every item its search returned is still cached; evicting one drops it.
 * - One POST per region: concurrent `ensureCoverage` calls whose viewport lies inside an
 *   in-flight search's padded bounds (exactly the same search parameters) share it.
 * - Abort semantics: each caller may abandon its own wait (`signal`); the HTTP request is
 *   aborted only when every waiter has abandoned it, or when `timeoutMs` elapses
 *   (`TimeoutError`), `abort()` or `clear()` is called. Aborted responses never enter the cache.
 * - Items are treated as immutable: their EPSG:3857 bbox, timestamp and cloud cover are derived
 *   once on insert, so culling and sorting never repeat projection or date parsing.
 */
export class LazyStacCatalog {
    endpoint;
    collections;
    limit;
    baseQuery;
    baseDatetime;
    padFraction;
    fetchImpl;
    maxItems;
    maxRegions;
    timeoutMs;
    /** Insertion order is recency order: the first entry is the least recently used. */
    itemsById = new Map();
    /** Least recently hit first. */
    fetchedRegions = [];
    inFlight = new Set();
    metaOf = (item) => {
        const entry = this.itemsById.get(item.id);
        return entry && entry.item === item ? entry.meta : computeItemMeta(item);
    };
    stacQueries = 0;
    cacheHits = 0;
    /** `ensureCoverage` calls that joined an in-flight search instead of issuing a POST. */
    sharedRequests = 0;
    /** Items evicted by the `maxItems` bound. */
    evictedItems = 0;
    constructor(opts = {}) {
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
        this.maxItems = positiveInteger(opts.maxItems, 2000);
        this.maxRegions = positiveInteger(opts.maxRegions, 256);
        this.timeoutMs =
            typeof opts.timeoutMs === "number" && opts.timeoutMs >= 0 ? opts.timeoutMs : 15000;
    }
    get size() {
        return this.itemsById.size;
    }
    /** Number of remembered covered regions. */
    get regionCount() {
        return this.fetchedRegions.length;
    }
    /** Number of STAC searches currently in flight. */
    get pendingRequests() {
        return this.inFlight.size;
    }
    allItems() {
        return Array.from(this.itemsById.values(), (entry) => entry.item);
    }
    /** Aborts every in-flight search (waiters reject with an `AbortError`) and empties the cache. */
    clear() {
        this.abort();
        this.itemsById.clear();
        this.fetchedRegions = [];
        this.stacQueries = 0;
        this.cacheHits = 0;
        this.sharedRequests = 0;
        this.evictedItems = 0;
    }
    /** Aborts every in-flight search; all of their waiters reject with an `AbortError`. */
    abort() {
        for (const search of [...this.inFlight]) {
            this.inFlight.delete(search);
            search.controller.abort(namedError("AbortError", "STAC search aborted"));
        }
    }
    /**
     * True when a remembered region contains the viewport and was searched with parameters that
     * cover `query` (see the class invariants). Pass the same `query` as to `ensureCoverage`.
     */
    isCovered(viewportBounds3857, query = {}) {
        return this.coveredBy(viewportBounds3857, this.searchParams(query));
    }
    coveredBy(viewportBounds3857, params) {
        const regions = this.fetchedRegions;
        for (let i = regions.length - 1; i >= 0; i--) {
            const region = regions[i];
            if (bboxContains(region.bounds, viewportBounds3857) && regionCovers(region, params)) {
                if (i !== regions.length - 1) {
                    regions.splice(i, 1);
                    regions.push(region);
                }
                return true;
            }
        }
        return false;
    }
    /**
     * Insert `items` into the cache. With `coveredBounds3857`, the caller asserts they are every
     * item matching `query` (default: the catalog's base search) inside those bounds, so the
     * region then counts as covered for `query` and any stricter cloud cap.
     */
    addItems(items, coveredBounds3857, query = {}) {
        const region = coveredBounds3857
            ? this.newRegion(coveredBounds3857, this.searchParams(query), true)
            : undefined;
        return this.cacheItems(items, region);
    }
    newRegion(bounds, params, complete) {
        return { bounds: [bounds[0], bounds[1], bounds[2], bounds[3]], itemIds: new Set(), params, complete };
    }
    cacheItems(items, region) {
        let added = 0;
        for (const item of items) {
            if (!item || typeof item.id !== "string" || !item.id)
                continue;
            const prev = this.itemsById.get(item.id);
            if (prev)
                this.itemsById.delete(item.id);
            else
                added++;
            const entry = {
                item,
                meta: prev && prev.item === item ? prev.meta : computeItemMeta(item),
                regions: prev ? prev.regions : new Set(),
            };
            this.itemsById.set(item.id, entry);
            if (region) {
                region.itemIds.add(item.id);
                entry.regions.add(region);
            }
        }
        if (region)
            this.addRegion(region);
        this.evictItems();
        return added;
    }
    async ensureCoverage(viewportBounds3857, opts = {}) {
        if (opts.signal?.aborted)
            throw abortReason(opts.signal);
        const params = this.searchParams(opts);
        if (!opts.force && this.coveredBy(viewportBounds3857, params)) {
            this.cacheHits++;
            return this.result(false, false, 0);
        }
        const spanX = viewportBounds3857[2] - viewportBounds3857[0];
        const spanY = viewportBounds3857[3] - viewportBounds3857[1];
        const padX = spanX * this.padFraction;
        const padY = spanY * this.padFraction;
        const paddedBounds = [
            Math.max(-ORIGIN_SHIFT, viewportBounds3857[0] - padX),
            Math.max(-ORIGIN_SHIFT, viewportBounds3857[1] - padY),
            Math.min(ORIGIN_SHIFT, viewportBounds3857[2] + padX),
            Math.min(ORIGIN_SHIFT, viewportBounds3857[3] + padY),
        ];
        for (const search of this.inFlight) {
            if (search.params.key === params.key && bboxContains(search.bounds, viewportBounds3857)) {
                this.sharedRequests++;
                return this.wait(search, opts.signal, true);
            }
        }
        const timeoutMs = opts.timeoutMs ?? this.timeoutMs;
        return this.wait(this.startSearch(params, paddedBounds, timeoutMs), opts.signal, false);
    }
    /**
     * Cached items whose bbox intersects the viewport and that match `query` as the STAC API would
     * filter them: `maxCloudCover` drops items above the cap or without `eo:cloud_cover`, and
     * `datetime` (an instant or `start/end` interval, open ends `..`) drops items whose acquisition
     * time lies outside it. Absent fields do not filter. Returned items are LRU-touched.
     */
    visibleItems(viewportBounds3857, query = {}) {
        const cap = typeof query.maxCloudCover === "number" && Number.isFinite(query.maxCloudCover)
            ? query.maxCloudCover
            : undefined;
        const interval = query.datetime !== undefined ? parseDatetimeInterval(query.datetime) : null;
        const hits = [];
        for (const entry of this.itemsById.values()) {
            const b = entry.meta.bounds3857;
            if (b === undefined || !bboxesIntersect(b, viewportBounds3857))
                continue;
            const meta = entry.meta;
            if (cap !== undefined && (meta.cloud === null || meta.cloud > cap))
                continue;
            if (interval &&
                (meta.timeStart === null || meta.timeEnd === null || meta.timeEnd < interval[0] || meta.timeStart > interval[1])) {
                continue;
            }
            hits.push(entry);
        }
        // LRU touch after the scan: re-inserting during iteration would revisit entries.
        for (const entry of hits) {
            this.itemsById.delete(entry.item.id);
            this.itemsById.set(entry.item.id, entry);
        }
        return hits.map((entry) => entry.item);
    }
    buildVisibleMosaic(viewportBounds3857, opts = {}) {
        const visible = this.visibleItems(viewportBounds3857, opts.query);
        return buildMosaicWithMeta(visible, opts, this.metaOf);
    }
    /** Resolve `query` against the catalog's collections, limit, datetime and base query. */
    searchParams(query) {
        const cap = typeof query.maxCloudCover === "number" && Number.isFinite(query.maxCloudCover)
            ? query.maxCloudCover
            : undefined;
        // A pushed-down cap replaces any base `eo:cloud_cover` constraint.
        let rest = this.baseQuery;
        if (cap !== undefined && rest && "eo:cloud_cover" in rest) {
            const others = {};
            for (const [field, constraint] of Object.entries(rest)) {
                if (field !== "eo:cloud_cover")
                    others[field] = constraint;
            }
            rest = others;
        }
        const stacQuery = cap !== undefined ? { ...(rest ?? {}), "eo:cloud_cover": { lte: cap } } : rest;
        const datetime = query.datetime ?? this.baseDatetime;
        const limit = query.limit ?? this.limit;
        return {
            key: JSON.stringify([this.collections, limit, datetime ?? null, stacQuery ?? null]),
            familyKey: JSON.stringify([this.collections, datetime ?? null, rest ?? null]),
            cloud: cap ?? Number.POSITIVE_INFINITY,
            request: {
                collections: this.collections,
                limit,
                ...(datetime ? { datetime } : {}),
                ...(stacQuery ? { query: stacQuery } : {}),
            },
        };
    }
    result(fetched, shared, added) {
        return {
            fetched,
            shared,
            added,
            totalCached: this.itemsById.size,
            stacQueries: this.stacQueries,
            cacheHits: this.cacheHits,
        };
    }
    startSearch(params, bounds, timeoutMs) {
        const req = { ...params.request, bbox: bounds3857ToBbox4326(bounds) };
        const controller = new AbortController();
        let timer;
        if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
            timer = setTimeout(() => controller.abort(namedError("TimeoutError", `STAC search timed out after ${timeoutMs} ms`)), timeoutMs);
        }
        // Rejects as soon as the controller aborts, even if `fetchImpl` ignores the signal.
        const aborted = new Promise((_, reject) => {
            controller.signal.addEventListener("abort", () => reject(controller.signal.reason), { once: true });
        });
        const response = searchStac(this.endpoint, req, this.fetchImpl, { signal: controller.signal });
        response.catch(() => undefined);
        const search = {
            params,
            bounds,
            controller,
            waiters: 0,
            settled: false,
            promise: Promise.race([response, aborted])
                .then((collection) => {
                this.stacQueries++;
                const returned = collection.features.length;
                const matched = collection.numberMatched ?? collection.context?.matched;
                const complete = typeof matched === "number" && Number.isFinite(matched)
                    ? matched <= returned
                    : returned < (req.limit ?? Number.POSITIVE_INFINITY);
                const added = this.cacheItems(collection.features, this.newRegion(bounds, params, complete));
                return this.result(true, false, added);
            })
                .finally(() => {
                search.settled = true;
                clearTimeout(timer);
                this.inFlight.delete(search);
            }),
        };
        search.promise.catch(() => undefined);
        this.inFlight.add(search);
        return search;
    }
    wait(search, signal, shared) {
        search.waiters++;
        const shape = (r) => (shared ? { ...r, shared: true } : r);
        if (!signal)
            return search.promise.then(shape);
        return new Promise((resolve, reject) => {
            let done = false;
            const onAbort = () => {
                if (done)
                    return;
                done = true;
                reject(abortReason(signal));
                this.release(search);
            };
            signal.addEventListener("abort", onAbort, { once: true });
            search.promise.then((r) => {
                if (done)
                    return;
                done = true;
                signal.removeEventListener("abort", onAbort);
                resolve(shape(r));
            }, (err) => {
                if (done)
                    return;
                done = true;
                signal.removeEventListener("abort", onAbort);
                reject(err);
            });
        });
    }
    /** One waiter abandoned `search`; abort the request once nobody is waiting for it. */
    release(search) {
        search.waiters--;
        if (search.waiters > 0 || search.settled)
            return;
        this.inFlight.delete(search);
        search.controller.abort(namedError("AbortError", "STAC search abandoned by every caller"));
    }
    addRegion(region) {
        const kept = [];
        for (const r of this.fetchedRegions) {
            if (!bboxContains(region.bounds, r.bounds) || !regionCovers(region, r.params)) {
                kept.push(r);
                continue;
            }
            // Subsumed: its claims move to the containing region, so evictions still invalidate it.
            for (const id of r.itemIds) {
                region.itemIds.add(id);
                const entry = this.itemsById.get(id);
                if (entry) {
                    entry.regions.delete(r);
                    entry.regions.add(region);
                }
            }
        }
        kept.push(region);
        while (kept.length > this.maxRegions)
            this.detachRegion(kept.shift());
        this.fetchedRegions = kept;
    }
    detachRegion(region) {
        for (const id of region.itemIds)
            this.itemsById.get(id)?.regions.delete(region);
    }
    evictItems() {
        if (this.itemsById.size <= this.maxItems)
            return;
        const invalid = new Set();
        for (const [id, entry] of this.itemsById) {
            if (this.itemsById.size <= this.maxItems)
                break;
            this.itemsById.delete(id);
            this.evictedItems++;
            for (const region of entry.regions)
                invalid.add(region);
        }
        if (!invalid.size)
            return;
        this.fetchedRegions = this.fetchedRegions.filter((region) => !invalid.has(region));
        for (const region of invalid)
            this.detachRegion(region);
    }
}
/**
 * True when `region`'s search answers a search with `params`: identical parameters, or a
 * complete (untruncated) search of the same family whose cloud cap is at least as loose.
 */
function regionCovers(region, params) {
    if (region.params.key === params.key)
        return true;
    return region.complete && region.params.familyKey === params.familyKey && region.params.cloud >= params.cloud;
}
function positiveInteger(value, fallback) {
    return typeof value === "number" && Number.isFinite(value) && value >= 1 ? Math.floor(value) : fallback;
}
