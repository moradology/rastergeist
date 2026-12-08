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
    const x = (lon * ORIGIN_SHIFT) / 180.0;
    if (lat === 0)
        return [x, 0];
    if (lat >= MAX_MERCATOR_LAT)
        return [x, ORIGIN_SHIFT];
    if (lat <= -MAX_MERCATOR_LAT)
        return [x, -ORIGIN_SHIFT];
    const y = (Math.log(Math.tan(((90.0 + lat) * Math.PI) / 360.0)) /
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
    const views = clippedViews(viewportBounds3857);
    if (!views.length)
        return [];
    return items.filter((item) => {
        const parts = bboxPartsTo3857(item.bbox);
        return parts.some((b) => views.some((v) => bboxesIntersect(b, v)));
    });
}
function bboxPartsTo3857(bbox) {
    if (!bbox || (bbox.length !== 4 && bbox.length !== 6))
        return [];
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
        !Number.isFinite(north) ||
        south >= north) {
        return [];
    }
    const [, minY] = lonLatTo3857(0, south);
    const [, maxY] = lonLatTo3857(0, north);
    if (minY >= maxY)
        return [];
    if (west > east) {
        // RFC 7946 / STAC antimeridian-crossing bbox: [west, south, 180, north] U [-180, south, east, north].
        const parts = [];
        const [wMinX] = lonLatTo3857(west, south);
        if (wMinX < ORIGIN_SHIFT)
            parts.push(...clippedViews([wMinX, minY, ORIGIN_SHIFT, maxY]));
        const [eMaxX] = lonLatTo3857(east, north);
        if (eMaxX > -ORIGIN_SHIFT)
            parts.push(...clippedViews([-ORIGIN_SHIFT, minY, eMaxX, maxY]));
        return parts;
    }
    const [minX] = lonLatTo3857(west, south);
    const [maxX] = lonLatTo3857(east, north);
    if (minX >= maxX)
        return [];
    return clippedViews([minX, minY, maxX, maxY]);
}
export function bboxTo3857(bbox) {
    const parts = bboxPartsTo3857(bbox);
    return parts.length === 1 ? parts[0] : undefined;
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
    const boundsParts3857 = bboxPartsTo3857(item.bbox);
    return {
        bounds3857: boundsParts3857.length === 1 ? boundsParts3857[0] : undefined,
        boundsParts3857,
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
export function filterAndOrderStacItems(items, filter = {}) {
    return orderStacItems(items, filter, perCallMeta());
}
/** STAC ids are unique inside a collection. Prefix its length to keep the pair unambiguous. */
function itemKey(item) {
    const collection = item.collection ?? "";
    return `${collection.length}:${collection}${item.id}`;
}
function comparePriority(a, b, sortBy, metaOf) {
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
    return a.id.localeCompare(b.id) || (a.collection ?? "").localeCompare(b.collection ?? "");
}
function orderStacItems(items, filter, metaOf, pins) {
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
        // Pins precede both grid-code deduplication and the scene cap.
        const pinA = pins?.get(itemKey(a)) ?? -1;
        const pinB = pins?.get(itemKey(b)) ?? -1;
        if (pinA !== pinB)
            return pinB - pinA;
        return comparePriority(a, b, sortBy, metaOf);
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
function buildMosaicWithMeta(items, opts, metaOf, pins) {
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
        }, metaOf, pins)
        : pins?.size
            ? [...items].sort((a, b) => (pins.get(itemKey(a)) ?? -1) - (pins.get(itemKey(b)) ?? -1))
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
            ...(item.collection ? { collection: item.collection } : {}),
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
/** Finest discovery grid: 2^14 cells per side, each approximately 2.45 km wide. */
export const MAX_STAC_GRID_LEVEL = 14;
function rectsEqual(a, b) {
    return a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3];
}
function clippedViews(view) {
    if (!view.every(Number.isFinite) || view[0] > view[2] || view[1] > view[3]) {
        throw new RangeError("Expected finite, ordered viewport bounds in EPSG:3857");
    }
    const y0 = Math.max(-ORIGIN_SHIFT, view[1]);
    const y1 = Math.min(ORIGIN_SHIFT, view[3]);
    if (y0 >= y1 || view[0] >= view[2])
        return [];
    const WORLD = 2 * ORIGIN_SHIFT;
    if (view[2] - view[0] >= WORLD) {
        return [[-ORIGIN_SHIFT, y0, ORIGIN_SHIFT, y1]];
    }
    const shift = Math.floor((view[0] + ORIGIN_SHIFT) / WORLD) * WORLD;
    let x0 = view[0] - shift;
    let x1 = view[2] - shift;
    if (x0 >= ORIGIN_SHIFT) {
        x0 -= WORLD;
        x1 -= WORLD;
    }
    else if (x0 < -ORIGIN_SHIFT) {
        x0 += WORLD;
        x1 += WORLD;
    }
    if (x1 <= ORIGIN_SHIFT) {
        return x0 < x1 ? [[x0, y0, x1, y1]] : [];
    }
    const out = [];
    if (x0 < ORIGIN_SHIFT)
        out.push([x0, y0, ORIGIN_SHIFT, y1]);
    const westEnd = Math.min(ORIGIN_SHIFT, x1 - WORLD);
    if (westEnd > -ORIGIN_SHIFT)
        out.push([-ORIGIN_SHIFT, y0, westEnd, y1]);
    return out;
}
function gridLevel(view) {
    const extent = Math.max(view[2] - view[0], view[3] - view[1]);
    // An unpadded viewport intersects at most two cells per axis.
    return Math.min(MAX_STAC_GRID_LEVEL, Math.max(0, Math.floor(Math.log2(2 * ORIGIN_SHIFT / extent))));
}
function cellBounds(cells, level) {
    const count = 2 ** level, size = 2 * ORIGIN_SHIFT / count;
    const meters = (i) => (i - count / 2) * size;
    return [meters(cells[0]), meters(cells[1]), meters(cells[2]), meters(cells[3])];
}
function cellRect(bounds, level, contained = false) {
    const count = 2 ** level, size = 2 * ORIGIN_SHIFT / count;
    const edge = (meters, ceil) => {
        // Verify candidate edges in world coordinates. Adding count/2 to a float
        // can otherwise erase tiny remainders immediately west of a grid line.
        let i = Math.floor(meters / size + count / 2);
        if ((i - count / 2) * size > meters)
            i--;
        if ((i + 1 - count / 2) * size <= meters)
            i++;
        if (ceil && (i - count / 2) * size < meters)
            i++;
        return Math.max(0, Math.min(count, i));
    };
    return [edge(bounds[0], contained), edge(bounds[1], contained),
        edge(bounds[2], !contained), edge(bounds[3], !contained)];
}
/** Move a dyadic rectangle between levels, retaining only complete cells on coarsening. */
function atLevel(rect, from, to) {
    const scale = 2 ** (to - from);
    return [Math.ceil(rect[0] * scale), Math.ceil(rect[1] * scale),
        Math.floor(rect[2] * scale), Math.floor(rect[3] * scale)];
}
function cellCount(rectangles) {
    return rectangles.reduce((sum, [w, s, e, n]) => sum + Math.max(0, e - w) * Math.max(0, n - s), 0);
}
/** Disjoint horizontal strips above/below the overlap and side strips alongside it. */
function subtractCells(rectangles, covered) {
    const remaining = [];
    for (const rect of rectangles) {
        const [w, s, e, n] = rect;
        const left = Math.max(w, covered[0]), right = Math.min(e, covered[2]);
        const bottom = Math.max(s, covered[1]), top = Math.min(n, covered[3]);
        if (left >= right || bottom >= top) {
            remaining.push(rect);
            continue;
        }
        if (s < bottom)
            remaining.push([w, s, e, bottom]);
        if (top < n)
            remaining.push([w, top, e, n]);
        if (w < left)
            remaining.push([w, bottom, left, top]);
        if (right < e)
            remaining.push([right, bottom, e, top]);
    }
    return remaining;
}
/** Merge each row's adjacent runs, then extend matching runs into the next row.
 * Sweep only the y edges where membership changes, even on a world-wide query. */
function rowRuns(rects) {
    if (rects.length < 2)
        return rects;
    const cuts = [...new Set(rects.flatMap(r => [r[1], r[3]]))].sort((a, b) => a - b);
    const out = [];
    let previous = new Map();
    for (let i = 1; i < cuts.length; i++) {
        const south = cuts[i - 1], north = cuts[i];
        const intervals = rects.filter(r => r[1] <= south && r[3] >= north).sort((a, b) => a[0] - b[0]);
        const current = new Map();
        for (let j = 0; j < intervals.length;) {
            const first = intervals[j++];
            const west = first[0];
            let east = first[2];
            while (j < intervals.length && intervals[j][0] <= east)
                east = Math.max(east, intervals[j++][2]);
            const key = west + "/" + east;
            const run = previous.get(key);
            if (run) {
                run[3] = north;
                current.set(key, run);
            }
            else {
                const next = [west, south, east, north];
                out.push(next);
                current.set(key, next);
            }
        }
        previous = current;
    }
    return out;
}
function emptyDelta() {
    return { cellsHit: 0, cellsQueried: 0, cellsShared: 0, cellsSaved: 0 };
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
 *   covers a cell only while the matching items returned there remain cached.
 * - Concurrent `ensureCoverage` calls with identical parameters join searches for overlapping
 *   cells. The uncovered cells become disjoint rectangular POSTs.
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
        const entry = this.itemsById.get(itemKey(item));
        return entry && entry.item === item ? entry.meta : computeItemMeta(item);
    };
    pins = new Map();
    pinKey = "";
    rerankRequested = false;
    recentDelta = emptyDelta();
    totalDelta = emptyDelta();
    /** Cell counts for the most recently started ensureCoverage call. */
    get lastDelta() { return { ...this.recentDelta }; }
    /** Cumulative cell counts since the last clear(). */
    get deltaStats() { return { ...this.totalDelta }; }
    requestsMade = 0;
    cacheOnlyCalls = 0;
    sharedCalls = 0;
    evictionCount = 0;
    get stacQueries() { return this.requestsMade; }
    get cacheHits() { return this.cacheOnlyCalls; }
    /** `ensureCoverage` calls that joined an in-flight search instead of issuing a POST. */
    get sharedRequests() { return this.sharedCalls; }
    /** Items evicted by the `maxItems` bound. */
    get evictedItems() { return this.evictionCount; }
    constructor(opts = {}) {
        this.endpoint = opts.endpoint ?? EARTH_SEARCH_V1_ENDPOINT;
        this.collections = [...new Set(opts.collections ?? ["sentinel-2-l2a"])].sort();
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
    /** Switch the discovery collections, dropping old coverage, cached scenes and sticky priority. */
    setCollections(collections) {
        const next = [...new Set(collections)].sort();
        if (next.length === this.collections.length && next.every((id, i) => id === this.collections[i]))
            return;
        this.clear();
        this.collections = next;
    }
    /** Aborts every in-flight search (waiters reject with an `AbortError`) and empties the cache. */
    clear() {
        this.abort();
        this.rerank();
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
    abort() {
        for (const search of [...this.inFlight]) {
            this.inFlight.delete(search);
            search.controller.abort(namedError("AbortError", "STAC search aborted"));
        }
    }
    /**
     * True when every viewport cell has cached coverage for these search parameters, or the
     * caller explicitly seeded coverage of the viewport using `addItems`.
     */
    isCovered(viewportBounds3857, query = {}) {
        const views = clippedViews(viewportBounds3857);
        if (!views.length)
            return false;
        const params = this.searchParams(query);
        return views.every((view) => !this.coverage(view, gridLevel(view), params).missing.length);
    }
    coverage(view, target, params, force = false) {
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
            if (s.params.key === params.key && bboxesIntersect(envelope, cellBounds(s.cells, s.level))) {
                level = Math.max(level, Math.min(limit, s.level));
            }
        }
        const cells = atLevel(targetCells, target, level);
        let missing = [cells];
        if (force)
            return { cells, missing, level };
        const touched = new Set();
        for (let i = this.fetchedRegions.length - 1; i >= 0 && missing.length; i--) {
            const r = this.fetchedRegions[i];
            if (!r.complete) {
                const exactMatch = r.params.key === params.key &&
                    (r.level === undefined
                        ? rectsEqual(r.bounds, view)
                        : r.level === level && r.cells?.length === 1 && rectsEqual(r.cells[0], cells));
                if (exactMatch) {
                    missing = [];
                    touched.add(r);
                }
                continue;
            }
            if (!regionCovers(r, params) || !bboxesIntersect(envelope, r.bounds))
                continue;
            const before = cellCount(missing);
            if (r.level === undefined && bboxContains(r.bounds, view)) {
                missing = []; // addItems() may explicitly seed an exact sub-cell viewport.
            }
            else if (r.cells && r.level !== undefined) {
                for (const covered of r.cells)
                    missing = subtractCells(missing, atLevel(covered, r.level, level));
            }
            else {
                missing = subtractCells(missing, cellRect(r.bounds, level, true));
            }
            if (cellCount(missing) < before)
                touched.add(r);
        }
        if (touched.size) {
            this.fetchedRegions = [...this.fetchedRegions.filter((r) => !touched.has(r)), ...Array.from(touched).reverse()];
        }
        return { cells, missing, level };
    }
    /**
     * Insert `items` into the cache. With `coveredBounds3857`, the caller asserts they are every
     * item matching `query` (default: the catalog's base search) inside those bounds, so the
     * region then counts as covered for `query` and any stricter cloud cap.
     */
    addItems(items, coveredBounds3857, query = {}) {
        if (!coveredBounds3857)
            return this.cacheItems(items, undefined);
        const params = this.searchParams(query);
        const pieces = clippedViews(coveredBounds3857);
        if (!pieces.length)
            return this.cacheItems(items, undefined);
        let added = 0;
        for (const bounds of pieces) {
            added += this.cacheItems(items, this.newRegion(bounds, params, true));
        }
        return added;
    }
    newRegion(bounds, params, complete) {
        return { bounds: [bounds[0], bounds[1], bounds[2], bounds[3]], itemIds: new Set(), params, complete };
    }
    cacheItems(items, region) {
        let added = 0;
        for (const item of items) {
            if (!item || typeof item.id !== "string" || !item.id)
                continue;
            const key = itemKey(item);
            const prev = this.itemsById.get(key);
            const meta = prev && prev.item === item ? prev.meta : computeItemMeta(item);
            if (prev) {
                const prevParts = prev.meta.boundsParts3857;
                const nextParts = meta.boundsParts3857;
                if (prevParts.length !== nextParts.length ||
                    prevParts.some((p, i) => !rectsEqual(p, nextParts[i]))) {
                    this.invalidateItem(prev);
                }
                this.itemsById.delete(key);
            }
            else
                added++;
            const entry = {
                item,
                meta,
                regions: prev ? prev.regions : new Set(),
            };
            this.itemsById.set(key, entry);
            if (region) {
                region.itemIds.add(key);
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
        const views = clippedViews(viewportBounds3857);
        const delta = emptyDelta();
        if (!views.length) {
            this.recentDelta = delta;
            return this.result(false, false, 0, delta);
        }
        const timeoutMs = opts.timeoutMs ?? this.timeoutMs;
        const planPieces = (force) => {
            const waits = [];
            const sharedNonExact = [];
            const toStart = [];
            for (const view of views) {
                const targetLevel = gridLevel(view);
                let grid = this.coverage(view, targetLevel, params, force);
                if (this.padFraction && grid.missing.length) {
                    const dx = (view[2] - view[0]) * this.padFraction;
                    const dy = (view[3] - view[1]) * this.padFraction;
                    const ring = [
                        Math.max(-ORIGIN_SHIFT, view[0] - dx),
                        Math.max(-ORIGIN_SHIFT, view[1] - dy),
                        Math.min(ORIGIN_SHIFT, view[2] + dx),
                        Math.min(ORIGIN_SHIFT, view[3] + dy),
                    ];
                    grid = this.coverage(ring, targetLevel, params, force);
                }
                let missing = grid.missing;
                delta.cellsHit += cellCount([grid.cells]) - cellCount(missing);
                for (const search of this.inFlight) {
                    if (!missing.length)
                        break;
                    if (search.params.key !== params.key)
                        continue;
                    const isExact = search.level === grid.level && rectsEqual(search.cells, grid.cells);
                    const rest = subtractCells(missing, atLevel(search.cells, search.level, grid.level));
                    const shared = cellCount(missing) - cellCount(rest);
                    if (!shared)
                        continue;
                    delta.cellsShared += shared;
                    if (!isExact)
                        sharedNonExact.push(search);
                    waits.push(this.wait(search, opts.signal));
                    missing = rest;
                }
                delta.cellsQueried += cellCount(missing);
                for (const cells of rowRuns(missing)) {
                    toStart.push({ cells, level: grid.level });
                }
            }
            return { waits, sharedNonExact, toStart };
        };
        const first = planPieces(Boolean(opts.force));
        if (delta.cellsShared)
            this.sharedCalls++;
        delta.cellsSaved = delta.cellsHit + delta.cellsShared;
        this.recentDelta = delta;
        this.totalDelta.cellsHit += delta.cellsHit;
        this.totalDelta.cellsQueried += delta.cellsQueried;
        this.totalDelta.cellsShared += delta.cellsShared;
        this.totalDelta.cellsSaved += delta.cellsSaved;
        if (!first.toStart.length && !first.waits.length) {
            this.cacheOnlyCalls++;
            return this.result(false, false, 0, delta);
        }
        for (const { cells, level } of first.toStart) {
            const search = this.startSearch(params, cells, level, timeoutMs);
            first.waits.push(this.wait(search, opts.signal));
        }
        let added = (await Promise.all(first.waits)).reduce((sum, n) => sum + n, 0);
        // If we joined a broader in-flight search that turned out to be truncated,
        // re-evaluate coverage now that its completeness is known and query any gaps.
        if (first.sharedNonExact.some((s) => !s.complete)) {
            if (opts.signal?.aborted)
                throw abortReason(opts.signal);
            const followWaits = [];
            let followQueried = 0;
            for (const view of views) {
                const targetLevel = gridLevel(view);
                const grid = this.coverage(view, targetLevel, params, false);
                if (!grid.missing.length)
                    continue;
                followQueried += cellCount(grid.missing);
                for (const cells of rowRuns(grid.missing)) {
                    const search = this.startSearch(params, cells, grid.level, timeoutMs);
                    followWaits.push(this.wait(search, opts.signal));
                }
            }
            if (followWaits.length) {
                delta.cellsQueried += followQueried;
                this.recentDelta = { ...delta };
                this.totalDelta.cellsQueried += followQueried;
                added += (await Promise.all(followWaits)).reduce((sum, n) => sum + n, 0);
            }
        }
        return this.result(true, delta.cellsShared > 0, added, delta);
    }
    /**
     * Cached items whose bbox intersects the viewport and that match `query` as the STAC API would
     * filter them: `maxCloudCover` drops items above the cap or without `eo:cloud_cover`, and
     * `datetime` (an instant or `start/end` interval, open ends `..`) drops items whose acquisition
     * time lies outside it. Absent fields do not filter. Returned items are LRU-touched.
     */
    visibleItems(viewportBounds3857, query = {}) {
        const views = clippedViews(viewportBounds3857);
        if (!views.length)
            return [];
        const cap = typeof query.maxCloudCover === "number" && Number.isFinite(query.maxCloudCover)
            ? query.maxCloudCover
            : undefined;
        const interval = query.datetime !== undefined ? parseDatetimeInterval(query.datetime) : null;
        const hits = [];
        for (const entry of this.itemsById.values()) {
            const parts = entry.meta.boundsParts3857;
            if (!parts.length || !parts.some((b) => views.some((v) => bboxesIntersect(b, v))))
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
            const key = itemKey(entry.item);
            this.itemsById.delete(key);
            this.itemsById.set(key, entry);
        }
        return hits.map((entry) => entry.item);
    }
    buildVisibleMosaic(viewportBounds3857, opts = {}) {
        const visible = this.visibleItems(viewportBounds3857, opts.query);
        const filter = opts.filter;
        const key = JSON.stringify([filter, opts.query, opts.assets, opts.bandNames, opts.formula, opts.rankKey], (_, value) => {
            if (value && typeof value === "object" && !Array.isArray(value)) {
                return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)));
            }
            return value;
        });
        const sticky = opts.sticky === true;
        const sameRank = this.pinKey === key;
        const pins = sticky && sameRank ? this.pins : undefined;
        const built = buildMosaicWithMeta(visible, opts, this.metaOf, pins);
        const reason = this.rerankRequested ? "rerank" : !this.pinKey ? "initial" :
            !sameRank ? "rank-change" : sticky ? "pan" : "ranked";
        const stack = { mode: sticky ? "sticky" : "ranked", reason,
            kept: 0, pinned: 0, appended: 0, dropped: 0, outranked: 0,
            pinnedIds: [], appendedIds: [], pinnedOrders: [], appendedOrders: [] };
        const next = new Map();
        // With no filter, input order is the caller's painter priority. Explicit
        // filter:{} selects the default cloud ranking, including grid deduplication.
        const inputOrder = filter ? null : new Map(visible.map((item, index) => [itemKey(item), index]));
        let worstAbove;
        // Inspect the final, drawable stack, after caps, grid dedup and scale
        // exclusions. A scene remains outranked on repeated builds if still buried.
        for (let i = built.scenes.length - 1; i >= 0; i--) {
            const scene = built.scenes[i];
            const id = itemKey(scene);
            const item = this.itemsById.get(id).item;
            next.set(id, scene.painterOrder);
            if (pins?.has(id)) {
                stack.pinnedIds.push(scene.id);
                stack.pinnedOrders.push(scene.painterOrder);
            }
            else {
                stack.appendedIds.push(scene.id);
                stack.appendedOrders.push(scene.painterOrder);
            }
            const better = worstAbove && (inputOrder
                ? inputOrder.get(id) > inputOrder.get(itemKey(worstAbove))
                : comparePriority(item, worstAbove, filter?.sortBy, this.metaOf) < 0);
            if (better)
                stack.outranked++;
            else
                worstAbove = item;
        }
        stack.kept = stack.pinned = stack.pinnedIds.length;
        if (!stack.pinned)
            stack.mode = "ranked";
        stack.appended = stack.appendedIds.length;
        for (const id of this.pins.keys())
            if (!next.has(id))
                stack.dropped++;
        if (next.size || this.pins.size) {
            this.pinKey = key;
            this.rerankRequested = false;
        }
        this.pins = next;
        return { ...built, stack };
    }
    /** Discard the previous stack. The next build uses the current ranking from scratch. */
    rerank() {
        this.pins.clear();
        this.pinKey = "";
        this.rerankRequested = true;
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
    result(fetched, shared, added, delta) {
        return {
            ...delta,
            fetched,
            shared,
            added,
            totalCached: this.itemsById.size,
            stacQueries: this.stacQueries,
            cacheHits: this.cacheHits,
        };
    }
    startSearch(params, cells, level, timeoutMs) {
        const bounds = cellBounds(cells, level);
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
            cells,
            level,
            controller,
            waiters: 0,
            settled: false,
            complete: false,
            promise: Promise.race([response, aborted])
                .then((collection) => {
                if (controller.signal.aborted)
                    throw abortReason(controller.signal);
                this.requestsMade++;
                const returned = collection.features.length;
                const matched = collection.numberMatched ?? collection.context?.matched;
                const hasNext = Array.isArray(collection.links) &&
                    collection.links.some((link) => link && link.rel === "next");
                const complete = !hasNext &&
                    (typeof matched === "number" && Number.isFinite(matched)
                        ? matched <= returned
                        : returned < (req.limit ?? Number.POSITIVE_INFINITY));
                search.complete = complete;
                const region = this.newRegion(bounds, params, complete);
                region.cells = [cells];
                region.level = level;
                return this.cacheItems(collection.features, region);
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
    wait(search, signal) {
        search.waiters++;
        if (!signal)
            return search.promise;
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
                resolve(r);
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
            if (!region.complete || !bboxContains(region.bounds, r.bounds) || !regionCovers(region, r.params)) {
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
    invalidateItem(entry) {
        const invalid = new Set();
        const parts = entry.meta.boundsParts3857;
        for (const region of entry.regions) {
            region.itemIds.delete(itemKey(entry.item));
            if (region.complete && region.cells && region.level !== undefined && parts.length) {
                // Invalidate the original cell(s), including a shared boundary if the
                // item ends exactly on a grid line. Other cells in the POST remain valid.
                for (const bounds of parts) {
                    const contained = cellRect(bounds, region.level, true);
                    const touched = [contained[0] - 1, contained[1] - 1, contained[2] + 1, contained[3] + 1];
                    region.cells = subtractCells(region.cells, touched);
                }
                if (region.cells.length)
                    continue;
            }
            invalid.add(region);
        }
        entry.regions.clear();
        if (!invalid.size)
            return;
        this.fetchedRegions = this.fetchedRegions.filter((region) => !invalid.has(region));
        for (const region of invalid)
            this.detachRegion(region);
    }
    evictItems() {
        for (const [id, entry] of this.itemsById) {
            if (this.itemsById.size <= this.maxItems)
                break;
            this.invalidateItem(entry);
            this.itemsById.delete(id);
            this.evictionCount++;
        }
    }
}
/**
 * True when a complete `region`'s search answers a search with `params`: identical parameters,
 * or a complete (untruncated) search of the same family whose cloud cap is at least as loose.
 */
function regionCovers(region, params) {
    if (!region.complete)
        return false;
    if (region.params.key === params.key)
        return true;
    return region.params.familyKey === params.familyKey && region.params.cloud >= params.cloud;
}
function positiveInteger(value, fallback) {
    return typeof value === "number" && Number.isFinite(value) && value >= 1 ? Math.floor(value) : fallback;
}
