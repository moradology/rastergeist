/**
 * Zero-dependency TypeScript STAC API client, deterministic item filter/deduplicator,
 * and builder for the `mosaic` option of `RastergeistClient.render()` (`js/rastergeist.js`).
 */
export const EARTH_SEARCH_V1_ENDPOINT = "https://earth-search.aws.element84.com/v1/search";
const ORIGIN_SHIFT = 20037508.342789244;
const MAX_MERCATOR_LAT = 85.0511287798066;
const EARTH_RADIUS_KM = 6378.137;
// Scene selection: samples over the viewport, and the smallest share of it worth one more scene.
const VIEW_SAMPLES = 7000;
const VIEW_MIN_GAIN = 0.0006;
const GRID_CELL_SAMPLES = 1024;
const GRID_CELL_MIN_GAIN = 0.02;
const CLOUD_HALF_WEIGHT = 8;
const AGE_HALF_WEIGHT_DAYS = 20;
const EQUIVALENT_GAIN = 0.98;
const VAGUE_NODATA_PERCENT = 20;
// Gap-fill discovery: viewport samples, the uncovered share that justifies the one follow-up,
// the most points it queries, and how long a failed follow-up is left alone before a retry.
const GAP_SAMPLES = 4096;
const GAP_MIN_FRACTION = 0.002;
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
    const bounds3857 = bboxTo3857(item.bbox);
    const geometry = geometryFootprint(item.geometry);
    const nodata = item.properties?.["s2:nodata_pixel_percentage"];
    return {
        bounds3857,
        timestamp: getItemTimestamp(item),
        timeStart: start ?? end,
        timeEnd: end ?? start,
        cloud: getCloudCover(item),
        footprint: geometry ?? (bounds3857 ? [[rectRing(bounds3857)]] : undefined),
        exact: geometry !== undefined,
        vague: !geometry && typeof nodata === "number" && nodata > VAGUE_NODATA_PERCENT,
    };
}
function rectRing(b) {
    return Float64Array.of(b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]);
}
/**
 * A GeoJSON `Polygon`/`MultiPolygon` as EPSG:3857 rings, or undefined when it is absent,
 * malformed, has no area, or crosses the antimeridian unsplit.
 */
function geometryFootprint(geometry) {
    const g = geometry;
    if (!g || !Array.isArray(g.coordinates))
        return undefined;
    const polygons = g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : [];
    const out = [];
    for (const polygon of polygons) {
        if (!Array.isArray(polygon))
            return undefined;
        const rings = [];
        for (const ring of polygon) {
            if (!Array.isArray(ring) || ring.length < 3)
                return undefined;
            const flat = new Float64Array(ring.length * 2);
            const degrees = new Float64Array(ring.length * 2);
            let prevLon;
            for (let i = 0; i < ring.length; i++) {
                // No coercion: `Number(null)` and `Number("")` would invent a vertex at 0.
                const lon = ring[i]?.[0];
                const lat = ring[i]?.[1];
                if (typeof lon !== "number" || typeof lat !== "number")
                    return undefined;
                if (!Number.isFinite(lon) || !Number.isFinite(lat))
                    return undefined;
                if (prevLon !== undefined && Math.abs(lon - prevLon) > 180)
                    return undefined;
                prevLon = lon;
                degrees[2 * i] = lon;
                degrees[2 * i + 1] = lat;
                const [x, y] = lonLatTo3857(lon, lat);
                flat[2 * i] = x;
                flat[2 * i + 1] = y;
            }
            // Area is judged in lon/lat: projecting bends a straight line into a sliver. An
            // exterior ring without area drops its polygon.
            if (!rings.length && !(ringArea(degrees) > 1e-12))
                break;
            rings.push(flat);
        }
        if (rings.length)
            out.push(rings);
    }
    return out.length ? out : undefined;
}
/** Unsigned shoelace area of a flat ring, relative to its first vertex to limit rounding. */
function ringArea(ring) {
    let twice = 0;
    for (let i = 2; i + 3 < ring.length; i += 2) {
        twice +=
            (ring[i] - ring[0]) * (ring[i + 3] - ring[1]) - (ring[i + 2] - ring[0]) * (ring[i + 1] - ring[1]);
    }
    return Math.abs(twice) / 2;
}
function sampleGrid(bounds, cells) {
    const aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1]);
    const side = Math.max(8, Math.min(512, Math.round(Math.sqrt(cells * aspect)) || 8));
    return { bounds, nx: side, ny: Math.max(8, Math.min(512, Math.round(cells / side))) };
}
/** Last rasterization of each footprint, so filter changes over a still viewport reuse it. */
const rasterCache = new WeakMap();
function rasterizeCached(footprint, grid) {
    const key = `${grid.bounds.join()},${grid.nx},${grid.ny}`;
    const hit = rasterCache.get(footprint);
    if (hit?.grid === key)
        return hit.runs;
    const runs = rasterize(footprint, grid, true);
    rasterCache.set(footprint, { grid: key, runs });
    return runs;
}
/**
 * The grid cells whose centers lie inside `footprint` (even-odd per polygon, so holes are
 * excluded), as flat `[start, end)` cell-index runs. With `snap`, a polygon narrower than a
 * cell that falls between centers takes the cell it lies in, so it cannot vanish.
 */
function rasterize(footprint, grid, snap = false) {
    const { bounds, nx, ny } = grid;
    const dx = (bounds[2] - bounds[0]) / nx;
    const dy = (bounds[3] - bounds[1]) / ny;
    const runs = [];
    for (const rings of footprint) {
        const before = runs.length;
        // Walk each edge over just the rows it crosses, collecting every row's crossings.
        const rows = [];
        for (const ring of rings) {
            for (let i = 0, j = ring.length - 2; i < ring.length; j = i, i += 2) {
                const xi = ring[i];
                const yi = ring[i + 1];
                const xj = ring[j];
                const yj = ring[j + 1];
                if (yi === yj)
                    continue;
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
                if (xs[0] > xs[1])
                    xs.reverse();
            }
            else
                xs.sort((a, b) => a - b);
            for (let k = 0; k + 1 < xs.length; k += 2) {
                const from = Math.max(0, Math.ceil((xs[k] - bounds[0]) / dx - 0.5));
                const to = Math.min(nx, Math.ceil((xs[k + 1] - bounds[0]) / dx - 0.5));
                if (from < to)
                    runs.push(row * nx + from, row * nx + to);
            }
        });
        if (!snap || runs.length > before)
            continue;
        const [x0, y0, x1, y1] = ringEnvelope(rings[0]);
        if (x1 - x0 >= dx && y1 - y0 >= dy)
            continue;
        if (x1 <= bounds[0] || x0 >= bounds[2] || y1 <= bounds[1] || y0 >= bounds[3])
            continue;
        const column = Math.floor(((Math.max(x0, bounds[0]) + Math.min(x1, bounds[2])) / 2 - bounds[0]) / dx);
        const row = Math.floor(((Math.max(y0, bounds[1]) + Math.min(y1, bounds[3])) / 2 - bounds[1]) / dy);
        const cell = Math.min(ny - 1, row) * nx + Math.min(nx - 1, column);
        runs.push(cell, cell + 1);
    }
    return runs;
}
function ringEnvelope(ring) {
    const out = [Infinity, Infinity, -Infinity, -Infinity];
    for (let i = 0; i < ring.length; i += 2) {
        out[0] = Math.min(out[0], ring[i]);
        out[1] = Math.min(out[1], ring[i + 1]);
        out[2] = Math.max(out[2], ring[i]);
        out[3] = Math.max(out[3], ring[i + 1]);
    }
    return out;
}
/** Upper bound on the cells `rasterize` can return: those the envelope `b` touches. */
function cellsWithin(b, grid) {
    const { bounds, nx, ny } = grid;
    const dx = (bounds[2] - bounds[0]) / nx;
    const dy = (bounds[3] - bounds[1]) / ny;
    const w = Math.min(nx, Math.ceil((b[2] - bounds[0]) / dx)) - Math.max(0, Math.floor((b[0] - bounds[0]) / dx));
    const h = Math.min(ny, Math.ceil((b[3] - bounds[1]) / dy)) - Math.max(0, Math.floor((b[1] - bounds[1]) / dy));
    return w > 0 && h > 0 ? w * h : 0;
}
function countUncovered(runs, covered) {
    let n = 0;
    for (let r = 0; r < runs.length; r += 2) {
        for (let c = runs[r]; c < runs[r + 1]; c++)
            n += 1 - covered[c];
    }
    return n;
}
function markCovered(runs, covered) {
    for (let r = 0; r < runs.length; r += 2)
        covered.fill(1, runs[r], runs[r + 1]);
}
/**
 * How much a scene's newly covered area is worth, in (0, 1]: clearer scenes under `"cloud"`
 * (with a slight preference for recent ones), more recent ones under `"newest"`. Age is
 * relative to the newest candidate.
 */
function sceneWeight(meta, sortBy, newestMs) {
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
function coverSelect(bestFirst, bounds, sortBy, metaOf, maxScenes, cells, minGainFraction) {
    const grid = sampleGrid(bounds, cells);
    const total = grid.nx * grid.ny;
    const minGain = Math.max(1, Math.round(total * minGainFraction));
    let newestMs = 0;
    for (const item of bestFirst)
        newestMs = Math.max(newestMs, metaOf(item).timestamp ?? 0);
    const candidates = [];
    const cellArea = ((bounds[2] - bounds[0]) / grid.nx) * ((bounds[3] - bounds[1]) / grid.ny);
    bestFirst.forEach((item, rank) => {
        const meta = metaOf(item);
        if (!meta.footprint)
            return;
        // The bbox bounds the geometry; without one, any cell is possible.
        const gain = meta.bounds3857 ? cellsWithin(meta.bounds3857, grid) : total;
        const b = meta.bounds3857;
        const small = b !== undefined && (b[2] - b[0]) * (b[3] - b[1]) < 4 * minGain * cellArea;
        const need = small ? 1 : minGain;
        if (gain < need)
            return;
        const weight = sceneWeight(meta, sortBy, newestMs);
        candidates.push({ rank, footprint: meta.footprint, runs: undefined, weight, need, gain, taken: false });
    });
    const covered = new Uint8Array(total);
    const measure = (c) => {
        if (!c.runs) {
            c.runs = rasterizeCached(c.footprint, grid);
            // A small scene covering fewer cells than the threshold needs only what it has.
            let size = 0;
            for (let r = 0; r < c.runs.length; r += 2)
                size += c.runs[r + 1] - c.runs[r];
            if (c.need < minGain)
                c.need = Math.max(1, Math.min(minGain, size));
        }
        return countUncovered(c.runs, covered);
    };
    // Max-heap on `gain * weight`, then priority.
    const before = (a, b) => a.gain * a.weight - b.gain * b.weight || b.rank - a.rank;
    const heap = [...candidates].sort((a, b) => before(b, a));
    const siftDown = () => {
        let i = 0;
        for (;;) {
            let top = i;
            for (let child = 2 * i + 1; child <= 2 * i + 2 && child < heap.length; child++) {
                if (before(heap[child], heap[top]) > 0)
                    top = child;
            }
            if (top === i)
                return;
            [heap[i], heap[top]] = [heap[top], heap[i]];
            i = top;
        }
    };
    const pop = () => {
        const last = heap.pop();
        if (!heap.length)
            return;
        heap[0] = last;
        siftDown();
    };
    const picks = [];
    while (picks.length < maxScenes && heap.length) {
        let best = heap[0];
        if (best.taken) {
            pop();
            continue;
        }
        const bound = best.gain;
        best.gain = measure(best);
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
            if (c.rank >= best.rank)
                break;
            if (c.taken || c.gain < bound * EQUIVALENT_GAIN)
                continue;
            const gain = measure(c);
            if (gain >= bound * EQUIVALENT_GAIN && gain >= c.need) {
                best = c;
                break;
            }
        }
        best.taken = true;
        markCovered(best.runs, covered);
        picks.push(best);
    }
    // Drop picks whose ground the others cover, lowest priority first.
    picks.sort((a, b) => a.rank - b.rank);
    const depth = new Uint16Array(total);
    for (const { runs } of picks) {
        for (let r = 0; r < runs.length; r += 2) {
            for (let c = runs[r]; c < runs[r + 1]; c++)
                depth[c]++;
        }
    }
    const kept = [];
    for (let i = picks.length - 1; i >= 0; i--) {
        const { rank, need } = picks[i];
        const runs = picks[i].runs;
        let unique = 0;
        for (let r = 0; r < runs.length; r += 2) {
            for (let c = runs[r]; c < runs[r + 1]; c++)
                if (depth[c] === 1)
                    unique++;
        }
        if (unique >= need) {
            kept.push(bestFirst[rank]);
            continue;
        }
        for (let r = 0; r < runs.length; r += 2) {
            for (let c = runs[r]; c < runs[r + 1]; c++)
                depth[c]--;
        }
    }
    return kept.reverse();
}
/**
 * Redundancy removal without a target area: within each `grid:code`, keep only scenes that
 * add footprint. Items without a code are all kept; a group without any footprint keeps its
 * best item. A mostly-nodata item of unknown shape never outranks a fuller one.
 */
function dedupeWithinGridCells(bestFirst, sortBy, metaOf) {
    const groups = new Map();
    const keep = new Set();
    for (const item of bestFirst) {
        const code = item.properties?.["grid:code"];
        if (typeof code !== "string" || !code.trim()) {
            keep.add(item);
            continue;
        }
        const group = groups.get(code);
        if (group)
            group.push(item);
        else
            groups.set(code, [item]);
    }
    for (const group of groups.values()) {
        group.sort((a, b) => Number(metaOf(a).vague) - Number(metaOf(b).vague));
        let union;
        for (const item of group) {
            const b = metaOf(item).bounds3857;
            if (!b)
                continue;
            union = union
                ? [Math.min(union[0], b[0]), Math.min(union[1], b[1]), Math.max(union[2], b[2]), Math.max(union[3], b[3])]
                : b;
        }
        const chosen = group.length > 1 && union
            ? coverSelect(group, union, sortBy, metaOf, group.length, GRID_CELL_SAMPLES, GRID_CELL_MIN_GAIN)
            : [];
        for (const item of chosen.length ? chosen : [group[0]])
            keep.add(item);
    }
    return bestFirst.filter((item) => keep.has(item));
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
function orderStacItems(items, filter, metaOf, excluded) {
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
    const cap = typeof maxScenes === "number" && Number.isFinite(maxScenes)
        ? Math.max(0, Math.floor(maxScenes))
        : Number.POSITIVE_INFINITY;
    const area = filter.coverageBounds3857;
    let selected;
    if (!dedupeByGridCode) {
        selected = bestFirst.slice(0, cap);
    }
    else if (area && area[2] > area[0] && area[3] > area[1]) {
        // One formula env serves every scene, so only one band scaling can cover: the most common
        // one (ties: the higher priority), so a lone odd scene cannot empty the mosaic.
        const scaling = (item) => {
            let out = "";
            for (const key of requiredAssets) {
                const band = item.assets[key]?.["raster:bands"]?.[0];
                out += `${band?.scale ?? 1},${band?.offset ?? 0};`;
            }
            return out;
        };
        const keys = bestFirst.map(scaling);
        const counts = new Map();
        for (const key of keys)
            counts.set(key, (counts.get(key) ?? 0) + 1);
        let reference = "";
        for (const [key, n] of counts)
            if (n > (counts.get(reference) ?? 0))
                reference = key;
        const usable = [];
        bestFirst.forEach((item, i) => {
            if (keys[i] === reference)
                usable.push(item);
            else
                excluded?.push({ id: item.id, reason: "band-scaling" });
        });
        const exact = usable.filter((item) => metaOf(item).exact);
        const keep = new Set(coverSelect(exact, area, sortBy, metaOf, cap, VIEW_SAMPLES, VIEW_MIN_GAIN));
        // A bbox fallback earns a slot only if its bbox reaches ground the exact picks leave bare.
        const grid = sampleGrid(area, VIEW_SAMPLES);
        const covered = new Uint8Array(grid.nx * grid.ny);
        for (const item of keep)
            markCovered(rasterizeCached(metaOf(item).footprint, grid), covered);
        const boxed = usable.filter((item) => {
            const { exact, footprint } = metaOf(item);
            return !exact && (!footprint || countUncovered(rasterizeCached(footprint, grid), covered) > 0);
        });
        for (const item of dedupeWithinGridCells(boxed, sortBy, metaOf))
            keep.add(item);
        selected = usable.filter((item) => keep.has(item)).slice(0, cap);
    }
    else {
        selected = dedupeWithinGridCells(bestFirst, sortBy, metaOf).slice(0, cap);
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
 * scale/offset differ from the reference scaling are excluded rather than mis-scaled (see
 * `BuiltMosaic.excluded`: the most common scaling for a footprint cover, else the top
 * scene's). At most `MAX_MOSAIC_SCENES` scenes are kept (the top-most).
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
    const excluded = [];
    const ordered = opts.filter
        ? orderStacItems(items, {
            ...opts.filter,
            requiredAssets: opts.filter.requiredAssets
                ? Array.from(new Set([...opts.filter.requiredAssets, ...assetKeys]))
                : assetKeys,
        }, metaOf, excluded)
        : [...items];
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
    // Every kept scene shares the top scene's band scaling. After a footprint cover this drops
    // nothing: `orderStacItems` already reduced the items to the most common scaling.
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
 * - Gap-fill discovery: when the first page is truncated and more than 0.2% of the viewport has
 *   no scene with cloud cover <= `gapCloudCover`, one follow-up search queries a `MultiPoint`
 *   sample of just those holes. Its `limit` shrinks with the uncovered share and never exceeds
 *   the room `maxItems` leaves beside the scenes the region relies on (no room: no follow-up).
 *   The padding around the viewport is not gap-filled.
 *   A failed or timed-out follow-up keeps the first page and marks the result `partial`; the
 *   region then covers only its exact parameters, for 30 s, before being searched again.
 * - One discovery per region: concurrent `ensureCoverage` calls whose viewport lies inside an
 *   in-flight search's padded bounds (exactly the same search parameters) share it.
 * - Abort semantics: each caller may abandon its own wait (`signal`); the HTTP request is
 *   aborted only when every waiter has abandoned it, or when `timeoutMs` elapses
 *   (`TimeoutError`), `abort()` or `clear()` is called. Aborted discoveries never enter the cache.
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
    maxGapRequests;
    gapCloudCover;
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
        this.maxGapRequests =
            typeof opts.maxGapRequests === "number" && opts.maxGapRequests >= 0
                ? Math.floor(opts.maxGapRequests)
                : 1;
        this.gapCloudCover =
            typeof opts.gapCloudCover === "number" && Number.isFinite(opts.gapCloudCover)
                ? opts.gapCloudCover
                : undefined;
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
        return this.coveredBy(viewportBounds3857, this.searchParams(query)) !== undefined;
    }
    /** The region answering for the viewport, preferring one whose discovery fully succeeded. */
    coveredBy(viewportBounds3857, params) {
        const regions = this.fetchedRegions;
        const now = Date.now();
        let partial;
        for (let i = regions.length - 1; i >= 0; i--) {
            const region = regions[i];
            if (region.retryAt !== undefined && now >= region.retryAt) {
                regions.splice(i, 1);
                this.detachRegion(region);
                continue;
            }
            if (!bboxContains(region.bounds, viewportBounds3857) || !regionCovers(region, params))
                continue;
            if (region.retryAt !== undefined) {
                partial ??= region;
                continue;
            }
            if (i !== regions.length - 1) {
                regions.splice(i, 1);
                regions.push(region);
            }
            return region;
        }
        return partial;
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
    cacheItems(items, region, metas) {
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
                meta: prev && prev.item === item ? prev.meta : (metas?.get(item) ?? computeItemMeta(item)),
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
        const hit = opts.force ? undefined : this.coveredBy(viewportBounds3857, params);
        if (hit) {
            this.cacheHits++;
            return this.result(false, false, 0, hit.retryAt !== undefined);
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
        const view = [
            Math.max(paddedBounds[0], viewportBounds3857[0]),
            Math.max(paddedBounds[1], viewportBounds3857[1]),
            Math.min(paddedBounds[2], viewportBounds3857[2]),
            Math.min(paddedBounds[3], viewportBounds3857[3]),
        ];
        return this.wait(this.startSearch(params, paddedBounds, view, timeoutMs), opts.signal, false);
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
        const filter = opts.filter && { coverageBounds3857: viewportBounds3857, ...opts.filter };
        return buildMosaicWithMeta(visible, filter ? { ...opts, filter } : opts, this.metaOf);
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
    result(fetched, shared, added, partial) {
        return {
            fetched,
            shared,
            added,
            totalCached: this.itemsById.size,
            stacQueries: this.stacQueries,
            cacheHits: this.cacheHits,
            partial,
        };
    }
    startSearch(params, bounds, view, timeoutMs) {
        const req = { ...params.request, bbox: bounds3857ToBbox4326(bounds) };
        const controller = new AbortController();
        let timer;
        if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
            timer = setTimeout(() => controller.abort(namedError("TimeoutError", `STAC search timed out after ${timeoutMs} ms`)), timeoutMs);
        }
        const search = {
            params,
            bounds,
            controller,
            waiters: 0,
            settled: false,
            promise: this.discover(params, bounds, view, req, controller.signal).finally(() => {
                search.settled = true;
                clearTimeout(timer);
                this.inFlight.delete(search);
            }),
        };
        search.promise.catch(() => undefined);
        this.inFlight.add(search);
        return search;
    }
    /** One counted POST that rejects as soon as `signal` aborts, even if `fetchImpl` ignores it. */
    async request(req, signal) {
        if (signal.aborted)
            throw signal.reason;
        let onAbort = () => { };
        const aborted = new Promise((_, reject) => {
            onAbort = () => reject(signal.reason);
            signal.addEventListener("abort", onAbort, { once: true });
        });
        const response = searchStac(this.endpoint, req, this.fetchImpl, { signal });
        response.catch(() => undefined);
        try {
            const collection = await Promise.race([response, aborted]);
            if (signal.aborted)
                throw signal.reason;
            this.stacQueries++;
            return collection;
        }
        finally {
            signal.removeEventListener("abort", onAbort);
        }
    }
    /**
     * One discovery: the search itself, then one gap-fill search if its page was truncated and
     * holes remain in `view`. Everything is cached at once; an abort caches nothing.
     */
    async discover(params, bounds, view, req, signal) {
        const first = await this.request(req, signal);
        const complete = isComplete(first, req.limit);
        const found = [...first.features];
        let failed = false;
        const reused = [];
        const metas = new Map();
        if (!complete && this.maxGapRequests > 0 && view[2] > view[0] && view[3] > view[1]) {
            const followUp = this.gapRequest(params, view, first.features, reused, metas);
            if (followUp) {
                try {
                    for (const item of (await this.request(followUp, signal)).features)
                        found.push(item);
                }
                catch {
                    if (signal.aborted && !isTimeoutError(signal.reason))
                        throw signal.reason;
                    failed = true;
                }
            }
        }
        // Cached scenes that made the follow-up smaller or unnecessary are part of the claim:
        // evicting one invalidates the region, and one already evicted voids it.
        const claim = reused.every((id) => this.itemsById.has(id));
        const region = claim ? this.newRegion(bounds, params, complete) : undefined;
        if (region) {
            if (failed)
                region.retryAt = Date.now() + GAP_RETRY_MS;
            for (const id of reused) {
                const entry = this.itemsById.get(id);
                region.itemIds.add(id);
                entry.regions.add(region);
                // Most recently used, so making room for this discovery evicts unrelated scenes first.
                this.itemsById.delete(id);
                this.itemsById.set(id, entry);
            }
        }
        return this.result(true, false, this.cacheItems(found, region, metas), failed);
    }
    /**
     * The follow-up search for the parts of `view` that no clear scene covers yet: a `MultiPoint`
     * sample of those holes, older than the scenes already returned. Undefined when there are no
     * holes worth a request or the cache has no room for more. Appends to `reused` the cached
     * scenes it relied on, and records in `metas` what it derived from `first`.
     */
    gapRequest(params, view, first, reused, metas) {
        // No room beside the first page: a follow-up could only evict it.
        if (this.maxItems <= first.length)
            return undefined;
        for (const item of first)
            if (item)
                metas.set(item, computeItemMeta(item));
        // An area needing more scenes than one mosaic can hold is not worth filling in.
        const sizes = Array.from(metas.values()).flatMap((m) => (m.bounds3857 ? [groundAreaKm2(m.bounds3857)] : []));
        const typical = sizes.sort((a, b) => a - b)[sizes.length >> 1];
        if (typical !== undefined && groundAreaKm2(view) > MAX_MOSAIC_SCENES * typical)
            return undefined;
        const grid = sampleGrid(view, GAP_SAMPLES);
        const covered = new Uint8Array(grid.nx * grid.ny);
        // Collections without cloud cover (radar, elevation) are never filtered by it.
        const clouds = Array.from(metas.values())
            .flatMap((m) => (m.cloud === null ? [] : [m.cloud]))
            .sort((a, b) => a - b);
        const optical = clouds.length > 0;
        const target = Math.min(params.cloud, this.gapCloudCover ?? localClearCloud(clouds));
        const interval = params.request.datetime ? parseDatetimeInterval(params.request.datetime) : null;
        const cover = (meta) => {
            if (!meta.footprint || meta.vague || (optical && (meta.cloud === null || meta.cloud > target)))
                return 0;
            const runs = rasterize(meta.footprint, grid);
            const gain = countUncovered(runs, covered);
            if (gain)
                markCovered(runs, covered);
            return gain;
        };
        for (const meta of metas.values())
            cover(meta);
        // Scenes this catalog already holds from the same kind of search.
        for (const [id, entry] of this.itemsById) {
            const meta = entry.meta;
            if (!meta.bounds3857 || !bboxesIntersect(meta.bounds3857, view))
                continue;
            if (![...entry.regions].some((r) => r.params.familyKey === params.familyKey))
                continue;
            if (interval && (meta.timeStart === null || meta.timeEnd < interval[0] || meta.timeStart > interval[1]))
                continue;
            if (cover(meta))
                reused.push(id);
        }
        const holes = [];
        for (let c = 0; c < covered.length; c++)
            if (!covered[c])
                holes.push(c);
        if (holes.length <= covered.length * GAP_MIN_FRACTION)
            return undefined;
        const pageLimit = params.request.limit ?? this.limit;
        const scaled = Math.ceil(pageLimit * Math.pow(holes.length / covered.length, GAP_LIMIT_EXPONENT));
        const limit = Math.min(pageLimit, Math.max(GAP_MIN_LIMIT, scaled), this.maxItems - first.length - reused.length);
        if (limit <= 0)
            return undefined;
        const count = Math.min(holes.length, GAP_MAX_POINTS);
        const coordinates = Array.from({ length: count }, (_, i) => {
            const cell = holes[Math.floor(((i + 0.5) * holes.length) / count)];
            const column = cell % grid.nx;
            const row = (cell - column) / grid.nx;
            return epsg3857ToLonLat(view[0] + ((column + 0.5) * (view[2] - view[0])) / grid.nx, view[1] + ((row + 0.5) * (view[3] - view[1])) / grid.ny);
        });
        const query = optical && Number.isFinite(target)
            ? { ...(params.request.query ?? {}), "eo:cloud_cover": { lte: target } }
            : params.request.query;
        const datetime = olderThan(params.request.datetime, oldestIfDescending(first));
        return {
            ...params.request,
            limit,
            ...(query ? { query } : {}),
            ...(datetime ? { datetime } : {}),
            intersects: { type: "MultiPoint", coordinates },
        };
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
            // A partial region expires, so it never takes over another region's claim.
            if (region.retryAt !== undefined || !bboxContains(region.bounds, r.bounds) || !regionCovers(region, r.params)) {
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
/** True when a search returned every match rather than a page cut off by its `limit`. */
function isComplete(page, limit) {
    const returned = page.features.length;
    const matched = page.numberMatched ?? page.context?.matched;
    return typeof matched === "number" && Number.isFinite(matched)
        ? matched <= returned
        : returned < (limit ?? Number.POSITIVE_INFINITY);
}
/** The cloud cover that counts as clear around here, from a page's ascending `clouds`. */
function localClearCloud(clouds) {
    const quantile = clouds[Math.floor((clouds.length - 1) * GAP_CLOUD_QUANTILE)];
    if (quantile === undefined)
        return GAP_CLOUD_UNKNOWN;
    return Math.min(GAP_CLOUD_MAX, Math.max(GAP_CLOUD_MIN, quantile));
}
/** The oldest timestamp of a newest-first page, or null if the page is not ordered that way. */
function oldestIfDescending(items) {
    let previous = Number.POSITIVE_INFINITY;
    for (const item of items) {
        const ts = item ? getItemTimestamp(item) : null;
        if (ts === null || ts > previous)
            return null;
        previous = ts;
    }
    return Number.isFinite(previous) ? previous : null;
}
/** `datetime` narrowed to end at `before`; unchanged when that cannot be expressed. */
function olderThan(datetime, before) {
    if (before === null)
        return datetime;
    const [start, end] = (datetime ? parseDatetimeInterval(datetime) : null) ?? [
        Number.NEGATIVE_INFINITY,
        Number.POSITIVE_INFINITY,
    ];
    if (before < start || before >= end)
        return datetime;
    const from = Number.isFinite(start) ? new Date(start).toISOString() : "..";
    return `${from}/${new Date(before).toISOString()}`;
}
function groundAreaKm2(b) {
    const lat = epsg3857ToLonLat(0, (b[1] + b[3]) / 2)[1];
    const km = (EARTH_RADIUS_KM / ORIGIN_SHIFT) * Math.PI * Math.cos((lat * Math.PI) / 180);
    return (b[2] - b[0]) * km * (b[3] - b[1]) * km;
}
function positiveInteger(value, fallback) {
    return typeof value === "number" && Number.isFinite(value) && value >= 1 ? Math.floor(value) : fallback;
}
