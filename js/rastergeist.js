// Rastergeist — standalone, zero-dependency embeddable ES module.
//
// Wraps the raw-WASM Web Worker (`host/worker.js`) behind a small event-driven client
// (`RastergeistClient`) and exports pure Web Mercator / camera / URL-hash helpers.
//
// Render submission invariants (see `RastergeistClient`):
// * Dedup key: every render is reduced to its exact worker message minus the volatile fields
//   (`viewportId`, `forceReplay`, `coldReload`), serialized with sorted keys (typed arrays by
//   content; `null` and absent are equal). Style fields and `mesh` are keyed separately so a
//   native `setStyle()` or `setMeshOverlay()` (both applied live by the worker) updates the key
//   in place instead of invalidating it.
// * `requestRender()` and `scheduleRender()` post nothing (status "deduped") when that key equals
//   the last submitted render, whether still streaming or complete, so repeated identical
//   submissions never restart the worker's query or reset partially streamed tiles. `force`,
//   `forceReplay` and `coldReload` bypass it; legacy `render()` always posts (and records the
//   key). The key is dropped whenever the worker's query may no longer match it:
//   `cancel()`, `probe()`, a reverse-wheel `setCamera()`, and worker `error`/`fallback`/
//   failed-context messages.
// * A native restyle enters the key when the worker acknowledges it (`nativeStyled.applied`);
//   until then dedup compares against the key with the unacknowledged restyles overlaid. A
//   restyle refused because the render fell back to patches is re-rendered.
// * A failed `init()` is terminal: queued and scheduled renders are dropped, pending requests
//   reject and the worker is terminated.
// * `cancel({ clear: true })` also blanks the display: the worker aborts the query, draws only
//   the background and posts empty labels until the next render, but keeps resident tiles, so
//   re-rendering the same area is still warm.
// * Camera moves (`setCamera`) are separate "camera" messages: they never submit or dedup.
// * Coalescing: `scheduleRender()` is trailing-edge and latest-wins. Calls made while one is
//   pending restart its timer (or wait for the next animation frame with `{ frame: true }`),
//   replace its options, and share one promise that resolves with the eventual `RenderResult`.
//   It never rejects: a superseding `render()` resolves it with that render's result;
//   `cancelPendingRender()`/`cancel()`/`probe()`/`dispose()` resolve it as "cancelled".

import { DecodeWorkerBridge } from "./host/decode_pool.js";
import { STARTUP_ERROR } from "./host/wasm_startup.js";
import { compileFormula, ExprBuilder, ExprRef } from "./host/expr.js";
import { prefetchPolicy } from "./host/prefetch.js";
import { wheelMotion, wheelSubmitDelay } from "./host/wheel.js";
import { MOSAIC_LIMITS, checkMosaicCounts } from "./stac/mosaic_limits.js";
import { ORIGIN_SHIFT, WORLD, lonLatTo3857, mercator3857ToLonLat } from "./geo/mercator.js";
import {
  createRequestContext, isRequestContext, isRequestDenial, RequestAuthError, RequestContextClosedError, RequestRejectedError,
  REQUEST_KINDS,
} from "./host/request_context.js";
import { hasCredentials, redactUrl } from "./host/redact.js";
import { capabilityFlags, requestedFeatures, selectProfile } from "./host/wasm_profiles.js";

export { compileFormula, ExprBuilder, ExprRef, wheelMotion, wheelSubmitDelay, STARTUP_ERROR };
// Access scopes and source-level redaction (./host/request_context.js, ./host/redact.js).
export {
  createRequestContext, isRequestContext, isRequestDenial, RequestAuthError, RequestContextClosedError, RequestRejectedError,
  REQUEST_KINDS, redactUrl,
};
// Shared Web Mercator math (./geo/mercator.js), re-exported as part of this module's public API.
export { ORIGIN_SHIFT, lonLatTo3857, mercator3857ToLonLat };

// ---------------------------------------------------------------------------------------------
// Web Mercator, ramps & resampling
// ---------------------------------------------------------------------------------------------

export const WORLD_SPAN = WORLD;
const Z0_RESOLUTION = 156543.03392804097;

export const RAMP = Object.freeze({ grayscale: 0, ndvi: 1, viridis: 2, magma: 3, nlcd: 4, worldcover: 5 });
export const RESAMPLE = Object.freeze({ nearest: 0, bilinear: 1 });

const hasOwn = (o, k) => o != null && Object.prototype.hasOwnProperty.call(o, k);

/** Normalize a ramp id (0..5), case-insensitive name from `RAMP`, or a `cmaps` colormap name; throws on invalid input. */
export function normalizeRamp(ramp) {
  if (typeof ramp === "number") {
    if (Number.isInteger(ramp) && ramp >= 0 && ramp <= 5) return ramp;
  } else if (typeof ramp === "string") {
    const key = ramp.trim().toLowerCase();
    if (hasOwn(RAMP, key)) return RAMP[key];
    if (/^[0-5]$/.test(key)) return Number(key);
    if (/^[a-z][a-z0-9_]*$/.test(key)) return key;
  }
  throw new RangeError(`Invalid ramp ${JSON.stringify(ramp)} (expected 0..5, one of ${Object.keys(RAMP).join(", ")}, or a cmaps colormap name)`);
}

/** Normalize a resampling mode (0/1 or "nearest"/"bilinear"); throws on invalid input. */
export function normalizeResample(resample) {
  if (resample === 0 || resample === 1) return resample;
  if (typeof resample === "string") {
    const key = resample.trim().toLowerCase();
    if (hasOwn(RESAMPLE, key)) return RESAMPLE[key];
    if (key === "0" || key === "1") return Number(key);
  }
  throw new RangeError(`Invalid resample ${JSON.stringify(resample)} (expected 0, 1, "nearest" or "bilinear")`);
}

/** True for discrete categorical palettes (NLCD = 4, ESA WorldCover = 5). */
export function isDiscreteRamp(ramp) {
  try {
    const k = normalizeRamp(ramp);
    return k === 4 || k === 5;
  } catch {
    return false;
  }
}

/**
 * Split a True-Color channel list such as `"r, g, b"` or `"clamp(r, 0, 3000), g, b"` at its
 * top-level commas (commas inside parentheses belong to function calls). Exactly three
 * non-empty channel formulas are required; throws `SyntaxError` otherwise.
 */
export function splitChannelFormulas(expr) {
  const src = String(expr ?? "");
  const parts = [];
  let depth = 0, start = 0;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (ch === "(") depth++;
    else if (ch === ")") depth--;
    else if (ch === "," && depth === 0) {
      parts.push(src.slice(start, i).trim());
      start = i + 1;
    }
  }
  parts.push(src.slice(start).trim());
  if (parts.length !== 3 || parts.some((p) => !p)) {
    throw new SyntaxError("RGB expects 3 comma-separated channel expressions (e.g. r, g, b)");
  }
  return parts;
}

/** Validate an RGB display gamma (finite, > 0; 1 = linear). */
function normalizeGamma(gamma) {
  const g = Number(gamma);
  if (typeof gamma === "boolean" || !Number.isFinite(g) || g <= 0) {
    throw new RangeError(`Invalid gamma ${JSON.stringify(gamma)} (expected a finite number > 0)`);
  }
  return g;
}

export function zoomToResolution(zoom) {
  return Z0_RESOLUTION / Math.pow(2, zoom);
}

export function resolutionToZoom(res) {
  return Math.log2(Z0_RESOLUTION / res);
}

export function viewportBounds(cx, cy, res, width, height) {
  const hw = (width * res) / 2;
  const hh = (height * res) / 2;
  return [cx - hw, cy - hh, cx + hw, cy + hh];
}

/** Drag-pan by screen pixels (dx right, dy down). Returns a new camera. */
export function panCamera(cam, dxPx, dyPx) {
  return { cx: cam.cx - dxPx * cam.res, cy: cam.cy + dyPx * cam.res, res: cam.res };
}

/** Zoom by `factor` (res multiplier) keeping the world point under pixel (px, py) fixed. */
export function zoomCameraAt(cam, factor, px, py, width, height, minRes = 2.0, maxRes = 5000.0) {
  const ox = px - width / 2;
  const oy = py - height / 2;
  const worldX = cam.cx + ox * cam.res;
  const worldY = cam.cy - oy * cam.res;
  const res = Math.max(minRes, Math.min(maxRes, cam.res * factor));
  return { cx: worldX - ox * res, cy: worldY + oy * res, res };
}

/**
 * Camera framing EPSG:3857 `bounds` (e.g. a `probe()` footprint) in a `width`×`height` view.
 * `fill` is the fraction of the view the footprint may occupy; `insetLeft` reserves CSS pixels
 * on the left (e.g. a HUD) and centers the footprint in the remaining area.
 */
export function fitCamera(bounds, width, height, opts = {}) {
  const { fill = 0.9, insetLeft = 0, minRes = 2.0, maxRes = 5000.0 } = opts;
  const [x0, y0, x1, y1] = bounds;
  if (![x0, y0, x1, y1, width, height].every(Number.isFinite) || !(x1 > x0) || !(y1 > y0) ||
      !(width > 0) || !(height > 0)) {
    throw new RangeError("fitCamera() needs finite bounds with min < max and a positive view size");
  }
  const left = insetLeft > 0 && insetLeft < width ? insetLeft : 0;
  const res = Math.max(minRes, Math.min(maxRes,
    Math.max((x1 - x0) / ((width - left) * fill), (y1 - y0) / (height * fill))));
  const cy = Math.max(-ORIGIN_SHIFT, Math.min(ORIGIN_SHIFT, (y0 + y1) / 2));
  return { cx: (x0 + x1) / 2 - (left / 2) * res, cy, res };
}

/** Max source URLs (bands) per layer, matching the worker. */
export const MAX_SOURCES = 16;

/**
 * Parse a comma-separated list of http(s) COG URLs (one per band, `b0`, `b1`, …). Relative URLs
 * resolve against `base`. Throws `TypeError` with a user-facing message on invalid input.
 */
export function parseSourceUrls(text, base = undefined) {
  const parts = (Array.isArray(text) ? text : String(text ?? "").split(","))
    .map((u) => String(u).trim()).filter(Boolean);
  if (!parts.length) throw new TypeError("Paste a COG URL (comma-separate one URL per band)");
  if (parts.length > MAX_SOURCES) throw new TypeError(`At most ${MAX_SOURCES} band URLs`);
  return parts.map((part) => {
    let url;
    try { url = base === undefined ? new URL(part) : new URL(part, base); } catch {
      throw new TypeError(`Not a valid URL: ${part}`);
    }
    if (url.protocol !== "https:" && url.protocol !== "http:") throw new TypeError(`Only http(s) URLs: ${part}`);
    return url.href;
  });
}

// ---------------------------------------------------------------------------------------------
// URL hash state
// ---------------------------------------------------------------------------------------------

const SLOW_MODES = ["off", "net1", "net02", "paced", "step"];

/**
 * Parse `#scene=…&mode=…` hash params. Every field is validated; invalid or missing values
 * become `null` (or the documented default for `mode`/`mesh`/`grid`).
 */
export function parseHashState(hashString = "") {
  const raw = String(hashString ?? "");
  const p = new URLSearchParams(raw.startsWith("#") ? raw.slice(1) : raw);
  const num = (k) => {
    if (!p.has(k) || p.get(k).trim() === "") return null;
    const v = Number(p.get(k));
    return Number.isFinite(v) ? v : null;
  };
  const arena = num("arena");
  const slow = p.get("slow");
  let ramp = null;
  if (p.has("ramp")) {
    try { ramp = normalizeRamp(p.get("ramp")); } catch { ramp = null; }
  }
  let resample = null;
  if (p.has("resample")) resample = p.get("resample") === "0" ? 0 : 1;
  let vmin = num("vmin"), vmax = num("vmax");
  if (vmin === null || vmax === null || !(vmin < vmax)) vmin = vmax = null;
  let cog = null;
  if (p.has("cog")) {
    try { cog = parseSourceUrls(p.get("cog")); } catch { cog = null; }
  }
  let camera = null;
  const parts = p.get("camera")?.split(",").map((s) => (s.trim() === "" ? NaN : Number(s)));
  if (parts?.length === 3 && parts.every(Number.isFinite) && parts[2] >= 2 && parts[2] <= 5000) {
    camera = { cx: parts[0], cy: parts[1], res: parts[2] };
  }
  return {
    scene: p.get("scene") || null,
    mode: p.get("mode") === "patches" ? "patches" : "native",
    mesh: p.get("mesh") !== "0",
    slow: SLOW_MODES.includes(slow) ? slow : null,
    grid: p.get("grid") === "1",
    expr: p.has("expr") ? p.get("expr") : null,
    arena: arena !== null && Number.isInteger(arena) && arena > 0 ? arena : null,
    resample,
    ramp,
    vmin,
    vmax,
    camera,
    cog,
  };
}

/**
 * True when `url` must stay out of a share link: it carries credentials (userinfo or a signature
 * parameter) or a protected route of `requests` owns it.
 */
export function isUnshareableUrl(url, requests) {
  try {
    if (hasCredentials(url)) return true;
    return Boolean(requests && typeof requests.isProtected === "function" && requests.isProtected(url));
  } catch {
    return true;
  }
}

/** Base for resolving relative `scene` references (the page URL, or a placeholder origin). */
function sceneBase() {
  const href = globalThis.location?.href;
  try { return new URL(href).href; } catch { return "https://scene.invalid/"; }
}

/**
 * True when a `scene` string must stay out of a share link. Credential detection applies to
 * every string (relative `/a.tif?sig=…` and protocol-relative `//host/a.tif?sig=…` included);
 * URL-shaped relative references are resolved against the page before route protection.
 */
function isUnshareableScene(v, requests) {
  if (/^[a-z][a-z0-9+.-]*:/i.test(v)) return isUnshareableUrl(v, requests);
  if (!/^[./?#]|[/?#@]/.test(v)) return false; // a bare scene name, not a URL
  let resolved;
  try { resolved = new URL(v, sceneBase()).href; } catch { return true; }
  return isUnshareableUrl(resolved, requests);
}

/**
 * Inverse of `parseHashState`; `null`/`undefined` fields are omitted. Signed or protected URLs
 * (see `isUnshareableUrl`; pass `{ requests }` to apply its routes) are never serialized:
 * they are dropped from `cog`, and a `scene` that is such a URL is omitted. Ordinary query
 * parameters of public URLs are kept.
 */
export function formatHashState(state = {}, { requests } = {}) {
  const params = new URLSearchParams();
  const put = (k, v) => {
    if (v === null || v === undefined) return;
    params.set(k, typeof v === "boolean" ? (v ? "1" : "0") : String(v));
  };
  const shareable = (v) => !(typeof v === "string" && isUnshareableScene(v, requests));
  if (shareable(state.scene)) put("scene", state.scene);
  put("mode", state.mode);
  put("mesh", state.mesh);
  put("slow", state.slow);
  put("grid", state.grid);
  put("expr", state.expr);
  put("arena", state.arena);
  put("resample", state.resample);
  put("ramp", state.ramp);
  put("vmin", state.vmin);
  put("vmax", state.vmax);
  const cog = Array.isArray(state.cog) ? state.cog.filter((u) => !isUnshareableUrl(u, requests)) : [];
  if (cog.length) put("cog", cog.join(","));
  const c = state.camera;
  if (Array.isArray(c)) put("camera", c.join(","));
  else if (c) put("camera", [c.cx, c.cy, c.res].join(","));
  return "#" + params.toString();
}

// ---------------------------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------------------------

const EVENTS = ["analysisResult", "replayStarted", "ready", "restored", "quality", "context", "progress", "firstPaint", "done", "fallback", "error", "requestError", "renderError", "labels", "styled", "view", "cancelled", "sketch", "packInstalled", "packError", "statsError", "provisionalStretch"];
const WORKER_EVENT = {
  replayStarted: "replayStarted",
  ready: "ready",
  restored: "restored",
  quality: "quality",
  context: "context",
  progress: "progress",
  // The first frame holding the render's pixels inside the camera (worker-drawn renders).
  firstPaint: "firstPaint",
  done: "done",
  fallback: "fallback",
  error: "error",
  // A frame draw threw; the query and frame loop keep running (non-fatal).
  renderError: "renderError",
  manifestLabels: "labels",
  nativeStyled: "styled",
  nativeView: "view",
  cancelled: "cancelled",
  packInstalled: "packInstalled",
  packError: "packError",
  statsError: "statsError",
  provisionalStretch: "provisionalStretch",
};
// Phases in which the latest render is closed to the worker (see `RastergeistClient._render`):
// cancelled, cleared or never posted.
const RENDER_CLOSED = new Set(["cancelled", "cleared", "queued"]);
// Render-scoped reports a closed render must not surface (nor the `sketch` derived from them).
const RENDER_FENCED = new Set(["replayStarted", "progress", "firstPaint", "done", "provisionalStretch"]);
const RENDER_SCOPED = new Set(["replayStarted", "nativeView", "error", "done", "progress", "firstPaint", "nativeStyled", "mode", "fallback", "provisionalStretch"]);
const RENDER_TYPES = ["nativeTiles3857", "nativeMosaic3857", "pixelGrid2D", "viewport3857", "xyzTile", "run"];
const DISK_CACHE_MODES = ["auto", "opfs", "idb", "off"];
const DEFAULT_DISK_CACHE_BYTES = 256 * 1024 * 1024;
function normalizeDiskCache(mode) {
  if (mode === undefined || mode === null) return "off";
  if (typeof mode === "string" && DISK_CACHE_MODES.includes(mode)) return mode;
  throw new RangeError(`Invalid diskCache ${JSON.stringify(mode)} (expected one of ${DISK_CACHE_MODES.join(", ")})`);
}
function normalizeDiskCacheBytes(bytes) {
  if (bytes === undefined || bytes === null) return DEFAULT_DISK_CACHE_BYTES;
  if (typeof bytes !== "number" || !Number.isInteger(bytes) || bytes < 1) {
    throw new RangeError(`Invalid diskCacheBytes ${JSON.stringify(bytes)} (expected a positive integer >= 1)`);
  }
  return bytes;
}

/** Max painter scenes per mosaic, matching `rg_submit_native_mosaic_3857`. */
export const MAX_MOSAIC_SCENES = 1024;

/**
 * Validate `mosaic` scenes (bottom first). Each scene is a URL string, `{ url, band?, bounds3857? }`
 * or `{ inputs: [{ url, band?, revision? }], bounds3857? }`. Returns worker scene records.
 */
export function normalizeMosaic(mosaic, limit = MAX_MOSAIC_SCENES) {
  limit = Math.min(limit, MOSAIC_LIMITS.maxScenes); // a custom limit can only lower the ceiling
  if (!Array.isArray(mosaic) || mosaic.length === 0 || mosaic.length > limit) {
    throw new TypeError(`\`mosaic\` must list 1..${limit} scenes (bottom first)`);
  }
  const scenes = mosaic.map((scene, i) => {
    if (typeof scene === "string") scene = { url: scene };
    const inputs = scene?.inputs ?? (scene?.url !== undefined ? [scene] : null);
    if (!Array.isArray(inputs) || !inputs.length || inputs.length > MAX_SOURCES ||
        inputs.some((input) => typeof input?.url !== "string" || !input.url)) {
      throw new TypeError(`Mosaic scene ${i} needs a \`url\` or 1..${MAX_SOURCES} \`inputs\` with \`url\``);
    }
    const out = { inputs: inputs.map(({ url, band, revision, scale, addOffset, prefetch, cache, sourceKind, selection, branch, tag, snapshot }) => ({
      ...(sourceKind ? {
        sourceKind,
        ...(selection !== undefined ? { selection } : {}),
        ...(branch !== undefined ? { branch } : {}),
        ...(tag !== undefined ? { tag } : {}),
        ...(snapshot !== undefined ? { snapshot } : {}),
      } : {}),
      ...(prefetch === false || scene.prefetch === false ? { prefetch: false } : {}),
      ...(cache === "off" || scene.cache === "off" ? { cache: "off" } : {}),
      ...(scale === undefined ? {} : {scale}), ...(addOffset === undefined ? {} : {addOffset}),
      url, ...(band !== undefined ? { band } : {}), ...(revision !== undefined ? { revision } : {}),
    })) };
    if (scene.id != null) out.id = scene.id;
    if (scene.datetime != null) out.datetime = scene.datetime;
    const b = scene.bounds3857;
    if (b !== undefined && b !== null) {
      if (!Array.isArray(b) || b.length !== 4 || !b.every(Number.isFinite) || !(b[0] < b[2] && b[1] < b[3])) {
        throw new TypeError(`Mosaic scene ${i} bounds3857 must be [minX, minY, maxX, maxY]`);
      }
      out.bounds3857 = [...b];
    }
    return out;
  });
  // Explicit stacks are never truncated: the aggregate binding count is rejected up front.
  try { checkMosaicCounts(scenes.map((sc) => sc.inputs.length), MOSAIC_LIMITS, limit); }
  catch (e) { throw new RangeError(`\`mosaic\`: ${e.message}`); }
  return scenes;
}
/** Planner operation and optional compiled per-pixel comparison key. */
export function compositeOptions(spec, env = {}) {
  const kinds = ["first-valid", "min", "max", "mean", "count"];
  const op = kinds.indexOf(spec ?? "first-valid");
  if (op >= 0) return {op};
  if (spec === "median") return {op:6};
  if (spec?.op === "percentile") {
    if (!Number.isFinite(spec.q) || spec.q < 0 || spec.q > 1) {
      throw new RangeError("Percentile q must be a finite number in [0, 1]");
    }
    return {op:7, q:Math.fround(spec.q)};
  }
  if (spec?.op === "best" && typeof spec.key === "string") {
    return { op:5, keyIr:compileFormula(spec.key, spec.env ?? env), maximize:spec.maximize ?? true };
  }
  throw new RangeError("Unknown composite operator");
}

export function seriesRequest(x,y,opts,irBytes) {
  if (!Number.isFinite(x) || !Number.isFinite(y)) throw new RangeError("Expected finite EPSG:3857 coordinates");
  const level = opts.level ?? "render";
  if (level !== "finest" && level !== "render" && !(Number.isInteger(level) && level >= 0 && level <= 65535)) {
    throw new RangeError("Expected render, finest, or an IFD index");
  }
  return {type:"inspectSeries",x,y,level: level === "render" ? 0xffffffff : level === "finest" ? 0xfffffffe : level,
    fetch:opts.fetch !== false, ...(opts.scenes ? {scenes:normalizeMosaic(opts.scenes,1024)} : {}),
    irBytes:irBytes ?? compileFormula("b0",{b0:0})};
}
// Worker scheduler knobs (`sliceMs`, `paceWatchdogMs`, `fetchTimeouts`) pass through too; see
// docs/responsiveness.md.
const PASSTHROUGH = ["inputs", "paletteBytes", "dpr", "gpuBytes", "sourceRevision", "ifd", "x0", "y0", "z", "tx", "ty",
  "tmsFlip", "noStore", "throttleMbps", "sliceMs", "paceWatchdogMs", "fetchTimeouts"];
const STYLE_KEYS = ["ramp", "rampKind", "vmin", "vmax", "resample", "paletteBytes", "discrete", "gamma"];
// Style fields of a worker render message (keyed separately from the rest for dedup).
const STYLE_MSG_KEYS = ["rampKind", "vmin", "vmax", "resample", "paletteBytes", "discrete", "gamma"];
// Message fields that never affect what is drawn, so they are excluded from the dedup key.
const VOLATILE_MSG_KEYS = ["viewportId", "forceReplay", "coldReload"];
// `mesh` is keyed on its own: `setMeshOverlay()` toggles it live without re-rendering.
const BASE_SKIP = new Set([...STYLE_MSG_KEYS, ...VOLATILE_MSG_KEYS, "mesh"]);

/** Exact, order-independent serialization of a render message value (cheap: no hashing). */
function keyOf(v) {
  if (v === null || v === undefined) return "n";
  switch (typeof v) {
    case "number": return Object.is(v, -0) ? "0" : String(v);
    case "string": return JSON.stringify(v);
    case "boolean": return v ? "t" : "f";
    case "object": break;
    default: return typeof v + ":" + String(v);
  }
  if (ArrayBuffer.isView(v)) {
    const bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
    let s = "<" + v.constructor.name + ":";
    for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    return s + ">";
  }
  if (Array.isArray(v)) {
    let s = "[";
    for (let i = 0; i < v.length; i++) s += (i ? "," : "") + keyOf(v[i]);
    return s + "]";
  }
  return objectKey(v, null);
}

function objectKey(obj, skip) {
  const keys = Object.keys(obj).filter((k) => obj[k] !== undefined && obj[k] !== null && !skip?.has(k)).sort();
  let s = "{";
  for (let i = 0; i < keys.length; i++) s += (i ? "," : "") + JSON.stringify(keys[i]) + ":" + keyOf(obj[keys[i]]);
  return s + "}";
}

function clonePaletteBytes(bytes) {
  if (bytes == null) return bytes;
  if (ArrayBuffer.isView(bytes) || Array.isArray(bytes)) return Uint8Array.from(bytes);
  return bytes;
}

function pickStyle(msg) {
  const out = {};
  for (const k of STYLE_MSG_KEYS) {
    if (msg[k] !== undefined) out[k] = k === "paletteBytes" ? clonePaletteBytes(msg[k]) : msg[k];
  }
  return out;
}

/** Dedup key of a worker render message: `{ base, style, styleObj, mesh }`. */
function renderKey(msg) {
  const styleObj = pickStyle(msg);
  return { base: objectKey(msg, BASE_SKIP), styleObj, style: objectKey(styleObj, null), mesh: Boolean(msg.mesh) };
}

function sameKey(a, b) {
  return a.base === b.base && a.style === b.style && a.mesh === b.mesh;
}

/** `key` after the worker merges a posted `nativeStyle` into its query. */
function restyledKey(key, posted) {
  const styleObj = { ...key.styleObj, ...posted };
  if (hasOwn(posted, "paletteBytes")) styleObj.paletteBytes = clonePaletteBytes(posted.paletteBytes);
  if (hasOwn(posted, "rampKind") && !hasOwn(posted, "paletteBytes")) styleObj.paletteBytes = null;
  if (hasOwn(posted, "rampKind") && !hasOwn(posted, "discrete")) styleObj.discrete = null;
  return { ...key, styleObj, style: objectKey(styleObj, null) };
}

/** Next-animation-frame scheduler (falls back to a ~60 Hz timer); returns a canceller. */
function onNextFrame(fn) {
  if (typeof globalThis.requestAnimationFrame === "function") {
    const id = globalThis.requestAnimationFrame(fn);
    return () => globalThis.cancelAnimationFrame?.(id);
  }
  const id = setTimeout(fn, 16);
  return () => clearTimeout(id);
}
// RGB stretch parameters are baked into the RGBA8 strips on the CPU, so changing them re-renders.
const RGB_STRETCH_KEYS = ["vmin", "vmax", "gamma"];

/** True when render options select the 3-band True-Color path. */
function isRgbOpts(opts) {
  return Boolean(opts) && ((opts.rgb !== undefined && opts.rgb !== null && opts.rgb !== false) ||
    (opts.rgbIrBytes !== undefined && opts.rgbIrBytes !== null));
}

/** Compile `rgb` (3 formulas or one comma-separated string) or validate `rgbIrBytes`. */
function compileRgb(opts) {
  if (opts.rgbIrBytes !== undefined && opts.rgbIrBytes !== null) {
    const ir = opts.rgbIrBytes;
    if (!Array.isArray(ir) || ir.length !== 3 || !ir.every((b) => b instanceof Uint8Array && b.byteLength > 0)) {
      throw new TypeError("`rgbIrBytes` must be an array of 3 non-empty Uint8Arrays");
    }
    return ir;
  }
  let channels = opts.rgb;
  if (channels === true) channels = opts.formula;
  if (typeof channels === "string") channels = splitChannelFormulas(channels);
  if (!Array.isArray(channels) || channels.length !== 3) {
    throw new TypeError("`rgb` must be 3 channel formulas, a comma-separated string, or `true` with `formula`");
  }
  return channels.map((f) => compileFormula(String(f), opts.env ?? {}));
}

/** Normalize a partial style object. Output uses `rampKind` (never `ramp`). */
function normalizeStyle(style) {
  const out = {};
  const rampIn = hasOwn(style, "ramp") ? style.ramp : style.rampKind;
  const hasRamp = rampIn !== undefined && rampIn !== null;
  if (hasRamp) out.rampKind = normalizeRamp(rampIn);
  if (style.vmin !== undefined) out.vmin = style.vmin;
  if (style.vmax !== undefined) out.vmax = style.vmax;
  if (style.resample !== undefined && style.resample !== null) out.resample = normalizeResample(style.resample);
  if (style.paletteBytes !== undefined) out.paletteBytes = style.paletteBytes;
  if (style.discrete !== undefined && style.discrete !== null) out.discrete = Boolean(style.discrete);
  else if (hasRamp) out.discrete = isDiscreteRamp(out.rampKind);
  if (style.gamma !== undefined && style.gamma !== null) out.gamma = normalizeGamma(style.gamma);
  return out;
}

/**
 * Merge a normalized style patch over a base style (a new ramp drops a stale custom palette).
 * Discrete palettes force nearest resampling, except for RGB where ramps do not apply.
 */
function mergeStyle(base, patch, rgb = false) {
  const merged = { ...base, ...patch };
  if (hasOwn(patch, "rampKind") && !hasOwn(patch, "paletteBytes")) delete merged.paletteBytes;
  if (merged.discrete && !rgb) merged.resample = 0;
  return merged;
}

/** Merge the worker's GPU texel and engine readouts into one inspection result. */
function normalizeInspection(m) {
  const gpu = m.gpu ?? null, exact = m.exact ?? null;
  if (!gpu && !exact) return null;
  const primary = gpu ?? exact;
  return {
    x: m.x,
    y: m.y,
    source: gpu ? "gpu" : "engine",
    kind: gpu ? (gpu.rgb ? "rgb" : "scalar") : exact.kind,
    valid: primary.valid,
    value: primary.valid ? primary.value : NaN,
    rgb: primary.rgb ?? null,
    rgba: primary.rgba ?? null,
    ifd: primary.ifd,
    srcX: exact?.srcX ?? null,
    srcY: exact?.srcY ?? null,
    raw: exact?.raw ?? null,
    tile: gpu ? { tx: gpu.tx, ty: gpu.ty, col: gpu.col, row: gpu.row } : null,
    // A derived layer gets its winning scene from the engine. Provisional tiles belong to the previous view.
    scene: gpu?.scene ?? (gpu?.fallback ? null : exact?.scene ?? null),
    gpu,
    exact,
  };
}

function normalizeProbe(m) {
  const footprints = m.bounds.map((b) => b && { bounds: [b[0], b[1], b[2], b[3]], width: b[4], height: b[5] });
  return {
    sources: m.sources,
    footprints,
    bounds: footprints[0]?.bounds ?? null,
    bytesMeta: m.bytesMeta,
    httpGets: m.httpGets,
  };
}

/** A canvas that cannot be handed to the worker (detached, already has a context, not transferable). */
function canvasTransferError(cause) {
  const err = new Error(`init(canvas) could not transfer the canvas to the worker: ${cause?.message ?? cause}`, { cause });
  err.name = "StartupError";
  err.code = STARTUP_ERROR.CANVAS_TRANSFER;
  return err;
}

// Client lifecycle: state -> states it may move to. A failed `init()` can only be disposed.
const CLIENT_TRANSITIONS = {
  uninit: ["initializing", "disposed"],
  initializing: ["ready", "failed", "disposed"],
  ready: ["disposed"],
  failed: ["disposed"],
  disposed: [],
};

export class RastergeistClient {
  /**
   * Planner worker. The default branch must stay a literal `new Worker(new URL(...), { type: "module" })`:
   * Vite, Webpack 5 and Turbopack only bundle workers written exactly that way.
   */
  _spawnWorker() {
    if (this._workerFactory) {
      // Factories still receive a URL. The base is wrapped in String() so bundlers do not
      // treat this as a second, unbundled asset reference to the worker.
      return this._workerFactory(this._workerUrl ?? new URL("./host/worker.js", String(import.meta.url)));
    }
    if (this._workerUrl) return new Worker(this._workerUrl, { type: "module" });
    return new Worker(new URL("./host/worker.js", import.meta.url), { type: "module" });
  }

  constructor(options = {}) {
    // Overrides are kept as given; the default planner is spawned by a static
    // `new Worker(new URL(...))` in _spawnWorker() so bundlers can emit it (#259).
    this._workerUrl = options.workerUrl ?? null;
    this._decodeBridge = new DecodeWorkerBridge(options);
    this._workerFactory = options.workerFactory ?? null;
    this._testHooks = Boolean(options.testHooks);
    // Single views and mosaics default to the GPU page pool (Manifest v4) on verified
    // devices. Pass false to fall back to screen patches, or { pageSize,
    // maxArrayTextureLayers, maxTextureSize } to override pool sizing.
    this._pagedNative = options.pagedNative ?? true;
    this._gpuExpr = options.gpuExpr ?? true;
    this._debounceMs = options.debounceMs ?? 80;
    this._dedupe = options.dedupe !== false;
    this._worker = null;
    this._prefetch = options.prefetch ?? "off";
    prefetchPolicy(this._prefetch);
    this._diskCache = normalizeDiskCache(options.diskCache);
    this._diskCacheBytes = normalizeDiskCacheBytes(options.diskCacheBytes);
    // The access scope (`createRequestContext`). Closing it disposes this client: queued and
    // scheduled renders and the dedup key are dropped, every waiter rejects, late worker
    // replies are ignored and the worker tree (with its GPU bands) is retired.
    this._requests = null;
    this._requestsOff = null;
    this._broker = null;
    this._workerGen = 0;
    this._scopeClosed = false;
    if (options.requests !== undefined && options.requests !== null) {
      if (!isRequestContext(options.requests)) throw new TypeError("`requests` must come from createRequestContext()");
      options.requests.assertOpen();
      this._requests = options.requests;
    }
    // Lifecycle (`CLIENT_TRANSITIONS`); written only by `_transition()`.
    this._state = "uninit";
    this._mode = "native";
    this._renderer = null;
    this._contextState = null;
    this._listeners = new Map();
    // Pending coalesced render: { task, force, stylePatch, cancelTimer, promise, resolve }.
    // `stylePatch` accumulates only the style keys changed by native setStyle() calls while it waits.
    this._pending = null;
    // Dedup key of the last submitted render (see the module header), or null.
    this._lastKey = null;
    // Posted `nativeStyle` messages awaiting their ack: { seq, posted, renderId }.
    this._restyles = [];
    // The init failure; kept through `dispose()` so `failed` stays true.
    this._failure = null;
    this._initWaiter = null;
    this._pixelWaiters = [];
    this._queued = null;
    this.lastRenderOpts = null;
    this._seriesIr = null;
    this._supportsZonalStats = false;
    this._supportsContours = false;
    this._supportsStencils = false;
    this._supportsPixelGrid = false;
    this._supportsKerchunk = false;
    this._supportsIcechunk = false;
    this._profile = null;
    this._features = Object.freeze([]);
    this.lastStyle = {};
    // The latest render, as one record (replaced on every submit; see `_beginRender`):
    //   id       its `viewportId`; render-scoped worker messages of any other id are dropped
    //   phase    "queued"     waiting for `ready`, not posted yet
    //            "live"       posted; its progress, first paint, analytics and `done` are surfaced
    //            "done"       completed (a worker replay of it reports again)
    //            "cancelled"  `cancel()`: everything the worker still reports for it is dropped
    //            "cleared"    `cancel({ clear: true })`: cancelled, and its sketch is gone
    //            "failed"     the worker reported an error for it
    //   mode     the mode it actually runs in ("patches" after any fallback, whatever its scope)
    //   painted  its first paint was reported (one per render)
    // Before the first submit, id 0 stands in as "live": nothing has been cancelled, so a
    // worker message that names no render (a host driving the worker directly) passes through.
    this._render = { id: 0, phase: "live", mode: null, painted: false };
    this._sketch = null;
    this._requestSeq = 0;
    this._inspectWaiters = new Map();
    this._probeWaiters = new Map();
    this._diskCacheWaiters = new Map();
    if (this._requests) this._requestsOff = this._requests.onClose(() => this._closeScope());
  }

  /** The bound access scope (`createRequestContext`), or null. */
  get requests() { return this._requests; }

  /** The bound access scope closed: fence the worker tree, then dispose. */
  _closeScope() {
    if (this._scopeClosed) return;
    this._scopeClosed = true;
    if (this._worker && this._requests) {
      try { this._worker.postMessage({ type: "closeScope", scopeId: this._requests.scopeId }); } catch {}
    }
    if (!this.disposed) this._transition("disposed");
  }

  get ready() { return this._state === "ready"; }
  get disposed() { return this._state === "disposed"; }
  /** True once `init()` has failed; the client then only accepts `dispose()`. */
  get failed() { return this._failure !== null; }
  /** Mode of the latest render ("patches" once it fell back), else the mode the next one starts in. */
  get mode() { return this._render.mode ?? this._mode; }
  get renderer() { return this._renderer; }
  /** ID of the latest submitted render; echoed as `viewportId` on its `done`/`styled`/`sketch`. */
  get renderId() { return this._render.id; }
  /** Viewport sketch of the latest completed native render, re-binned on each restyle. */
  get sketch() { return this._sketch; }
  /** True when the last render used the 3-band True-Color (RGB) path. */
  get rgb() { return isRgbOpts(this.lastRenderOpts); }
  /** Latest worker WebGL context state ("active", "lost", "restoring", "failed"), or null before any report. */
  get contextState() { return this._contextState; }
  /** Whether the initialized worker supports polygon statistics. */
  get supportsContours() { return this._supportsContours; }
  get supportsZonalStats() { return this._supportsZonalStats; }
  get supportsStencils() { return this._supportsStencils; }
  /** Whether the initialized worker supports PixelGrid2D rendering and inspection. */
  get supportsPixelGrid() { return this._supportsPixelGrid; }
  /** Whether the initialized worker reads Kerchunk v1 virtual Zarr sources. */
  get supportsKerchunk() { return this._supportsKerchunk; }
  /** Whether the initialized worker reads Icechunk virtual Zarr repositories. */
  get supportsIcechunk() { return this._supportsIcechunk; }
  /** Name of the loaded WASM profile ("display", "analysis", "full"), or null before `ready`. */
  get profile() { return this._profile; }
  /** Opt-in WASM features compiled into the loaded module (empty before `ready`). */
  get features() { return this._features; }
  /** True while a `scheduleRender()` is waiting to fire. */
  get renderPending() { return this._pending !== null; }

  /**
   * The only writer of the lifecycle state; throws on an illegal move. `arg` is the init waiter
   * (initializing) or the error (failed). Settles the init waiter on `ready`; the terminal states
   * drop queued and scheduled renders, reject every waiter and terminate the worker.
   */
  _transition(next, arg) {
    const prev = this._state;
    if (!CLIENT_TRANSITIONS[prev].includes(next)) {
      throw new Error(`RastergeistClient: illegal state transition ${prev} -> ${next}`);
    }
    this._state = next;
    if (next === "initializing") {
      this._initWaiter = arg;
    } else if (next === "ready") {
      const w = this._initWaiter;
      this._initWaiter = null;
      w?.resolve({ renderer: this._renderer });
    } else {
      let err = arg;
      if (next === "failed") this._failure = err;
      else err = this._scopeClosed ? new RequestContextClosedError() : new Error("RastergeistClient disposed");
      this._queued = null;
      this._lastKey = null;
      this._takePending()?.resolve(next === "failed"
        ? { status: "error", renderId: this._render.id, error: err }
        : { status: "disposed", renderId: this._render.id });
      this._rejectAll(err);
      if (next === "disposed") this._listeners.clear();
      this._terminate();
    }
  }

  init(canvas, opts = {}) {
    if (this._requests?.closed) return Promise.reject(new RequestContextClosedError());
    if (this.disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (this._failure) return Promise.reject(this._failure);
    if (this._state !== "uninit") return Promise.reject(new Error("RastergeistClient is already initialized"));
    let diskCache = this._diskCache;
    let diskCacheBytes = this._diskCacheBytes;
    try {
      if (opts.diskCache !== undefined) diskCache = normalizeDiskCache(opts.diskCache);
      if (opts.diskCacheBytes !== undefined) diskCacheBytes = normalizeDiskCacheBytes(opts.diskCacheBytes);
    } catch (e) {
      return Promise.reject(e);
    }
    // Unknown or unsatisfiable features reject here, before the canvas is transferred.
    let features, expected;
    try {
      features = requestedFeatures(opts);
      expected = selectProfile(opts);
    } catch (e) {
      return Promise.reject(e);
    }
    let offscreen = canvas;
    if (!canvas || typeof canvas !== "object") {
      return Promise.reject(new TypeError("init(canvas) requires an HTMLCanvasElement or OffscreenCanvas"));
    }
    // Spawn first: a worker that fails to start must not leave the canvas detached.
    let worker;
    try {
      worker = this._spawnWorker();
    } catch (e) {
      return Promise.reject(e);
    }
    try {
      if (typeof canvas.transferControlToOffscreen === "function") {
        try {
          offscreen = canvas.transferControlToOffscreen();
        } catch (e) {
          // Already transferred, or a canvas that already has a rendering context.
          throw canvasTransferError(e);
        }
      }
      if (!offscreen || typeof offscreen !== "object") {
        throw new TypeError("init(canvas) requires an HTMLCanvasElement or OffscreenCanvas");
      }
    } catch (e) {
      try { worker.terminate?.(); } catch { /* already gone */ }
      return Promise.reject(e);
    }
    this._worker = worker;
    this._diskCache = diskCache;
    this._diskCacheBytes = diskCacheBytes;
    const testHooks = opts.testHooks ?? this._testHooks;
    this._testHooks = Boolean(testHooks);
    let waiter;
    const promise = new Promise((resolve, reject) => { waiter = { resolve, reject }; });
    this._worker.onmessage = (ev) => this._onMessage(ev.data);
    this._worker.onerror = (e) => this._onWorkerError(e);
    this._expectedProfile = expected;
    this._transition("initializing", waiter);
    if (opts.pagedNative !== undefined) this._pagedNative = opts.pagedNative;
    const init = {
      type: "init",
      canvas: offscreen,
      testHooks: this._testHooks,
      diskCache: this._diskCache,
      diskCacheBytes: this._diskCacheBytes,
    };
    const transfer = [offscreen];
    if (this._requests) {
      init.scope = this._requests.wire();
      // Request hooks run on this thread; the worker tree reaches them through this port.
      this._broker?.close();
      this._broker = this._requests.openBroker({ workerGen: ++this._workerGen });
      init.workerGen = this._workerGen;
      init.requestPort = this._broker.port;
      transfer.push(this._broker.port);
    }
    Object.assign(init,this._decodeBridge.options);
    if (opts.analysis) init.analysis = true;
    if (features.length) init.features = features;
    if (opts.singleViewport) init.singleViewport = true;
    init.pagedNative = this._pagedNative;
    if (opts.gpuExpr !== undefined) this._gpuExpr = opts.gpuExpr;
    if (!this._gpuExpr) init.gpuExpr = false;
    if (globalThis.document) {
      init.deviceProfile = { coarse: globalThis.matchMedia?.("(pointer: coarse)").matches,
        hardwareConcurrency: navigator.hardwareConcurrency, mobile: navigator.userAgentData?.mobile, deviceMemory: navigator.deviceMemory };
      if (opts.largeDesktopMosaic) init.deviceProfile.largeDesktopMosaic = true;
      this._visibility = () => this._post({ type: "visibility", hidden: document.hidden });
      document.addEventListener("visibilitychange", this._visibility);
    }
    try {
      this._worker.postMessage(init, transfer);
    } catch (e) {
      // A nontransferable canvas (DataCloneError) never reaches the worker: no `ready` or
      // `error` can follow, so fail now. The terminal transition rejects the init waiter,
      // removes the listeners added above and terminates the worker.
      this._transition("failed", canvasTransferError(e));
      return promise;
    }
    this._connection = globalThis.navigator?.connection;
    this._sendPrefetchPolicy = () => this._post({
      type: "prefetchPolicy", ...prefetchPolicy(this._prefetch, this._connection),
    });
    this._connection?.addEventListener?.("change", this._sendPrefetchPolicy);
    if (this._prefetch === "auto") this._sendPrefetchPolicy();
    if (globalThis.document?.hidden) this._visibility();
    return promise;
  }

  on(event, handler) {
    if (!EVENTS.includes(event)) throw new RangeError(`Unknown event "${event}"`);
    if (typeof handler !== "function") throw new TypeError("handler must be a function");
    if (!this._listeners.has(event)) this._listeners.set(event, new Set());
    this._listeners.get(event).add(handler);
    return () => this.off(event, handler);
  }

  off(event, handler) {
    this._listeners.get(event)?.delete(handler);
  }

  _emit(event, ...args) {
    const set = this._listeners.get(event);
    if (!set) return;
    for (const fn of [...set]) {
      try {
        fn(...args);
      } catch (e) {
        // Listener faults must not break the worker message pump.
        setTimeout(() => { throw e; }, 0);
      }
    }
  }

  /**
   * Install an explicitly configured page before submitting its scenes. `originatingScope`
   * (`{ scopeId }`, passed by `HeaderPackClient`) names the access scope the page was read
   * under; a page read under another scope is rejected and never posted.
   */
  installHeaderPack(bytes, trust = "verified", originatingScope) {
    const own = this._requests ? this._requests.scopeId : null;
    const origin = originatingScope?.scopeId ?? null;
    if (originatingScope !== undefined && origin !== own) {
      throw new Error("Header pack belongs to another access scope");
    }
    const scopeId = origin ?? own;
    return this._post({ type: "installHeaderPack", bytes, trust, ...(scopeId != null ? { scopeId } : {}) });
  }

  attachBlockStats(source, bytes, revision) {
    return this._post({ type: "attachBlockStats", source, bytes, revision });
  }

  _readyMismatch(m) {
    const e = this._expectedProfile;
    // A default request needs no optional capability, so a worker that predates profiles
    // (reports none) is acceptable; any profile it does report must still be `display`.
    if (!e || (e.features.length === 0 && m.profile == null)) return null;
    if (m.profile !== e.name) return `profile ${JSON.stringify(m.profile ?? null)}, expected "${e.name}"`;
    const feats = Array.isArray(m.features) ? m.features : null;
    if (!feats || feats.length !== e.features.length || !e.features.every((f, i) => feats[i] === f)) {
      return `features [${feats ?? ""}], expected [${e.features}]`;
    }
    const want = capabilityFlags(e.masks), got = m.capabilities ?? {};
    for (const k of Object.keys(want)) {
      if ((got[k] === true) !== want[k]) return `capability ${k} ${got[k]}, expected ${want[k]}`;
    }
    return null;
  }

  _post(msg, transfer) {
    if (this.disposed || !this._worker || this._requests?.closed) return false;
    if (transfer) this._worker.postMessage(msg, transfer);
    else this._worker.postMessage(msg);
    return true;
  }

  _onMessage(m) {
    if (this.disposed || !m || typeof m !== "object") return;
    if (this._decodeBridge.handle(m,this._worker)) return;
    if (m.type === "ready") {
      // An older worker that ignored `features` reports no profile; reject it rather than run
      // with fewer capabilities than were requested.
      const mismatch = this._readyMismatch(m);
      if (mismatch) {
        const err = new Error(`Worker ready does not satisfy the requested WASM profile: ${mismatch}`);
        if (this._state === "initializing") this._transition("failed", err);
        return;
      }
      this._supportsZonalStats = m.capabilities?.zonalStats === true;
      this._supportsContours = m.capabilities?.contours === true;
      this._supportsStencils = m.capabilities?.stencils === true;
      this._supportsPixelGrid = m.capabilities?.pixelGrid === true;
      this._supportsKerchunk = m.capabilities?.kerchunk === true;
      this._supportsIcechunk = m.capabilities?.icechunk === true;
      this._profile = typeof m.profile === "string" ? m.profile : null;
      this._features = Object.freeze(Array.isArray(m.features) ? [...m.features] : []);
      this._renderer = m.renderer ?? null;
      if (this._state === "initializing") this._transition("ready");
      // The queued pre-ready render goes out first so a `ready` listener's setStyle()/render()
      // is ordered after it (init -> render -> nativeStyle), never before.
      if (this._queued && !this.disposed) {
        const q = this._queued;
        this._queued = null;
        try {
          if (this._post(q)) {
            this._seriesIr = Uint8Array.from(q.rgbIrBytes?.[0] ?? q.irBytes);
            if (this._render.id === q.viewportId && this._render.phase === "queued") this._render.phase = "live";
          }
        } catch (e) {
          this._lastKey = null;
          if (this._render.id === q.viewportId) this._render.phase = "failed";
          setTimeout(() => { throw e; }, 0);
        }
      }
      this._emit("ready", m);
      return;
    }
    // A redacted network diagnostic of a read: dropped when it belongs to a superseded or closed
    // render (a late decoder report must not surface after its render was replaced).
    if (m.type === "requestError") {
      if (m.viewportId !== undefined && (m.viewportId !== this._render.id || RENDER_CLOSED.has(this._render.phase))) return;
      if (m.error) this._emit("requestError", m.error);
      return;
    }
    // Render-scoped messages of a superseded render must not touch mode, dedup key, style acks or
    // analytics. Worker-wide failures (no viewportId) take the unscoped path below.
    if (RENDER_SCOPED.has(m.type) && m.viewportId !== undefined && m.viewportId !== this._render.id) {
      if (m.type === "nativeStyled" && m.seq !== undefined) this._restyles = this._restyles.filter((r) => r.seq !== m.seq);
      return;
    }
    if (m.type === "viewportSample" || (m.type === "statsError" && m.viewportId !== undefined)) {
      const r = this._render;
      if (m.viewportId !== r.id || m.qid !== r.qid || r.phase !== "done" || r.sampleCancelled) return;
      if (m.type === "viewportSample") this._trackSketch(m);
      else this._emit("statsError", m);
      return;
    }
    if (!this._advanceRender(m)) return;
    if (m.type === "pixelsUnavailable") {
      this._pixelWaiters.shift()?.reject(new Error(m.reason));
      return;
    }
    if (m.type === "nativeView") this._mode = this._render.mode = "native";
    if (m.type === "pixels") {
      this._pixelWaiters.shift()?.resolve(m);
      return;
    }
    if (m.type === "analysisResult" || m.type === "analysisError") {
      const w = this._inspectWaiters.get(m.seq);
      if (!w) return;
      this._inspectWaiters.delete(m.seq);
      if (m.type === "analysisError") w.reject(new Error(m.message));
      else {
        w.resolve(m.result);
        this._emit("analysisResult", m);
      }
      return;
    }
    if (m.type === "seriesStarted") {
      const w = this._inspectWaiters.get(m.seq);
      if (w && w.renderSeq === this._render.id) {
        this._lastKey = null;
        this._restyles = [];
      }
      return;
    }
    if (["seriesSample", "inspectedSeries", "seriesError"].includes(m.type)) {
      const w = this._inspectWaiters.get(m.seq);
      if (!w) return;
      if (m.type === "seriesSample") {
        try { w.onSample?.(m.sample); }
        catch (error) {
          this._inspectWaiters.delete(m.seq);
          clearTimeout(w.timer);
          this._post({type:"cancelSeries", seq:m.seq});
          w.reject(error);
        }
      } else {
        this._inspectWaiters.delete(m.seq);
        clearTimeout(w.timer);
        if (m.type === "seriesError") w.reject(new Error(m.message));
        else w.resolve(m.result);
      }
      return;
    }
    if (m.type === "inspected") {
      const w = this._inspectWaiters.get(m.seq);
      if (!w) return;
      this._inspectWaiters.delete(m.seq);
      clearTimeout(w.timer);
      if (m.error) w.reject(new Error(m.error));
      else w.resolve(normalizeInspection(m));
      return;
    }
    if (m.type === "diskCacheCleared") {
      const w = this._diskCacheWaiters.get(m.seq);
      if (!w) return;
      this._diskCacheWaiters.delete(m.seq);
      if (m.error) w.reject(new Error(m.error));
      else w.resolve();
      return;
    }
    if (m.type === "probed" || m.type === "probeError") {
      const w = this._probeWaiters.get(m.seq);
      if (!w) return;
      this._probeWaiters.delete(m.seq);
      clearTimeout(w.timer);
      if (m.type === "probed") w.resolve(normalizeProbe(m));
      else {
        const error = new Error(m.message);
        if (m.superseded) error.superseded = true;
        if (m.cancelled) error.cancelled = true;
        w.reject(error);
      }
      return;
    }
    if (m.type === "mode" || m.type === "fallback") {
      this._adoptMode(m.type === "mode" ? m.mode : "patches", m.viewportId, m.scope);
    }
    if (m.type === "nativeStyled" && !this._onStyleAck(m)) return;
    if (m.type === "context") {
      this._contextState = m.state ?? null;
      // A failed context dropped the query; lost/restoring keep it (the worker resubmits it).
      if (m.state === "failed") this._lastKey = null;
    }
    // (`cancelled` only answers the client's own `cancel()`, which already dropped the key; a
    // late reply must not drop the key of a render submitted after it.)
    if (m.type === "error" || m.type === "fallback") this._lastKey = null;
    if (m.type === "error") {
      const err = new Error(m.message);
      if (typeof m.code === "string") {
        err.name = "StartupError";
        err.code = m.code;
      }
      // Before `ready` the only errors are init failures.
      if (this._state === "initializing") this._transition("failed", err);
      else for (const w of this._pixelWaiters.splice(0)) w.reject(err);
    }
    const event = WORKER_EVENT[m.type];
    if (!event) return;
    if (event === "labels") this._emit("labels", m.labels, m);
    else this._emit(event, m);
    this._trackSketch(m);
  }

  // Only the latest render's analytics are surfaced. Late results of a
  // superseded render must not overwrite the HUD for the current viewport.
  _trackSketch(m) {
    if (m.viewportId !== this._render.id || this._render.sampleCancelled || RENDER_CLOSED.has(this._render.phase)) return;
    if (m.type === "done" || m.type === "viewportSample") {
      this._sketch = m.sketch ? { ...m.sketch, bins: [...m.sketch.bins] } : null;
    } else if (m.type === "nativeStyled" && this._sketch && m.bins) {
      this._sketch = { ...this._sketch, bins: [...m.bins] };
    } else {
      return;
    }
    if (!this._sketch) return;
    this._emit("sketch", {
      viewportId: m.viewportId,
      reason: m.type === "nativeStyled" ? "styled" : "done",
      sketch: this._sketch,
      rampColors: m.rampColors ?? [],
    });
  }

  /**
   * Stretch the live style to the latest viewport's P2–P98. Returns the merged
   * style, or null when no completed native sketch has a non-empty range.
   */
  autoStretch() {
    const s = this._sketch;
    if (!s?.valid || !(s.p2 < s.p98)) return null;
    return this.setStyle({ vmin: s.p2, vmax: s.p98 });
  }

  _onWorkerError(e) {
    if (this.disposed) return;
    this._lastKey = null;
    const message = e?.message ?? String(e);
    const err = new Error("Worker error: " + message);
    if (this._state === "initializing") this._transition("failed", err);
    else this._rejectAll(err);
    this._emit("error", { type: "error", message, error: e });
  }

  _rejectInspections(err) {
    for (const w of this._inspectWaiters.values()) {
      clearTimeout(w.timer);
      w.reject(err);
    }
    this._inspectWaiters.clear();
  }

  _rejectAll(err) {
    const init = this._initWaiter;
    this._initWaiter = null;
    init?.reject(err);
    for (const w of this._pixelWaiters.splice(0)) w.reject(err);
    this._rejectInspections(err);
    for (const w of this._probeWaiters.values()) {
      clearTimeout(w.timer);
      w.reject(err);
    }
    this._probeWaiters.clear();
    for (const w of this._diskCacheWaiters.values()) w.reject(err);
    this._diskCacheWaiters.clear();
  }

  _terminate() {
    this._requestsOff?.();
    this._requestsOff = null;
    this._broker?.close();
    this._broker = null;
    this._connection?.removeEventListener?.("change", this._sendPrefetchPolicy);
    this._connection = null;
    if (this._visibility) globalThis.document?.removeEventListener("visibilitychange", this._visibility);
    this._visibility = null;
    if (!this._worker) return;
    this._worker.onmessage = null;
    this._worker.onerror = null;
    this._decodeBridge.close();
    this._worker.terminate();
    this._worker = null;
  }

  /** Replace the render record: every submit starts a new render in `phase`. */
  _beginRender(id, phase, mode) {
    this._render = { id, phase, mode, painted: false };
    this._sketch = null;
  }

  /**
   * Advance the latest render's phase on a worker message, and fence what a closed render may
   * still surface. Returns false when the message must be dropped. Callers have already dropped
   * messages stamped with another render's id; an unstamped one is taken to be about the latest.
   */
  _advanceRender(m) {
    const r = this._render;
    if (m.type === "error") {
      // A worker-wide error (no viewportId) fails no render. A cancelled render stays cancelled.
      if (m.viewportId !== undefined && !RENDER_CLOSED.has(r.phase)) r.phase = "failed";
      return true;
    }
    if (!RENDER_FENCED.has(m.type)) return true;
    // `cancel()` (and a render that was never posted) fences everything the worker still
    // reports for it: a message posted before the worker saw the cancel must not follow it.
    if (RENDER_CLOSED.has(r.phase)) return false;
    if (m.type === "replayStarted") {
      r.phase = "live";
      r.painted = false;
      r.qid = undefined;
      this._sketch = null;
      return true;
    }
    if (r.phase === "failed") {
      // Progress, firstPaint, or completion can only come from the worker replaying the render
      // (tab shown, context restored): it is live again.
      r.phase = "live";
    }
    if (m.type === "firstPaint") {
      if (r.painted) return false;
      r.painted = true;
    } else if (m.type === "done") {
      r.qid = m.qid;
      r.phase = "done";
    } else if (r.phase === "done") {
      r.phase = "live"; // a replay of the completed render
    }
    return true;
  }

  /**
   * The worker owns the render mode; a report about a superseded render is ignored. Every
   * fallback moves the latest render to `mode`, but only a device-wide one (`scope: "device"`,
   * or a worker that reports no scope) latches it for later renders: a per-query GPU budget
   * miss leaves the next render free to try native again.
   */
  _adoptMode(mode, viewportId, scope = "device") {
    if (viewportId !== undefined && viewportId !== this._render.id) return;
    this._render.mode = mode;
    if (scope !== "device") return;
    this._mode = mode;
    // Re-renders from `lastRenderOpts` (restyle, clearCache) must not go back to the old mode.
    if (this.lastRenderOpts) this.lastRenderOpts = { ...this.lastRenderOpts, mode };
  }

  /** Settle a `nativeStyle` ack; false when the style was refused (no `styled` event). */
  _onStyleAck(m) {
    const i = m.seq === undefined ? 0 : this._restyles.findIndex((r) => r.seq === m.seq);
    const [sent] = i < 0 ? [] : this._restyles.splice(i, 1);
    const current = sent?.renderId === this._render.id;
    if (m.applied === true && current) this._restyleKey(sent.posted);
    if (m.applied !== false) return !m.replaying;
    // Refused because the render fell back to patches: re-render with the new style. A newer
    // or pending render already carries it.
    if (current && this.mode === "patches" && this.lastRenderOpts && !this._pending) this.render(this.lastRenderOpts);
    return false;
  }

  setPrefetch(mode) {
    prefetchPolicy(mode);
    this._prefetch = mode;
    return this._sendPrefetchPolicy?.() ?? false;
  }

  /** Also used for CSS-only gestures before the worker camera moves. */
  cancelViewportStats() {
    if (this.lastRenderOpts?.viewportStats !== "sampled" || this._render.sampleCancelled) return;
    this._render.sampleCancelled = true;
    this._sketch = null;
    this.invalidateRender();
    this._post({ type: "cancelViewportStats", viewportId: this.renderId });
  }

  setCamera(bounds, width, height, opts) {
    if (!this.ready) return false;
    if (this.lastRenderOpts?.viewportStats === "sampled" &&
        bounds.some((v, i) => v !== this.lastRenderOpts.bounds?.[i])) this.cancelViewportStats();
    const msg = { type: "camera", bounds, width, height };
    if (this._prefetch === "auto" || opts?.motion || opts?.intent) {
      msg.t = performance.timeOrigin + performance.now();
      if (opts?.motion) msg.motion = opts.motion;
      if (opts?.intent) msg.intent = opts.intent;
    }
    if (opts?.dpr) msg.dpr = opts.dpr;
    if (opts && hasOwn(opts, "reverseWheel")) msg.reverseWheel = Boolean(opts.reverseWheel);
    // A reversing wheel may abort the in-flight query; an identical re-render must then post.
    if (msg.reverseWheel) this._lastKey = null;
    return this._post(msg);
  }

  /** Build the worker message for `opts` (pure apart from reading current state; may throw). */
  _buildRenderMessage(opts) {
    let type = opts.type;
    if (type !== undefined && !RENDER_TYPES.includes(type)) throw new RangeError(`Unknown render type "${type}"`);
    if (opts.targetGrid !== undefined && opts.camera?.grid !== undefined && opts.targetGrid !== opts.camera.grid) {
      throw new RangeError(`Conflicting targetGrid "${opts.targetGrid}" and camera.grid "${opts.camera.grid}"`);
    }
    const targetGrid = opts.targetGrid ?? opts.camera?.grid;
    if (targetGrid !== undefined && targetGrid !== "mercator" && targetGrid !== "pixel") {
      throw new RangeError(`Unknown targetGrid "${targetGrid}"`);
    }
    const isPixel = targetGrid === "pixel" || type === "pixelGrid2D";
    const hasMosaic = opts.mosaic !== undefined && opts.mosaic !== null;
    if (isPixel) {
      if (hasMosaic) throw new RangeError("PixelGrid2D does not support `mosaic`");
      if (opts.mode === "patches") throw new RangeError("PixelGrid2D renders only in native mode");
      if (type !== undefined && type !== "pixelGrid2D") {
        throw new RangeError(`targetGrid "pixel" requires render type "pixelGrid2D", not "${type}"`);
      }
      if (this.ready && !this._supportsPixelGrid) {
        throw new Error("Unsupported targetGrid \"pixel\": WASM lacks pixel-grid feature");
      }
      const pb = opts.bounds ?? opts.camera?.bounds;
      if (!Array.isArray(pb) || pb.length !== 4 || !pb.every(Number.isFinite) || pb[2] <= pb[0] || pb[3] <= pb[1]) {
        throw new RangeError("PixelGrid2D requires finite bounds [left, top, right, bottom] with left < right and top < bottom");
      }
      if (!Number.isInteger(opts.width) || opts.width <= 0 || !Number.isInteger(opts.height) || opts.height <= 0) {
        throw new RangeError("PixelGrid2D requires positive integer width and height");
      }
      type = "pixelGrid2D";
    }
    if (hasMosaic && type !== undefined && type !== "nativeMosaic3857") {
      throw new RangeError(`\`mosaic\` requires render type "nativeMosaic3857", not "${type}"`);
    }
    if (type === "nativeMosaic3857" && !hasMosaic) throw new TypeError("nativeMosaic3857 requires `mosaic` scenes");
    if (hasMosaic && opts.mode === "patches") throw new RangeError("Mosaics render only in native mode");
    const nativeType = type === "nativeTiles3857" || type === "nativeMosaic3857" || type === "pixelGrid2D";
    const mode = hasMosaic || isPixel ? "native" : opts.mode ?? (nativeType ? "native" : type === "viewport3857" ? "patches" : this._mode);
    if (mode !== "native" && mode !== "patches") throw new RangeError(`Invalid mode "${mode}"`);
    type ??= hasMosaic ? "nativeMosaic3857" : mode === "native" ? "nativeTiles3857" : "viewport3857";
    const scenes = hasMosaic ? normalizeMosaic(opts.mosaic) : null;

    const rgb = isRgbOpts(opts);
    let irBytes = opts.irBytes ?? null;
    let rgbIrBytes = null;
    if (rgb) {
      if (type === "xyzTile" || type === "run" || type === "pixelGrid2D") throw new RangeError(`RGB is not supported for render type "${type}"`);
      rgbIrBytes = compileRgb(opts);
      irBytes = null;
    } else {
      if (opts.formula !== undefined && opts.formula !== null) irBytes = compileFormula(String(opts.formula), opts.env ?? {});
      if (!irBytes) throw new TypeError("render() requires `formula` (+ `env`), `irBytes`, `rgb` or `rgbIrBytes`");
    }
    const sources = scenes ? scenes.flatMap((s) => s.inputs.map((i) => i.url)) : opts.sources ?? opts.inputs?.map((i) => i.url);
    if (!Array.isArray(sources) || sources.length === 0) throw new TypeError("render() requires `sources`, `inputs` or `mosaic`");

    const style = mergeStyle(this.lastStyle, normalizeStyle(opts), rgb);
    const bounds = opts.bounds ?? opts.camera?.bounds ?? null;
    const msg = {
      type,
      sources,
      irBytes,
      bounds,
      width: opts.width,
      height: opts.height,
      ...style,
      arenaBytes: opts.arenaBytes ?? 33554432,
      bandRows: opts.bandRows ?? 16,
      mesh: opts.mesh ?? true,
      slowMo: type === "nativeTiles3857" || type === "nativeMosaic3857" || type === "pixelGrid2D" ? (opts.slowMo ?? "off") : "off",
      forceReplay: Boolean(opts.forceReplay),
      coldReload: Boolean(opts.coldReload),
    };
    // The patches renderer has no playback pacing, but an explicit paced run
    // still opts out of speculative traffic.
    if (opts.slowMo && opts.slowMo !== "off" && msg.slowMo === "off") msg.suspendPrefetch = true;
    if (rgb) {
      // True-Color ignores ramps and palettes; the stretch is [vmin, vmax] + gamma per channel.
      msg.rgbIrBytes = rgbIrBytes;
      msg.gamma = style.gamma ?? 1.0;
      msg.discrete = false;
      delete msg.paletteBytes;
    } else {
      delete msg.gamma;
    }
    if (opts.composite != null) {
      if (!hasMosaic) throw new TypeError("composite requires mosaic scenes");
      const composite = compositeOptions(opts.composite,opts.env);
      if (composite.op && rgb) throw new TypeError("A composite requires a scalar value expression");
      if (composite.op) msg.composite = composite;
    }
    if (scenes && !rgb && !msg.composite && opts.viewportStats === "sampled") msg.viewportStats = "sampled";
    if (scenes && !msg.composite && opts.overview !== undefined && (rgb || msg.viewportStats === "sampled")) {
      msg.overview = opts.overview;
    }
    if (scenes) msg.scenes = scenes;
    for (const k of PASSTHROUGH) if (opts[k] !== undefined && !hasOwn(msg, k) && !(scenes && k === "inputs")) msg[k] = opts[k];
    return { msg, mode, style };
  }

  /**
   * Submit a render now, unconditionally (no dedup; use `requestRender` for that). Returns true
   * when posted; false when disposed or queued until `ready`. It still records the dedup key.
   */
  render(opts = {}) {
    return this._submitNow(opts, true).status === "submitted";
  }

  /**
   * Deduplicating `render()`: posts only when the canonical request differs from the last
   * submitted render (or `opts.force`), and returns a `RenderResult` (`{ status, renderId }`).
   * Any pending `scheduleRender()` is superseded and resolves with this same result. Throws
   * synchronously on formula/option errors (a superseded schedule then resolves "error").
   */
  requestRender(opts = {}) {
    return this._submitNow(opts, false);
  }

  _submitNow(opts, force) {
    const pending = this._takePending();
    let result;
    try {
      result = this._submit(opts, force);
    } catch (error) {
      pending?.resolve({ status: "error", renderId: this._render.id, error });
      throw error;
    }
    pending?.resolve(result);
    return result;
  }

  _submit(opts, forceSubmit = false) {
    if (this.disposed) return { status: "disposed", renderId: this._render.id };
    if (this._failure) return { status: "error", renderId: this._render.id, error: this._failure };
    const { msg, mode, style } = this._buildRenderMessage(opts); // throws synchronously on formula errors
    const key = renderKey(msg);
    this._mode = mode;
    this.lastStyle = hasOwn(style, "paletteBytes")
      ? { ...style, paletteBytes: clonePaletteBytes(style.paletteBytes) }
      : style;
    const saved = { ...opts, mode };
    if (Array.isArray(msg.bounds)) saved.bounds = msg.bounds = [...msg.bounds];
    if (!msg.viewportStats) delete saved.viewportStats;
    if (hasOwn(saved, "paletteBytes")) saved.paletteBytes = clonePaletteBytes(saved.paletteBytes);
    delete saved.forceReplay;
    delete saved.coldReload;
    delete saved.force;
    delete saved.type;
    if (opts.type === "xyzTile" || opts.type === "run") saved.type = opts.type;
    if (msg.type === "pixelGrid2D") saved.targetGrid = "pixel";
    this.lastRenderOpts = saved;
    const force = forceSubmit || !this._dedupe || Boolean(opts.force || opts.forceReplay || opts.coldReload);
    const last = this._expectedKey();
    if (!force && last && sameKey(last, key)) {
      return { status: "deduped", renderId: this._render.id };
    }
    const viewportId = this._render.id + 1;
    msg.viewportId = viewportId;
    if (!this.ready) {
      // A queued message has not crossed the structured-clone boundary yet: snapshot the
      // complete payload (and copy any SharedArrayBuffer-backed views) so caller mutations
      // cannot alter what posts on ready.
      const detachShared = (v) => {
        if (ArrayBuffer.isView(v)) {
          return typeof SharedArrayBuffer !== "undefined" && v.buffer instanceof SharedArrayBuffer
            ? new v.constructor(v)
            : v;
        }
        if (Array.isArray(v)) {
          for (let i = 0; i < v.length; i++) v[i] = detachShared(v[i]);
        } else if (v && typeof v === "object") {
          for (const k of Object.keys(v)) v[k] = detachShared(v[k]);
        }
        return v;
      };
      const queued = detachShared(structuredClone(msg));
      if (queued.rgbIrBytes) queued.rgbIrBytes = queued.rgbIrBytes.map((ir) => Uint8Array.from(ir));
      else queued.irBytes = Uint8Array.from(queued.irBytes);
      this._queued = queued;
      this._lastKey = key;
      this._beginRender(viewportId, "queued", mode);
      return { status: "queued", renderId: viewportId };
    }
    // A render posted from a `ready` listener supersedes the queued pre-ready one. The dedup key
    // is committed only once the post succeeded: a clone failure must stay retryable.
    const posted = this._post(msg);
    if (posted) this._seriesIr = Uint8Array.from(msg.rgbIrBytes?.[0] ?? msg.irBytes);
    this._queued = null;
    this._lastKey = key;
    this._beginRender(viewportId, posted ? "live" : "cancelled", mode);
    return { status: posted ? "submitted" : "disposed", renderId: viewportId };
  }

  /**
   * Trailing-edge, latest-wins coalesced render. `delayOrOptions` is a delay in ms (default
   * `debounceMs`) or `{ delayMs, frame, force }`; `frame: true` fires on the next animation
   * frame. Every call made while one is pending restarts the wait, replaces the options and
   * returns the same promise, resolved with the eventual `RenderResult` (never rejected).
   */
  scheduleRender(optsOrFactory, delayOrOptions) {
    if (this.disposed) return Promise.resolve({ status: "disposed", renderId: this._render.id });
    if (this._failure) return Promise.resolve({ status: "error", renderId: this._render.id, error: this._failure });
    const o = typeof delayOrOptions === "object" && delayOrOptions !== null ? delayOrOptions : { delayMs: delayOrOptions };
    const delayMs = o.delayMs ?? this._debounceMs;
    let pending = this._pending;
    if (pending) {
      pending.cancelTimer();
    } else {
      let resolve;
      const promise = new Promise((r) => { resolve = r; });
      pending = this._pending = { task: null, force: false, stylePatch: null, cancelTimer: () => {}, promise, resolve };
    }
    // These options are newer than any style a native setStyle() stamped on the batch.
    pending.stylePatch = null;
    // An explicit force anywhere in the batch survives later unforced calls.
    pending.force ||= Boolean(o.force);
    pending.task = (styleOverride, stylePatch) => {
      const opts = typeof optsOrFactory === "function" ? optsOrFactory() : optsOrFactory;
      if (!opts) return { status: "skipped", renderId: this._render.id };
      if (styleOverride) {
        const next = { ...opts };
        for (const k of STYLE_KEYS) delete next[k];
        Object.assign(next, styleOverride);
        return this._submit(next, pending.force);
      }
      if (stylePatch) {
        const next = { ...opts };
        if (hasOwn(stylePatch, "rampKind")) {
          delete next.ramp;
          if (!hasOwn(stylePatch, "paletteBytes")) delete next.paletteBytes;
        }
        Object.assign(next, stylePatch);
        return this._submit(next, pending.force);
      }
      return this._submit(opts, pending.force);
    };
    const fire = () => { if (this._pending === pending) this._runPending(); };
    if (o.frame) {
      pending.cancelTimer = onNextFrame(fire);
    } else {
      const id = setTimeout(fire, delayMs);
      pending.cancelTimer = () => clearTimeout(id);
    }
    return pending.promise;
  }

  _takePending() {
    const p = this._pending;
    if (!p) return null;
    this._pending = null;
    p.cancelTimer();
    return p;
  }

  _execPending(styleOverride) {
    const p = this._takePending();
    if (!p) return null;
    let result;
    try {
      result = p.task(styleOverride, styleOverride ? null : p.stylePatch);
    } catch (error) {
      result = { status: "error", renderId: this._render.id, error };
    }
    p.resolve(result);
    return result;
  }

  _runPending() {
    return this._execPending() !== null;
  }

  /** Runs any pending scheduled render now; returns false if none was pending. */
  flushPendingRender() {
    return this._runPending();
  }

  /** Drops any pending scheduled render; its promise resolves `{ status: "cancelled" }`. */
  cancelPendingRender() {
    this._takePending()?.resolve({ status: "cancelled", renderId: this._render.id });
  }

  /**
   * Forget the dedup key so the next `render()` posts even if identical. Call it after anything
   * outside this client changed what the worker shows.
   */
  invalidateRender() {
    this._lastKey = null;
  }

  /** Mirror an applied `nativeStyle` into the dedup key exactly as the worker merged it. */
  _restyleKey(posted) {
    if (this._lastKey) this._lastKey = restyledKey(this._lastKey, posted);
  }

  /** The dedup key once the in-flight restyles of the latest render are applied. */
  _expectedKey() {
    let key = this._lastKey;
    if (!key) return null;
    for (const r of this._restyles) if (r.renderId === this._render.id) key = restyledKey(key, r.posted);
    return key;
  }

  setStyle(style = {}) {
    if (this.disposed) return null;
    const rgb = this.rgb;
    const patch = normalizeStyle(style);
    const prev = this.lastStyle;
    const merged = mergeStyle(prev, patch, rgb);
    const stored = hasOwn(merged, "paletteBytes")
      ? { ...merged, paletteBytes: clonePaletteBytes(merged.paletteBytes) }
      : merged;
    this.lastStyle = stored;
    if (this.lastRenderOpts) {
      const next = { ...this.lastRenderOpts };
      for (const k of STYLE_KEYS) delete next[k];
      Object.assign(next, stored);
      this.lastRenderOpts = next;
    }
    // RGB stretch is applied on the CPU when strips are packed to RGBA8, so a changed
    // vmin/vmax/gamma needs a re-render; resampling alone stays a zero-GET GPU update.
    const restretch = rgb && RGB_STRETCH_KEYS.some((k) => hasOwn(patch, k) && patch[k] !== prev[k]);
    const rerender = (styleOverride) => {
      const pending = this._execPending(styleOverride);
      if (!pending || pending.status === "skipped" || pending.status === "error") {
        this.render(this.lastRenderOpts);
      }
    };
    if (this.mode === "native" && !restretch) {
      // The GPU restyle is immediate, but a debounced render still waiting holds options built
      // before it: accumulate only the keys touched by this patch so unrelated keys scheduled on
      // the pending render (e.g. a new vmin/vmax) are preserved.
      if (this._pending) {
        const nextPatch = { ...(this._pending.stylePatch ?? {}) };
        for (const k of Object.keys(patch)) {
          nextPatch[k] = k === "paletteBytes" ? clonePaletteBytes(stored.paletteBytes) : stored[k];
        }
        if (hasOwn(patch, "rampKind") && !hasOwn(patch, "paletteBytes")) delete nextPatch.paletteBytes;
        if (hasOwn(patch, "discrete") && stored.discrete && !rgb) nextPatch.resample = stored.resample;
        this._pending.stylePatch = nextPatch;
      }
      if (this.ready) {
        const posted = rgb ? { ...merged, discrete: false } : { ...merged };
        const snapshot = hasOwn(posted, "paletteBytes")
          ? { ...posted, paletteBytes: clonePaletteBytes(posted.paletteBytes) }
          : posted;
        const seq = ++this._requestSeq;
        this._restyles = this._restyles.filter((r) => r.renderId === this._render.id);
        this._restyles.push({ seq, posted: snapshot, renderId: this._render.id });
        this._post({ type: "nativeStyle", seq, style: posted });
      } else if (this._queued && this.lastRenderOpts) {
        // Not ready yet: rebuild the queued render with the new style so the
        // first posted frame uses it instead of the pre-edit stretch. Any waiting
        // scheduled render runs with only its accumulated stylePatch so its own
        // style keys (e.g. a scheduled vmin/vmax) are preserved.
        rerender();
      }
    } else if (this.lastRenderOpts) {
      rerender(stored);
    }
    return merged;
  }

  /**
   * Toggle the tile-mesh overlay live (no re-render). The worker applies it to the active query,
   * so the dedup key is updated in place: re-requesting the same view with the same `mesh` posts
   * nothing, while a request with the other `mesh` value still posts.
   */
  setMeshOverlay(enabled) {
    const mesh = Boolean(enabled);
    if (this.lastRenderOpts) this.lastRenderOpts.mesh = mesh;
    if (this._queued) this._queued.mesh = mesh;
    if (this._lastKey) this._lastKey = { ...this._lastKey, mesh };
    return this._post({ type: "mesh", enabled: mesh });
  }

  step() {
    return this._post({ type: "netStep" });
  }

  clearCache(opts = {}) {
    const force = { forceReplay: true, coldReload: true };
    if (this.lastRenderOpts) return this.render({ ...this.lastRenderOpts, ...opts, ...force });
    if (opts.sources || opts.inputs || opts.mosaic) return this.render({ ...opts, ...force });
    return false;
  }

  /** Clear the persistent L2 disk cache (OPFS/IDB) and await confirmation from the worker. */
  clearDiskCache() {
    if (this.disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (this._failure) return Promise.reject(this._failure);
    if (!this.ready) return Promise.reject(new Error("RastergeistClient is not ready"));
    const seq = ++this._requestSeq;
    return new Promise((resolve, reject) => {
      this._diskCacheWaiters.set(seq, { resolve, reject });
      this._post({ type: "clearDiskCache", seq });
    });
  }

  /**
   * Abort the worker's active query and drop any pending/queued render and the dedup key. With
   * `{ clear: true }` the worker also blanks the display (background only, empty labels) until
   * the next render, keeping resident tiles warm; its `cancelled` reply carries `cleared: true`.
   */
  cancel(opts = {}) {
    this.cancelPendingRender();
    this._queued = null;
    this._lastKey = null;
    this._restyles = [];
    const clear = Boolean(opts?.clear);
    // Closes the latest render: whatever the worker still reports for it is dropped.
    this._render.phase = clear ? "cleared" : "cancelled";
    if (clear) this._sketch = null;
    return this._post(clear ? { type: "cancel", clear: true } : { type: "cancel" });
  }

  /** Exact polygon coverage on the source grid. Supersedes the current worker query. */
  zonalStats(opts) { return this._analysis("zonal", opts); }
  contours(opts) { return this._analysis("contours", opts); }
  isobands(opts) { return this._analysis("isobands", opts); }
  polygonize(opts) { return this._analysis("polygonize", opts); }

  async _analysis(operation, opts) {
    if (this.disposed || !this.ready) throw this._failure ?? new Error("RastergeistClient is not ready");
    const zonal = operation === "zonal";
    if (!zonal && !this.supportsContours) throw new Error(`Unsupported ${operation}: WASM lacks contours. Initialize with { features: ["contours"] } or { analysis: true }`);
    if (zonal && !this.supportsZonalStats) throw new Error("Unsupported zonalStats: WASM lacks zonal-stats. Initialize with { features: ['zonal-stats'] } or { analysis: true }");
    const {signal, timeoutMs = 20000} = opts;
    signal?.throwIfAborted();
    const msg = zonal ? zonalRequest(opts) : vectorRequest(operation, opts);
    this.cancelPendingRender();
    this._lastKey = null;
    this._restyles = [];
    const seq = ++this._requestSeq;
    return new Promise((resolve, reject) => {
      const cancel = error => {
        if (!this._inspectWaiters.delete(seq)) return;
        cleanup();
        this._post({type:"cancelAnalysis", seq});
        reject(error);
      };
      const abort = () => cancel(signal.reason);
      const timer = timeoutMs > 0 && Number.isFinite(timeoutMs)
        ? setTimeout(() => cancel(new Error(`${zonal ? "zonalStats" : operation}() timed out`)), timeoutMs) : null;
      const cleanup = () => {
        clearTimeout(timer);
        signal?.removeEventListener("abort", abort);
      };
      signal?.addEventListener("abort", abort, {once:true});
      this._inspectWaiters.set(seq, {
        resolve(value) { cleanup(); resolve(value); },
        reject(error) { cleanup(); reject(error); },
      });
      try { this._post({...msg, seq}); }
      catch (error) { this._inspectWaiters.delete(seq); cleanup(); reject(error); }
    });
  }

  /** Read one sample per acquisition. RGB uses the first channel before styling. A fetching drill supersedes the active render on a cache miss. */
  async inspectSeries(x,y,opts = {}) {
    if (this.disposed || !this.ready) throw this._failure ?? new Error("RastergeistClient is not ready");
    const msg = seriesRequest(x, y, opts, this._seriesIr);
    const renderSeq = this._render.id;
    // Synchronously fence dedup for fetching drills: the worker may supersede the active render
    // before `seriesStarted` reaches the main thread. Warm/cache-only (`fetch: false`) stays non-disruptive.
    if (msg.fetch) {
      this._lastKey = null;
      this._restyles = [];
    }
    const seq = ++this._requestSeq, ms = opts.timeoutMs ?? 20000;
    return new Promise((resolve,reject) => {
      const timer = ms > 0 && Number.isFinite(ms) ? setTimeout(() => {
        if (this._inspectWaiters.delete(seq)) {
          this._post({type:"cancelSeries",seq});
          reject(new Error("inspectSeries() timed out"));
        }
      },ms) : null;
      this._inspectWaiters.set(seq,{resolve,reject,timer,onSample:opts.onSample,renderSeq});
      this._post({...msg,seq});
    });
  }

  /**
   * Value at an EPSG:3857 point from data that is already resident; never fetches, renders or
   * touches the active query. Native expression layers evaluate the displayed texel from
   * resident band samples. Evaluated scalar layers read their R32UI texel. The engine supplies
   * a warm-cache readout when available. Rejects on error, disposal or after
   * `timeoutMs` (default 5000; `0` disables).
   */
  inspect(x, y, opts = {}) {
    if (this.disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (this._failure) return Promise.reject(this._failure);
    if (!this.ready) return Promise.resolve(null);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return Promise.resolve(null);
    const seq = ++this._requestSeq;
    const timeoutMs = opts.timeoutMs ?? 5000;
    return new Promise((resolve, reject) => {
      const timer = timeoutMs > 0 && Number.isFinite(timeoutMs) ? setTimeout(() => {
        if (this._inspectWaiters.delete(seq)) reject(new Error(`inspect() timed out after ${timeoutMs} ms`));
      }, timeoutMs) : null;
      this._inspectWaiters.set(seq, { resolve, reject, timer });
      this._post({ type: "inspect", seq, x, y });
    });
  }

  /**
   * Value at a canonical PixelGrid2D source pixel-edge coordinate `(u, v)` from already-resident
   * data (never fetches or renders). Requires a WASM build with the `pixel-grid` feature.
   */
  inspectPixelPoint(u, v, opts = {}) {
    if (this.disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (this._failure) return Promise.reject(this._failure);
    if (!this.ready) return Promise.resolve(null);
    if (!this._supportsPixelGrid) {
      return Promise.reject(new Error("Unsupported inspectPixelPoint: WASM lacks pixel-grid feature"));
    }
    if (!Number.isFinite(u) || !Number.isFinite(v)) return Promise.resolve(null);
    const seq = ++this._requestSeq;
    const timeoutMs = opts.timeoutMs ?? 5000;
    return new Promise((resolve, reject) => {
      const timer = timeoutMs > 0 && Number.isFinite(timeoutMs) ? setTimeout(() => {
        if (this._inspectWaiters.delete(seq)) reject(new Error(`inspectPixelPoint() timed out after ${timeoutMs} ms`));
      }, timeoutMs) : null;
      this._inspectWaiters.set(seq, { resolve, reject, timer });
      this._post({ type: "inspectPixel", seq, u, v });
    });
  }

  /**
   * Read only the TIFF headers of `urls` (one per band; no pixel blocks) and resolve their
   * EPSG:3857 footprints, e.g. to `fitCamera()` before rendering a new layer. Supersedes the
   * active render (re-render afterwards). Rejects with the transport cause (HTTP status,
   * Range not honoured, network/CORS), a TIFF error, or a timeout; a probe superseded by a newer
   * render, probe or `cancel()` rejects at once with `error.superseded === true`.
   */
  probe(urls, opts = {}) {
    if (this.disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (this._failure) return Promise.reject(this._failure);
    if (!this.ready) return Promise.reject(new Error("RastergeistClient is not ready"));
    let sources;
    try {
      sources = parseSourceUrls(urls, opts.base);
    } catch (e) {
      return Promise.reject(e);
    }
    this.cancelPendingRender();
    this._lastKey = null; // the probe supersedes the worker's active query
    this._restyles = []; // a late ack must not re-render over the probe
    const seq = ++this._requestSeq;
    const timeoutMs = opts.timeoutMs ?? 20000;
    return new Promise((resolve, reject) => {
      const timer = timeoutMs > 0 && Number.isFinite(timeoutMs) ? setTimeout(() => {
        if (!this._probeWaiters.delete(seq)) return;
        this._post({ type: "cancelProbe", seq });
        reject(new Error(`timed out after ${Math.round(timeoutMs / 1000)} s waiting for the TIFF header`));
      }, timeoutMs) : null;
      this._probeWaiters.set(seq, { resolve, reject, timer });
      this._post({ type: "probe", seq, sources, sourceRevision: opts.sourceRevision });
    });
  }

  readPixels() {
    if (this.disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (this._failure) return Promise.reject(this._failure);
    if (!this._worker) return Promise.reject(new Error("RastergeistClient is not initialized"));
    if (!this._testHooks) return Promise.reject(new Error("readPixels() requires testHooks: true"));
    return new Promise((resolve, reject) => {
      this._pixelWaiters.push({ resolve, reject });
      this._post({ type: "readPixels" });
    });
  }

  dispose() {
    if (!this.disposed) this._transition("disposed");
  }
}


function analysisIR({inputs, formula, env, irBytes}) {
  if (!Array.isArray(inputs) || !inputs.length || inputs.length > MAX_SOURCES ||
      inputs.some(i => typeof i?.url !== "string" || !i.url || !Number.isInteger(i.band ?? 0) || i.band < 0 || i.band > 65535)) {
    throw new TypeError("Invalid analysis inputs");
  }
  if (formula != null || irBytes == null) {
    const bands = Object.fromEntries(inputs.map((_, i) => [`b${i}`, i]));
    irBytes = compileFormula(formula ?? "b0", {...bands, ...env});
  }
  if (!(irBytes instanceof Uint8Array) || !irBytes.length) throw new TypeError("Expected expression IR bytes");
  return irBytes;
}

function vectorRequest(operation, opts) {
  const {inputs, sourceRevision, width, height, bounds, output = "geojson", tileBounds = bounds,
    extent = 4096, buffer = 64, layer = operation === "polygonize" ? "classes" : operation,
    resample = "nearest"} = opts;
  const classes = operation === "polygonize";
  const validBounds = b => Array.isArray(b) && b.length === 4 && b.every(Number.isFinite) &&
    b[0] < b[2] && b[1] < b[3] && Number.isFinite(b[2]-b[0]) && Number.isFinite(b[3]-b[1]);
  if (!validBounds(bounds) || ![width,height].every(n => Number.isInteger(n) && n >= (classes ? 1 : 2) && n <= 4096))
    throw new RangeError("Invalid vector bounds or dimensions (max 4096 per side)");
  if (resample !== "nearest" && (classes || resample !== "bilinear"))
    throw new RangeError(classes ? "polygonize requires nearest sampling" : "Invalid resample mode");
  if (!["mvt","geojson"].includes(output)) throw new RangeError("Invalid vector output");
  if (output === "mvt" && (!validBounds(tileBounds) || typeof layer !== "string" || !layer ||
      new TextEncoder().encode(layer).length > 256 || !Number.isInteger(extent) || extent < 1 ||
      !Number.isInteger(buffer) || buffer < 0 || extent + buffer >= 2**30)) throw new RangeError("Invalid MVT options");
  const levels = classes ? [] : operation === "contours" ? opts.levels : opts.breaks;
  if (!Array.isArray(levels) || levels.length < (classes ? 0 : operation === "contours" ? 1 : 2) ||
      levels.length > 256 || Array.from(levels).some((z,i) => !Number.isFinite(z) || (i && z <= levels[i-1])))
    throw new RangeError("Expected finite strictly increasing levels or breaks (max 256)");
  return {type:"analysis", operation, inputs, sourceRevision, irBytes:analysisIR(opts), width, height,
    bounds, output, tileBounds, layer, extent, buffer, levels, resample:normalizeResample(resample)};
}

// Cumulative polygon ends count rings. Ring ends count XY pairs.
function zonalRequest({inputs, geometry, geometryCrs = "EPSG:4326", weighting = "area",
    ifd = 0, quantiles = [], formula, env, irBytes, sourceRevision}) {
  irBytes = analysisIR({inputs, formula, env, irBytes});
  const crs = ["source", "EPSG:4326", "EPSG:3857"].indexOf(geometryCrs);
  const weight = ["area", "coverage"].indexOf(weighting);
  if (crs < 0 || weight < 0 || !Number.isInteger(ifd) || ifd < 0 || ifd > 65535) {
    throw new RangeError("Invalid geometryCrs, weighting or ifd");
  }
  if (!Array.isArray(quantiles) || quantiles.length > 65536 ||
      !quantiles.every(q => Number.isFinite(q) && q >= 0 && q <= 1)) throw new RangeError("Invalid quantiles");
  const polygons = geometry?.type === "Polygon" ? [geometry.coordinates]
    : geometry?.type === "MultiPolygon" ? geometry.coordinates : null;
  if (!Array.isArray(polygons) || !polygons.length) throw new TypeError("Expected a nonempty Polygon or MultiPolygon");
  const polygonEnds = [], ringEnds = [], coordinates = [];
  for (const polygon of polygons) {
    if (!Array.isArray(polygon) || !polygon.length) throw new TypeError("Empty polygon");
    for (const ring of polygon) {
      if (!Array.isArray(ring) || ring.length < 4 || ringEnds.length >= 4096 || coordinates.length / 2 + ring.length > 65536) {
        throw new RangeError("Invalid polygon ring size");
      }
      for (const point of ring) {
        if (!Array.isArray(point) || point.length !== 2 || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) {
          throw new TypeError("Expected finite XY coordinates");
        }
        coordinates.push(point[0], point[1]);
      }
      if (ring[0][0] !== ring.at(-1)[0] || ring[0][1] !== ring.at(-1)[1]) throw new TypeError("Polygon rings must be closed");
      ringEnds.push(coordinates.length / 2);
    }
    polygonEnds.push(ringEnds.length);
  }
  return {type:"analysis", operation:"zonal", inputs, sourceRevision, irBytes, ifd, crs, weighting:weight,
    polygonEnds, ringEnds, coordinates, quantiles};
}
