// Rastergeist — standalone, zero-dependency embeddable ES module.
//
// Wraps the raw-WASM Web Worker (`host/worker.js`) behind a small event-driven client
// (`RastergeistClient`) and exports pure Web Mercator / camera / URL-hash helpers.

import { compileFormula, ExprBuilder, ExprRef } from "./host/expr.js";
import { wheelSubmitDelay } from "./host/wheel.js";

export { compileFormula, ExprBuilder, ExprRef, wheelSubmitDelay };

// ---------------------------------------------------------------------------------------------
// Web Mercator, ramps & resampling
// ---------------------------------------------------------------------------------------------

export const ORIGIN_SHIFT = 20037508.342789244;
export const WORLD_SPAN = ORIGIN_SHIFT * 2;
const Z0_RESOLUTION = 156543.03392804097;

export const RAMP = Object.freeze({ grayscale: 0, ndvi: 1, viridis: 2, magma: 3, nlcd: 4, worldcover: 5 });
export const RESAMPLE = Object.freeze({ nearest: 0, bilinear: 1 });

const hasOwn = (o, k) => o != null && Object.prototype.hasOwnProperty.call(o, k);

/** Normalize a ramp id (0..5) or case-insensitive name from `RAMP`; throws on invalid input. */
export function normalizeRamp(ramp) {
  if (typeof ramp === "number") {
    if (Number.isInteger(ramp) && ramp >= 0 && ramp <= 5) return ramp;
  } else if (typeof ramp === "string") {
    const key = ramp.trim().toLowerCase();
    if (hasOwn(RAMP, key)) return RAMP[key];
    if (/^[0-5]$/.test(key)) return Number(key);
  }
  throw new RangeError(`Invalid ramp ${JSON.stringify(ramp)} (expected 0..5 or one of ${Object.keys(RAMP).join(", ")})`);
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

export function lonLatTo3857(lon, lat) {
  const x = (lon * ORIGIN_SHIFT) / 180.0;
  const y = (Math.log(Math.tan(((90.0 + lat) * Math.PI) / 360.0)) / (Math.PI / 180.0)) * (ORIGIN_SHIFT / 180.0);
  return [x, y];
}

export function mercator3857ToLonLat(x, y) {
  const lon = (x / ORIGIN_SHIFT) * 180.0;
  const lat = (Math.atan(Math.exp((y / ORIGIN_SHIFT) * Math.PI)) * 360.0) / Math.PI - 90.0;
  return [lon, lat];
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

/** Inverse of `parseHashState`; `null`/`undefined` fields are omitted. */
export function formatHashState(state = {}) {
  const params = new URLSearchParams();
  const put = (k, v) => {
    if (v === null || v === undefined) return;
    params.set(k, typeof v === "boolean" ? (v ? "1" : "0") : String(v));
  };
  put("scene", state.scene);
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
  if (Array.isArray(state.cog) && state.cog.length) put("cog", state.cog.join(","));
  const c = state.camera;
  if (Array.isArray(c)) put("camera", c.join(","));
  else if (c) put("camera", [c.cx, c.cy, c.res].join(","));
  return "#" + params.toString();
}

// ---------------------------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------------------------

const EVENTS = ["ready", "restored", "quality", "context", "progress", "done", "fallback", "error", "labels", "styled", "view", "cancelled", "sketch"];
const WORKER_EVENT = {
  ready: "ready",
  restored: "restored",
  quality: "quality",
  context: "context",
  progress: "progress",
  done: "done",
  fallback: "fallback",
  error: "error",
  manifestLabels: "labels",
  nativeStyled: "styled",
  nativeView: "view",
  cancelled: "cancelled",
};
const RENDER_TYPES = ["nativeTiles3857", "nativeMosaic3857", "viewport3857", "xyzTile", "run"];
/** Max painter scenes per mosaic, matching `rg_submit_native_mosaic_3857`. */
export const MAX_MOSAIC_SCENES = 256;

/**
 * Validate `mosaic` scenes (bottom first). Each scene is a URL string, `{ url, band?, bounds3857? }`
 * or `{ inputs: [{ url, band?, revision? }], bounds3857? }`. Returns worker scene records.
 */
export function normalizeMosaic(mosaic) {
  if (!Array.isArray(mosaic) || mosaic.length === 0 || mosaic.length > MAX_MOSAIC_SCENES) {
    throw new TypeError(`\`mosaic\` must list 1..${MAX_MOSAIC_SCENES} scenes (bottom first)`);
  }
  return mosaic.map((scene, i) => {
    if (typeof scene === "string") scene = { url: scene };
    const inputs = scene?.inputs ?? (scene?.url !== undefined ? [scene] : null);
    if (!Array.isArray(inputs) || !inputs.length || inputs.length > MAX_SOURCES ||
        inputs.some((input) => typeof input?.url !== "string" || !input.url)) {
      throw new TypeError(`Mosaic scene ${i} needs a \`url\` or 1..${MAX_SOURCES} \`inputs\` with \`url\``);
    }
    const out = { inputs: inputs.map(({ url, band, revision }) => ({
      url, ...(band !== undefined ? { band } : {}), ...(revision !== undefined ? { revision } : {}),
    })) };
    const b = scene.bounds3857;
    if (b !== undefined && b !== null) {
      if (!Array.isArray(b) || b.length !== 4 || !b.every(Number.isFinite) || !(b[0] < b[2] && b[1] < b[3])) {
        throw new TypeError(`Mosaic scene ${i} bounds3857 must be [minX, minY, maxX, maxY]`);
      }
      out.bounds3857 = [...b];
    }
    return out;
  });
}
const PASSTHROUGH = ["inputs", "paletteBytes", "dpr", "gpuBytes", "sourceRevision", "ifd", "x0", "y0", "z", "tx", "ty",
  "tmsFlip", "throttleMbps"];
const STYLE_KEYS = ["ramp", "rampKind", "vmin", "vmax", "resample", "paletteBytes", "discrete", "gamma"];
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
    kind: gpu ? "scalar" : exact.kind,
    valid: primary.valid,
    value: primary.valid ? primary.value : NaN,
    rgb: gpu ? null : exact.rgb,
    rgba: gpu ? null : exact.rgba,
    ifd: primary.ifd,
    srcX: exact?.srcX ?? null,
    srcY: exact?.srcY ?? null,
    raw: exact?.raw ?? null,
    tile: gpu ? { tx: gpu.tx, ty: gpu.ty, col: gpu.col, row: gpu.row } : null,
    // Mosaic renders: painter index (bottom = 0) of the scene whose texel is drawn there.
    scene: (gpu ? gpu.scene : exact?.scene) ?? null,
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

export class RastergeistClient {
  constructor(options = {}) {
    this._workerUrl = options.workerUrl ?? new URL("./host/worker.js", import.meta.url);
    this._workerFactory = options.workerFactory ?? ((url) => new Worker(url, { type: "module" }));
    this._testHooks = Boolean(options.testHooks);
    this._debounceMs = options.debounceMs ?? 80;
    this._worker = null;
    this._ready = false;
    this._disposed = false;
    this._mode = "native";
    this._renderer = null;
    this._listeners = new Map();
    this._timer = null;
    this._timerTask = null;
    this._initWaiter = null;
    this._pixelWaiters = [];
    this._queued = null;
    this.lastRenderOpts = null;
    this.lastStyle = {};
    this._renderSeq = 0;
    this._sketch = null;
    this._requestSeq = 0;
    this._inspectWaiters = new Map();
    this._probeWaiters = new Map();
  }

  get ready() { return this._ready; }
  get disposed() { return this._disposed; }
  get mode() { return this._mode; }
  get renderer() { return this._renderer; }
  /** ID of the latest submitted render; echoed as `viewportId` on its `done`/`styled`/`sketch`. */
  get renderId() { return this._renderSeq; }
  /** Viewport sketch of the latest completed native render, re-binned on each restyle. */
  get sketch() { return this._sketch; }
  /** True when the last render used the 3-band True-Color (RGB) path. */
  get rgb() { return isRgbOpts(this.lastRenderOpts); }

  init(canvas, opts = {}) {
    if (this._disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (this._worker) return Promise.reject(new Error("RastergeistClient is already initialized"));
    let offscreen = canvas;
    try {
      if (canvas && typeof canvas.transferControlToOffscreen === "function") {
        offscreen = canvas.transferControlToOffscreen();
      }
      if (!offscreen) throw new TypeError("init(canvas) requires an HTMLCanvasElement or OffscreenCanvas");
      this._worker = this._workerFactory(this._workerUrl);
    } catch (e) {
      return Promise.reject(e);
    }
    const testHooks = opts.testHooks ?? this._testHooks;
    this._testHooks = Boolean(testHooks);
    const promise = new Promise((resolve, reject) => { this._initWaiter = { resolve, reject }; });
    this._worker.onmessage = (ev) => this._onMessage(ev.data);
    this._worker.onerror = (e) => this._onWorkerError(e);
    const init = { type: "init", canvas: offscreen, testHooks: this._testHooks };
    if (globalThis.document) {
      init.deviceProfile = { coarse: globalThis.matchMedia?.("(pointer: coarse)").matches,
        mobile: navigator.userAgentData?.mobile, deviceMemory: navigator.deviceMemory };
      this._visibility = () => this._post({ type: "visibility", hidden: document.hidden });
      document.addEventListener("visibilitychange", this._visibility);
    }
    this._worker.postMessage(init, [offscreen]);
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

  _post(msg, transfer) {
    if (this._disposed || !this._worker) return false;
    if (transfer) this._worker.postMessage(msg, transfer);
    else this._worker.postMessage(msg);
    return true;
  }

  _onMessage(m) {
    if (this._disposed || !m || typeof m !== "object") return;
    if (m.type === "ready") {
      this._ready = true;
      this._renderer = m.renderer ?? null;
      const w = this._initWaiter;
      this._initWaiter = null;
      w?.resolve({ renderer: this._renderer });
      this._emit("ready", m);
      if (this._queued && !this._disposed) {
        const q = this._queued;
        this._queued = null;
        this._post(q);
      }
      return;
    }
    if (m.type === "pixelsUnavailable") {
      this._pixelWaiters.shift()?.reject(new Error(m.reason));
      return;
    }
    if (m.type === "nativeView") this._mode = "native";
    if (m.type === "pixels") {
      this._pixelWaiters.shift()?.resolve(m);
      return;
    }
    if (m.type === "inspected") {
      const w = this._inspectWaiters.get(m.seq);
      this._inspectWaiters.delete(m.seq);
      w?.resolve(normalizeInspection(m));
      return;
    }
    if (m.type === "probed" || m.type === "probeError") {
      const w = this._probeWaiters.get(m.seq);
      if (!w) return;
      this._probeWaiters.delete(m.seq);
      clearTimeout(w.timer);
      if (m.type === "probed") w.resolve(normalizeProbe(m));
      else w.reject(new Error(m.message));
      return;
    }
    if (m.type === "fallback") this._mode = "patches";
    if (m.type === "error") {
      const err = new Error(m.message);
      if (this._initWaiter) {
        const w = this._initWaiter;
        this._initWaiter = null;
        w.reject(err);
      }
      for (const w of this._pixelWaiters.splice(0)) w.reject(err);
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
    if (m.viewportId !== this._renderSeq) return;
    if (m.type === "done") {
      this._sketch = m.sketch ? { ...m.sketch, bins: [...m.sketch.bins] } : null;
    } else if (m.type === "nativeStyled" && this._sketch && m.bins) {
      this._sketch = { ...this._sketch, bins: [...m.bins] };
    } else {
      return;
    }
    if (!this._sketch) return;
    this._emit("sketch", {
      viewportId: m.viewportId,
      reason: m.type === "done" ? "done" : "styled",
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
    if (this._disposed) return;
    const message = e?.message ?? String(e);
    const err = new Error("Worker error: " + message);
    if (this._initWaiter) {
      const w = this._initWaiter;
      this._initWaiter = null;
      w.reject(err);
    }
    for (const w of this._pixelWaiters.splice(0)) w.reject(err);
    this._emit("error", { type: "error", message, error: e });
  }

  setCamera(bounds, width, height, opts) {
    if (!this._ready) return false;
    const msg = { type: "camera", bounds, width, height };
    if (opts?.dpr) msg.dpr = opts.dpr;
    if (opts && hasOwn(opts, "reverseWheel")) msg.reverseWheel = Boolean(opts.reverseWheel);
    return this._post(msg);
  }

  /** Build the worker message for `opts` (pure apart from reading current state; may throw). */
  _buildRenderMessage(opts) {
    let type = opts.type;
    if (type !== undefined && !RENDER_TYPES.includes(type)) throw new RangeError(`Unknown render type "${type}"`);
    const hasMosaic = opts.mosaic !== undefined && opts.mosaic !== null;
    if (hasMosaic && type !== undefined && type !== "nativeMosaic3857") {
      throw new RangeError(`\`mosaic\` requires render type "nativeMosaic3857", not "${type}"`);
    }
    if (type === "nativeMosaic3857" && !hasMosaic) throw new TypeError("nativeMosaic3857 requires `mosaic` scenes");
    if (hasMosaic && opts.mode === "patches") throw new RangeError("Mosaics render only in native mode");
    const nativeType = type === "nativeTiles3857" || type === "nativeMosaic3857";
    const mode = hasMosaic ? "native" : opts.mode ?? (nativeType ? "native" : type === "viewport3857" ? "patches" : this._mode);
    if (mode !== "native" && mode !== "patches") throw new RangeError(`Invalid mode "${mode}"`);
    type ??= hasMosaic ? "nativeMosaic3857" : mode === "native" ? "nativeTiles3857" : "viewport3857";
    const scenes = hasMosaic ? normalizeMosaic(opts.mosaic) : null;

    const rgb = isRgbOpts(opts);
    if (rgb && scenes) throw new RangeError("RGB is not supported for mosaics; use a scalar formula");
    let irBytes = opts.irBytes ?? null;
    let rgbIrBytes = null;
    if (rgb) {
      if (type === "xyzTile" || type === "run") throw new RangeError(`RGB is not supported for render type "${type}"`);
      rgbIrBytes = compileRgb(opts);
      irBytes = null;
    } else {
      if (opts.formula !== undefined && opts.formula !== null) irBytes = compileFormula(String(opts.formula), opts.env ?? {});
      if (!irBytes) throw new TypeError("render() requires `formula` (+ `env`), `irBytes`, `rgb` or `rgbIrBytes`");
    }
    const sources = scenes ? scenes.flatMap((s) => s.inputs.map((i) => i.url)) : opts.sources ?? opts.inputs?.map((i) => i.url);
    if (!Array.isArray(sources) || sources.length === 0) throw new TypeError("render() requires `sources`, `inputs` or `mosaic`");

    const style = mergeStyle(this.lastStyle, normalizeStyle(opts), rgb);
    const msg = {
      type,
      sources,
      irBytes,
      bounds: opts.bounds ?? null,
      width: opts.width,
      height: opts.height,
      ...style,
      arenaBytes: opts.arenaBytes ?? 33554432,
      bandRows: opts.bandRows ?? 16,
      mesh: opts.mesh ?? true,
      slowMo: type === "nativeTiles3857" || type === "nativeMosaic3857" ? (opts.slowMo ?? "off") : "off",
      forceReplay: Boolean(opts.forceReplay),
      coldReload: Boolean(opts.coldReload),
    };
    if (rgb) {
      // True-Color ignores ramps and palettes; the stretch is [vmin, vmax] + gamma per channel.
      msg.rgbIrBytes = rgbIrBytes;
      msg.gamma = style.gamma ?? 1.0;
      msg.discrete = false;
      delete msg.paletteBytes;
    } else {
      delete msg.gamma;
    }
    if (scenes) msg.scenes = scenes;
    for (const k of PASSTHROUGH) if (opts[k] !== undefined && !hasOwn(msg, k) && !(scenes && k === "inputs")) msg[k] = opts[k];
    return { msg, mode, style };
  }

  render(opts = {}) {
    this.cancelPendingRender();
    if (this._disposed) return false;
    const { msg, mode, style } = this._buildRenderMessage(opts); // throws synchronously on formula errors
    this._mode = mode;
    this.lastStyle = style;
    const saved = { ...opts, mode };
    delete saved.forceReplay;
    delete saved.coldReload;
    delete saved.type;
    if (opts.type === "xyzTile" || opts.type === "run") saved.type = opts.type;
    this.lastRenderOpts = saved;
    msg.viewportId = ++this._renderSeq;
    this._sketch = null;
    if (!this._ready) {
      this._queued = msg;
      return false;
    }
    return this._post(msg);
  }

  scheduleRender(optsOrFactory, delayMs = this._debounceMs) {
    if (this._disposed) return;
    this.cancelPendingRender();
    this._timerTask = () => {
      const opts = typeof optsOrFactory === "function" ? optsOrFactory() : optsOrFactory;
      if (opts) this.render(opts);
    };
    this._timer = setTimeout(() => {
      const task = this._timerTask;
      this._timer = null;
      this._timerTask = null;
      task?.();
    }, delayMs);
  }

  flushPendingRender() {
    if (!this._timer) return false;
    const task = this._timerTask;
    this.cancelPendingRender();
    task?.();
    return true;
  }

  cancelPendingRender() {
    if (this._timer) clearTimeout(this._timer);
    this._timer = null;
    this._timerTask = null;
  }

  setStyle(style = {}) {
    if (this._disposed) return null;
    const rgb = this.rgb;
    const patch = normalizeStyle(style);
    const prev = this.lastStyle;
    const merged = mergeStyle(prev, patch, rgb);
    this.lastStyle = merged;
    if (this.lastRenderOpts) {
      const next = { ...this.lastRenderOpts };
      for (const k of STYLE_KEYS) delete next[k];
      Object.assign(next, merged);
      this.lastRenderOpts = next;
    }
    // RGB stretch is applied on the CPU when strips are packed to RGBA8, so a changed
    // vmin/vmax/gamma needs a re-render; resampling alone stays a zero-GET GPU update.
    const restretch = rgb && RGB_STRETCH_KEYS.some((k) => hasOwn(patch, k) && patch[k] !== prev[k]);
    if (this._mode === "native" && !restretch) {
      if (this._ready) this._post({ type: "nativeStyle", style: rgb ? { ...merged, discrete: false } : { ...merged } });
    } else if (this.lastRenderOpts) {
      this.render(this.lastRenderOpts);
    }
    return merged;
  }

  setMeshOverlay(enabled) {
    if (this.lastRenderOpts) this.lastRenderOpts.mesh = Boolean(enabled);
    return this._post({ type: "mesh", enabled: Boolean(enabled) });
  }

  step() {
    return this._post({ type: "netStep" });
  }

  clearCache(opts = {}) {
    const force = { forceReplay: true, coldReload: true };
    if (this.lastRenderOpts) return this.render({ ...this.lastRenderOpts, ...opts, ...force });
    if (opts.sources || opts.inputs) return this.render({ ...opts, ...force });
    return false;
  }

  cancel() {
    this.cancelPendingRender();
    this._queued = null;
    return this._post({ type: "cancel" });
  }

  /**
   * Value at an EPSG:3857 point from data that is already resident; never fetches, renders or
   * touches the active query. Resolves `null` where nothing is loaded. In native mode scalar
   * layers read the exact R32UI texel being drawn (`source: "gpu"`); otherwise, and always for
   * True-Color layers, the engine evaluates the active expression from its warm block cache
   * (`source: "engine"`).
   */
  inspect(x, y) {
    if (this._disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (!this._ready) return Promise.resolve(null);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return Promise.resolve(null);
    const seq = ++this._requestSeq;
    return new Promise((resolve, reject) => {
      this._inspectWaiters.set(seq, { resolve, reject });
      this._post({ type: "inspect", seq, x, y });
    });
  }

  /**
   * Read only the TIFF headers of `urls` (one per band; no pixel blocks) and resolve their
   * EPSG:3857 footprints, e.g. to `fitCamera()` before rendering a new layer. Supersedes the
   * active render (re-render afterwards). Rejects with the transport cause (HTTP status,
   * Range not honoured, network/CORS), a TIFF error, or a timeout.
   */
  probe(urls, opts = {}) {
    if (this._disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (!this._ready) return Promise.reject(new Error("RastergeistClient is not ready"));
    let sources;
    try {
      sources = parseSourceUrls(urls, opts.base);
    } catch (e) {
      return Promise.reject(e);
    }
    this.cancelPendingRender();
    const seq = ++this._requestSeq;
    const timeoutMs = opts.timeoutMs ?? 20000;
    return new Promise((resolve, reject) => {
      const timer = timeoutMs > 0 && Number.isFinite(timeoutMs) ? setTimeout(() => {
        if (!this._probeWaiters.delete(seq)) return;
        this._post({ type: "cancel" });
        reject(new Error(`timed out after ${Math.round(timeoutMs / 1000)} s waiting for the TIFF header`));
      }, timeoutMs) : null;
      this._probeWaiters.set(seq, { resolve, reject, timer });
      this._post({ type: "probe", seq, sources, sourceRevision: opts.sourceRevision });
    });
  }

  readPixels() {
    if (this._disposed) return Promise.reject(new Error("RastergeistClient is disposed"));
    if (!this._worker) return Promise.reject(new Error("RastergeistClient is not initialized"));
    if (!this._testHooks) return Promise.reject(new Error("readPixels() requires testHooks: true"));
    return new Promise((resolve, reject) => {
      this._pixelWaiters.push({ resolve, reject });
      this._post({ type: "readPixels" });
    });
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (this._visibility) document.removeEventListener("visibilitychange", this._visibility);
    this._ready = false;
    this.cancelPendingRender();
    this._queued = null;
    const err = new Error("RastergeistClient disposed");
    if (this._initWaiter) {
      const w = this._initWaiter;
      this._initWaiter = null;
      w.reject(err);
    }
    for (const w of this._pixelWaiters.splice(0)) w.reject(err);
    for (const w of this._inspectWaiters.values()) w.reject(err);
    this._inspectWaiters.clear();
    for (const w of this._probeWaiters.values()) {
      clearTimeout(w.timer);
      w.reject(err);
    }
    this._probeWaiters.clear();
    this._listeners.clear();
    if (this._worker) {
      this._worker.onmessage = null;
      this._worker.onerror = null;
      this._worker.terminate();
      this._worker = null;
    }
  }
}
