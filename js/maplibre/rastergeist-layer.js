// Rastergeist × MapLibre GL JS — a `CustomLayerInterface` that draws Rastergeist's
// georeferenced raster meshes directly inside MapLibre's own WebGL2 context.
//
// Architecture
//   worker (host/worker.js, relay mode)          main thread (this module)
//   ───────────────────────────────────          ─────────────────────────
//   WASM planner + HTTP 206 range streaming      RastergeistLayer.render(gl, …)
//   push decoders → R32UI / RGBA8 strips    ──▶  FIFO of cache ops, drained under a
//   Rust ledger → v4 page commands           per-frame byte/ms upload budget into
//   ordered manifest and texture updates         the same NativeRenderer code on `gl`
//                                           ◀──  acks (backpressure), resyncs (epochs)
//
// Every GL state the layer touches is snapshotted and restored (GLStateGuard), the
// layer never spins requestAnimationFrame (repaints are requested only for queued
// uploads, arriving tiles or style changes) and positions stay df64-exact: tile
// origins are made camera-relative in doubles on the CPU before MapLibre's
// projection matrix sees them, so z18–z22 scenes do not jitter.
//
// Zero runtime dependencies. MapLibre GL JS v4 (`render(gl, matrix)`) and v5
// (`render(gl, { defaultProjectionData: { mainMatrix } })`) are both supported.

import { Abi } from "../host/abi.js";
import { DecodeWorkerBridge } from "../host/decode_pool.js";
import { compositeOptions, seriesRequest, lonLatTo3857, mercator3857ToLonLat, normalizeResample, isRequestContext, RequestContextClosedError } from "../rastergeist.js";
import { GpuLedger, NativeRenderer } from "../host/gl_native.js";
import { StripCoverage, drawnCopy, gridRect, keepNewest, worldRectMeets } from "../host/gl/coverage.js";
import {
  CAP, COLORMAPS, DEFAULT_HILLSHADE, DEFAULT_UPLOAD_BUDGET, GLStateGuard, MAX_LAT, RGB_DEFAULT_RANGE,
  SharedTileRenderer, TELEMETRY_INTERVAL_MS, extractMatrix, filterName, frameGuardScope, frustumRegion, lightVector, normalizeColormap, normalizeHillshade,
  normalizeRange, normalizeSource, resolveSceneUrls, planViewport, relativeMatrix, toLngLat, visibleBounds3857,
} from "./internals.js";

export { COLORMAPS, DEFAULT_HILLSHADE, DEFAULT_UPLOAD_BUDGET };

// ---------------------------------------------------------------------------------------------
// The custom layer
// ---------------------------------------------------------------------------------------------

const EVENTS = ["ready", "view", "progress", "firstPaint", "done", "styled", "error", "requestError", "telemetry", "context",
  "packInstalled", "packError", "statsError"];

// Layer lifecycle: state -> states it may move to (`onAdd` starts over from "detached").
// "ready" means the worker and WASM engine are up. A WebGL context loss overlaps every other
// phase and is undone by the restore, so each phase has a "-lost" twin.
const LAYER_TRANSITIONS = {
  detached: ["starting"],
  starting: ["ready", "starting-lost", "failed", "removed"],
  ready: ["ready-lost", "failed", "removed"],
  failed: ["failed-lost"],
  removed: ["removed-lost", "failed"],
  "starting-lost": ["starting", "ready-lost", "failed-lost", "removed-lost"],
  "ready-lost": ["ready", "failed-lost", "removed-lost"],
  "failed-lost": ["failed"],
  "removed-lost": ["failed-lost"],
};

// Telemetry `state` per lifecycle state; "ready" is refined to "uploading" / "streaming" / "idle".
const TELEMETRY_STATES = {
  detached: "detached",
  starting: "starting",
  failed: "failed",
  removed: "removed",
  "starting-lost": "context-lost",
  "ready-lost": "context-lost",
  "failed-lost": "failed",
  "removed-lost": "context-lost",
};

// Pause between two looks for a map left without a style (see `_checkStyle`).
const STYLE_CHECK_MS = 1000;

// A pending timer keeps whatever its callback closes over: here only a weak reference to the layer,
// so that an abandoned map can still be collected.
function scheduleStyleCheck(ref) {
  const timer = setTimeout(() => ref.deref()?._checkStyle(ref), STYLE_CHECK_MS);
  timer.unref?.(); // Node: do not hold the process
  return timer;
}

// Store the ground points under the viewport corners when submitting a plan. The
// cross product of the clip.x = nx*w and clip.y = ny*w planes at ground z = 0
// gives homogeneous Mercator (x, y, w), including directions on the horizon.
function plannedCamera(m, width, height) {
  const corners = [];
  for (const nx of [-1, 1]) {
    for (const ny of [-1, 1]) {
      const a = m[0] - nx * m[3], b = m[4] - nx * m[7], c = m[12] - nx * m[15];
      const d = m[1] - ny * m[3], e = m[5] - ny * m[7], f = m[13] - ny * m[15];
      corners.push([b * f - c * e, c * d - a * f, a * e - b * d, nx, ny]);
    }
  }
  return { width, height, corners };
}

// A half-drawable-pixel deadband is relative to the *submitted* camera. Tiny
// deltas accumulate into a replan on a slow drag. Testing each corner retains
// pitch and bearing, including rotations that leave the axis-aligned bounds equal.
// A failed plan covers nothing: the next camera change plans again, however small.
function coversCamera(plan, m, width, height) {
  if (!plan || plan.status === "failed" || width !== plan.width || height !== plan.height) return false;
  return plan.corners.every(([x, y, w, nx, ny]) => {
    const cw = m[3] * x + m[7] * y + m[15] * w;
    const cx = m[0] * x + m[4] * y + m[12] * w, cy = m[1] * x + m[5] * y + m[13] * w;
    return Math.abs(cx / cw - nx) * width <= 1 && Math.abs(cy / cw - ny) * height <= 1;
  });
}

/**
 * MapLibre GL JS custom layer streaming a Cloud-Optimized GeoTIFF through Rastergeist.
 *
 * ```js
 * const layer = new RastergeistLayer({ id: "dem", url: "https://…/dem.tif", colormap: "magma", range: "auto" });
 * map.addLayer(layer, firstSymbolLayerId); // labels stay on top
 * ```
 */
export class RastergeistLayer {
  constructor(options = {}) {
    this.id = options.id ?? "rastergeist";
    this.type = "custom";
    this.renderingMode = "2d";
    const o = options;
    this._decodeBridge = new DecodeWorkerBridge(o);
    // Default planner is spawned statically in _spawnWorker() so bundlers can emit it (#259).
    this._workerUrl = o.workerUrl ?? null;
    this._workerFactory = o.workerFactory ?? null;
    this._uploadBudget = { ...DEFAULT_UPLOAD_BUDGET, ...(o.uploadBudget ?? {}) };
    this._arenaBytes = o.arenaBytes ?? 32 * 1024 * 1024;
    this._gpuBudgetBytes = o.gpuBudgetBytes ?? null;
    this._relayWindow = o.relayWindow ?? 8 * 1024 * 1024;
    this._selfTest = o.selfTest ?? true;
    this._verifyState = o.verifyState ?? "sampled";
    this._planDelay = o.planDelayMs ?? 90;
    this._planMaxWait = o.planMaxWaitMs ?? 350;
    this._maxCopies = o.maxWorldCopies ?? 4;
    this._maxPitchExtent = o.maxPitchExtent ?? 6;
    this._restoreOnContextLoss = o.restoreOnContextLoss ?? true;
    // Views and mosaics use the Manifest v4 page pool after the WebGL2 probe succeeds.
    // An explicit false or an unavailable pool disables paged native rendering.
    this._gpuExpr = o.gpuExpr ?? true;
    this._pagedNative = o.pagedNative ?? true;
    this._telemetryCallback = typeof o.onTelemetry === "function" ? o.onTelemetry : null;
    // The access scope (`createRequestContext`). Closing it retires the worker tree and GPU
    // bands, fails the layer and suppresses the context-restore re-add.
    this._requests = null;
    this._requestsOff = null; // set while added or a re-add is pending: an open scope must not retain removed layers
    this._broker = null;
    this._workerGen = 0;
    this._scopeClosed = false;
    this._cancelReAdd = null; // set while a context-restore re-add is pending
    if (o.requests !== undefined && o.requests !== null) {
      if (!isRequestContext(o.requests)) throw new TypeError("`requests` must come from createRequestContext()");
      o.requests.assertOpen();
      this._requests = o.requests;
    }
    this._listeners = new Map();
    this._source = null;
    this._sourceRev = 0; // advanced whenever a source change is accepted, even while context-lost
    const cmap = normalizeColormap(o.colormap ?? o.ramp ?? "viridis", { discrete: o.discrete });
    const rgb = o.rgb !== undefined && o.rgb !== null && o.rgb !== false;
    // RGB strips carry no viewport sketch, so "auto" cannot apply: 8-bit stretch by default.
    const range = normalizeRange(o.range ?? (o.vmin !== undefined ? [o.vmin, o.vmax] : rgb ? RGB_DEFAULT_RANGE : "auto"));
    this._style = {
      rampKind: cmap.rampKind ?? 2, paletteBytes: cmap.paletteBytes, discrete: cmap.discrete,
      colormap: cmap.name, vmin: range.vmin ?? 0, vmax: range.vmax ?? 1,
      resample: normalizeResample(o.filter ?? o.resample ?? "bilinear"),
    };
    // Range intent: manual | awaitingSketch(rev) | provisional(rev, range) | applied(rev, range).
    this._range = range.auto ? { kind: "awaitingSketch", rev: this._sourceRev } : { kind: "manual" };
    this._opacity = 1;
    this.setOpacity(o.opacity ?? 1);
    this._hillshade = normalizeHillshade(DEFAULT_HILLSHADE, o.hillshade ?? { enabled: false });
    this._showMesh = Boolean(o.showMesh);
    this._resetRuntime();
    if (o.url || o.urls || o.sources || o.scenes || o.mosaic) this._source = normalizeSource(o);
    this._composite = o.composite ?? "first-valid";
    const {op} = compositeOptions(this._composite, this._source?.env);
    if (op && (!this._source?.scenes || this._source.rgb)) throw new TypeError("A composite requires a scalar mosaic");
  }

  _resetRuntime() {
    this._cursor = this._cursorModule = null;
    this._state = "detached"; // see LAYER_TRANSITIONS; afterwards written only by _transition()
    this.map = null;
    this._gl = null;
    this._listed = false; // whether the map's style listed this layer when it was added
    this._styleTimer = 0;
    this._styleless = false; // the last look found no style, and none has been set since
    this._worker = null;
    this._renderer = null;
    this._guard = null;
    this._caps = null;
    this._replanOnRestore = false;
    this._epoch = 1;
    this._queue = [];
    this._queueHead = 0;
    this._queuedBytes = 0;
    this._pendingAck = 0;
    this._matrix = null;
    this._viewport = [1, 1];
    this._planTimer = 0;
    this._lastPlanAt = -Infinity;
    this._lastPlan = null;
    this._seq = 0;
    this._viewportId = 0;
    this._planRev = 0; // source revision the latest plan (`_viewportId`) was built for
    this._sketchStamp = null; // { rev, viewportId } of `_t.sketch`
    this._recovery = null; // { epoch, attempt } while replaying after a failed batch
    this._analyticsFails = 0; // consecutive null readAnalytics() failures; not cleared by _noteHealthy()
    this._interruptedBySeries = null; // { seq, viewportId, sourceRev } when a fetching series supersedes the current plan
    this._pendingFetchingSeries = 0; // outstanding fetching inspectSeries() calls
    this._waiters = new Map();
    this._mapHandlers = [];
    this._lastEmit = -Infinity;
    this._stats = null;
    this._claimBudgetExceeded = false;
    this._t = {
      bytesFetched: 0, httpRequests: 0, uploadedBytes: 0, pageTableBytes: 0, uploadedOps: 0, strips: 0, frames: 0, drawFrames: 0,
      repaintsRequested: 0, plans: 0, contextLosses: 0, contextRestores: 0, resyncs: 0, errors: 0,
      lastError: null, lastUploadMs: 0, lastDrawMs: 0, maxUploadBytesPerFrame: 0, done: 0, lastDone: null,
      sketch: null, ifd: null, droppedOps: 0,
    };
    // Network counters of the query in flight (folded into the totals when it completes or is superseded).
    this._run = { bytes: 0, gets: 0 };
    // First paint of the latest plan: `ms` from its post to the first frame that drew its pixels
    // inside the frustum. Until then (or the plan's end) what its query `qid` uploaded is kept,
    // bounded: `strips` and, for a viewport composite, the pixel rectangles of its `patches`.
    this._paint = this._newPaint(0);
  }

  _newPaint(at) {
    return { at, qid: null, ms: null, strips: new StripCoverage(), patches: [] };
  }

  /** The plan's query `qid` may report a first paint (null: nothing may, e.g. after its error). */
  _trackPaint(qid) {
    const paint = this._paint;
    if (paint.qid === qid) return;
    // Another query (a resync's resubmission) re-uploads: the previous one's rows are gone.
    paint.qid = qid;
    paint.strips.clear();
    paint.patches.length = 0;
  }

  /** After a frame that drew: record the plan's first paint if its uploaded pixels are in view. */
  _probePaint(stats, u64, center, drawnAt) {
    const paint = this._paint, r = this._renderer;
    if (paint.ms !== null || paint.qid === null || !(stats.draws > 0)) return;
    if (!paint.strips.size && !paint.patches.length) return;
    let visible = false;
    const grid = r.viewportComposite;
    if (grid && !r.stale) {
      // Drawn once, at the world copy nearest the camera (NativeRenderer.drawComposite).
      const region = frustumRegion(u64, center, []), shift = drawnCopy(grid.bounds, center[0]);
      for (let i = 0; i < paint.patches.length && !visible; i++) {
        const rect = gridRect(grid.bounds, grid.width, grid.height, paint.patches[i]);
        rect[0] += shift;
        rect[2] += shift;
        visible = worldRectMeets(rect, region.at(rect[0], rect[3]));
      }
    } else if (paint.strips.size) {
      const region = frustumRegion(u64, center, stats.copies);
      visible = paint.strips.some(desc => r.stripVisible(desc, region));
    }
    if (!visible) return;
    paint.ms = drawnAt - paint.at;
    paint.strips.clear();
    paint.patches.length = 0;
  }

  // ------------------------------------------------------------------ lifecycle state

  _transition(next) {
    const prev = this._state;
    if (next === prev) return;
    if (!LAYER_TRANSITIONS[prev].includes(next)) {
      throw new Error(`RastergeistLayer "${this.id}": illegal state transition ${prev} -> ${next}`);
    }
    this._state = next;
  }

  get _lost() { return this._state.endsWith("-lost"); }

  get _failed() { return this._state === "failed" || this._state === "failed-lost"; }

  // ------------------------------------------------------------------ events

  /** Subscribe to `ready`, `view`, `progress`, `done`, `styled`, `error`, `telemetry` or `context`. */
  on(event, handler) {
    if (!EVENTS.includes(event)) throw new RangeError(`Unknown event "${event}" (expected ${EVENTS.join(", ")})`);
    if (typeof handler !== "function") throw new TypeError("handler must be a function");
    if (!this._listeners.has(event)) this._listeners.set(event, new Set());
    this._listeners.get(event).add(handler);
    return () => this.off(event, handler);
  }

  off(event, handler) {
    this._listeners.get(event)?.delete(handler);
  }

  _emit(event, payload) {
    for (const fn of [...(this._listeners.get(event) ?? [])]) {
      try { fn(payload); } catch (e) { setTimeout(() => { throw e; }, 0); }
    }
  }

  // ------------------------------------------------------------------ CustomLayerInterface

  onAdd(map, gl) {
    if (this.map) {
      // `setStyle` without a diff drops the layer silently, so it may have left the other map's style.
      const taken = () => new Error(`RastergeistLayer "${this.id}" is already added to a map`);
      if (this.map !== map && !(this._listed && !this._inStyle(this.map))) throw taken();
      // A map refuses an id its style already holds, so this map's style is a new one. The GL context
      // is the same one: keep the worker and tiles.
      if (this.map === map && !this._failed) return;
      this.onRemove(this.map, this._gl);
      if (this.map) throw taken(); // by a listener of that removal
    }
    this._cancelReAdd?.();
    this._resetRuntime();
    this._transition("starting");
    this.map = map;
    this._gl = gl;
    // `onRemove` follows `removeLayer` only: `map.remove()`, `setStyle(null)` and `setStyle` without a diff skip it.
    this._listen("remove", () => this.onRemove(map, gl));
    this._listed = this._inStyle(map);
    if (this._listed) this._watchStyle(map, gl);
    if (!gl || typeof gl.texStorage2D !== "function" || typeof gl.bindVertexArray !== "function") {
      this._fail(new Error("RastergeistLayer requires a WebGL2 context (MapLibre GL JS v3+)"));
      return;
    }
    if (this._requests?.closed) {
      this._fail(new RequestContextClosedError());
      return;
    }
    if (this._requests) {
      // A closing context still calls a subscriber that an earlier one unsubscribed.
      const off = this._requestsOff = this._requests.onClose(() => { if (this._requestsOff === off) this._closeScope(); });
    }
    this._guard = new GLStateGuard(gl);
    try {
      this._caps = this._runProbe();
      if (this._caps.reason) throw new Error(`WebGL2 self-test failed: ${this._caps.reason}`);
      this._createGpu();
    } catch (error) {
      this._fail(error);
      return;
    }
    this._listen("webglcontextlost", () => this._onContextLost());
    this._listen("webglcontextrestored", () => this._onContextRestored());
    this._startWorker();
    this._requestRepaint();
  }

  render(gl, matrixOrOptions) {
    if (!this._renderer || this._lost || this._failed || gl.isContextLost?.()) return;
    const t = this._t;
    t.frames++;
    const worldSize = this.map?.transform?.worldSize ?? (this.map?.getZoom ? 512 * 2 ** this.map.getZoom() : NaN);
    const extracted = extractMatrix(matrixOrOptions, worldSize);
    if (!extracted) return;
    this._projection = extracted.projection;
    this._apiVersion = extracted.version;
    if (extracted.projection !== "mercator") return; // Globe: Mercator meshes would be misplaced.
    const m = extracted.matrix;
    const vp = gl.getParameter(gl.VIEWPORT);
    const width = (vp?.[2] > 0 ? vp[2] : gl.drawingBufferWidth) || 1;
    const height = (vp?.[3] > 0 ? vp[3] : gl.drawingBufferHeight) || 1;
    this._observeCamera(m, width, height);
    const renderer = this._renderer;
    const pending = this._queue.length - this._queueHead;
    if (!pending && !renderer.drawsData) return; // Nothing to do: touch no GL state at all.
    const verify = this._verifyState === true || this._verifyState === "always" ||
      (this._verifyState === "sampled" && (this._guard.checks === 0 || t.drawFrames % 120 === 0));
    let flashing = false;
    const scope = frameGuardScope(renderer, this._queue, this._queueHead, this._uploadBudget.bytes, Boolean(this._source?.scenes));
    const unpainted = this._paint.ms === null;
    let failure = null;
    this._guard.save(scope, verify);
    try {
      if (pending) this._drainUploads();
      if (this._renderer && renderer.drawsData) {
        flashing = this._draw(m, width, height);
        this._noteHealthy(true);
      } else {
        renderer.releaseClaimTarget();
        this._stats = null;
        this._noteHealthy(false);
      }
    } catch (error) {
      failure = error;
    } finally {
      this._guard.restore(verify);
    }
    // Listeners run only now, with MapLibre's GL state back: they may remove the layer or add it again.
    if (failure) this._onRenderError(failure);
    else if (unpainted && this._paint.ms !== null) {
      this._emit("firstPaint", { type: "firstPaint", viewportId: this._viewportId, firstPaintMs: this._paint.ms });
    }
    if (this._renderer !== renderer) return;
    if (this._pendingAck) this._ack();
    const remaining = this._queue.length > this._queueHead;
    if (remaining || flashing) this._requestRepaint();
    // Report the drained state at once: no further frame may come to flush a throttled update.
    if (pending && !remaining) this._emitTelemetry();
    else this._maybeTelemetry();
  }

  onRemove(map, gl) {
    this._cancelReAdd?.();
    if (this._cursor) {
      const a=this._cursor;
      a.x.rg_engine_free(a.handle);
      a.x.rg_free(a.inPtr,a.inCap);
      a.x.rg_free(a.outPtr,a.outCap);
      this._cursor=this._cursorModule=null;
    }
    const lost = Boolean(gl?.isContextLost?.() ?? this._gl?.isContextLost?.());
    const above = lost && this._restoreOnContextLoss && !this._requests?.closed ? this._layersAbove(map) : undefined;
    clearTimeout(this._planTimer);
    clearTimeout(this._styleTimer);
    for (const [type, fn] of this._mapHandlers) map?.off?.(type, fn);
    this._mapHandlers = [];
    this._disposeGpu();
    if (this._guard) { // `getTelemetry()` still reports the counters; the GL context is let go
      const { checks, leaks, lastLeak } = this._guard;
      this._guard = { checks, leaks, lastLeak };
    }
    this._terminateWorker();
    this._queue = [];
    this._queueHead = this._queuedBytes = 0;
    // A failed layer stays failed; a context loss still outstanding stays recorded.
    if (!this._failed && this._state !== "detached") this._transition(this._lost ? "removed-lost" : "removed");
    this.map = null;
    this._gl = null;
    // MapLibre v5 destroys the style on context loss (calling onRemove while the style still lists
    // the layer) and cannot restore custom layers itself. Re-add this layer once the restored style
    // is ready. `removeLayer` and `map.remove()` take the layer out of the style first: no re-add.
    if (above && map?.once) this._scheduleReAdd(map, above);
    else this._releaseScope();
    this._emit("context", { state: "removed" }); // last: a listener may add the layer again
  }

  // ------------------------------------------------------------------ runtime controls

  /** Stream a new COG (`url` string, comma list or array of band URLs). `opts` as in `setSource`. */
  setUrl(url, opts = {}) {
    return this.setSource({ ...opts, url });
  }

  /**
   * Replace the source: `{ url | urls, formula?, env?, rgb?, gamma?, colormap?, range?, filter? }`.
   * Resident tiles of the previous source are evicted; the new one streams immediately.
   */
  setSource(source) {
    // Validate the whole candidate (source, colormap, filter, range) into locals first: a throw
    // leaves the layer exactly as it was.
    const next = normalizeSource(source);
    const spec = source?.composite ?? (next.scenes ? this._composite : "first-valid");
    const {op} = compositeOptions(spec,next.env);
    if (op && (!next.scenes || next.rgb)) throw new TypeError("A composite requires a scalar mosaic");
    const wasRgb = Boolean(this._source?.rgb);
    let colormap = null, resample = null, range = null;
    if (source && typeof source === "object") {
      if (source.colormap !== undefined || source.ramp !== undefined) {
        colormap = this._colormapStyle(source.colormap ?? source.ramp, source);
      }
      if (source.filter !== undefined || source.resample !== undefined) {
        resample = normalizeResample(source.filter ?? source.resample);
      }
      // Range: an explicit `range` wins. Without one, RGB sources stretch [0, 255]; a scalar source
      // keeps the current scalar stretch, or goes "auto" when switching away from RGB.
      if (source.range !== undefined) range = normalizeRange(source.range);
      else if (next.rgb) range = normalizeRange(RGB_DEFAULT_RANGE);
      else if (wasRgb || ["awaitingSketch", "provisional"].includes(this._range.kind)) range = normalizeRange("auto");
    }
    // The relay FIFO includes Rust's page-table commits. Keep it in order when only
    // the formula or stretch changes over the same physical inputs.
    const old = this._source;
    const reuseBands = (this._renderer?.gpuLayer || (old?.scenes && spec !== this._composite)) && old &&
      JSON.stringify(old.scenes ?? old.urls) === JSON.stringify(next.scenes ?? next.urls);
    this._composite = spec;
    this._source = next;
    this._analyticsFails = 0;
    this._claimBudgetExceeded = false;
    this._sourceRev++;
    if (colormap) Object.assign(this._style, colormap);
    if (resample !== null) this._style.resample = resample;
    if (range) this._setRange(next.rgb || !range.auto ? { kind: "manual" } : { kind: "awaitingSketch", rev: this._sourceRev }, range);
    else if (["awaitingSketch", "provisional"].includes(this._range.kind)) this._range = { kind: "awaitingSketch", rev: this._sourceRev };
    this._t.sketch = null;
    this._sketchStamp = null;
    // Queued ops of the old source are obsolete: start a fresh relay epoch (the worker resets its
    // byte window and residency ledger), drop the host cache, then stream the new source.
    // A lost context has no cache or queue, and a resync would wake the suspended worker.
    if (!reuseBands && this._worker && this._state === "ready") this._resync("source changed", false);
    this._plan(true);
    this._requestRepaint();
    return this;
  }

  /** Commit a range intent (`state`) and, for a fixed range, its values. */
  _setRange(state, range) {
    this._range = state;
    if (state.kind === "manual" && !range.auto) Object.assign(this._style, { vmin: range.vmin, vmax: range.vmax });
  }

  /** The sketch of the current source's latest completed plan, or null. */
  _currentSketch() {
    const k = this._sketchStamp;
    return k && k.rev === this._sourceRev && k.viewportId === this._viewportId ? this._t.sketch : null;
  }

  /** A render-scoped worker message belongs to the latest plan of the current source. */
  _isCurrent(m, strict) {
    if (m.epoch !== undefined && m.epoch !== this._epoch) return false;
    if (m.viewportId === undefined) return !strict;
    return m.viewportId === this._viewportId && this._planRev === this._sourceRev;
  }

  /** Replace the per-pixel reduction and replan the current stack. */
  setComposite(spec) {
    const s = this._source;
    if (!s?.scenes) throw new TypeError("setComposite requires a mosaic source");
    return this.setSource({scenes:s.scenes,formula:s.formula,env:s.env,rgb:s.rgb,gamma:s.gamma,composite:spec});
  }

  getComposite() { return structuredClone(this._composite); }

  /** Current source (normalized URLs and expression). */

  getSource() {
    const s = this._source;
    return s && { ...(s.scenes ? {scenes: structuredClone(s.scenes)} : {}), urls: [...s.urls], formula: s.rgb ? null : s.formula, rgb: s.rgb ? [...s.rgb] : null, gamma: s.gamma };
  }

  _colormapStyle(ramp, opts = {}) {
    const c = normalizeColormap(ramp, opts);
    return { rampKind: c.rampKind ?? this._style.rampKind, paletteBytes: c.paletteBytes, discrete: c.discrete, colormap: c.name };
  }

  /** Colormap: a name from `COLORMAPS`, a ramp id, a color list, or a 1024-byte RGBA LUT. */
  setColormap(ramp, opts = {}) {
    Object.assign(this._style, this._colormapStyle(ramp, opts));
    this._sendStyle({ rampKind: this._style.rampKind, paletteBytes: this._style.paletteBytes, discrete: this._style.discrete,
      resample: this._effectiveResample() });
    return this;
  }

  /** Alias of `setColormap`. */
  setRamp(ramp, opts) {
    return this.setColormap(ramp, opts);
  }

  /** Stretch: `setRange(min, max)`, `setRange([min, max])` or `setRange("auto")` (viewport P2–P98). */
  setRange(min, max) {
    const range = normalizeRange(max === undefined ? min : [min, max]);
    if (range.auto) {
      this._setRange({ kind: "awaitingSketch", rev: this._sourceRev }, range);
      // Only a sketch of the current source's latest plan may apply; otherwise wait for its `done`.
      const sketch = this._currentSketch();
      if (sketch) this._applyAutoRange(sketch);
      return this;
    }
    this._setRange({ kind: "manual" }, range);
    if (this._source?.rgb) this._plan(true); // The manifest carries the RGB stretch.
    else this._sendStyle({ vmin: range.vmin, vmax: range.vmax });
    return this;
  }

  /** Layer opacity in [0, 1]; a pure uniform change (no worker round trip, no upload). */
  setOpacity(opacity) {
    const next = typeof opacity === "number" ? opacity : NaN;
    if (!(next >= 0 && next <= 1)) {
      throw new RangeError(`opacity must be a number in [0, 1], received ${typeof opacity === "number" ? opacity : JSON.stringify(opacity) ?? String(opacity)}`);
    }
    if (next !== this._opacity) {
      this._opacity = next;
      this._requestRepaint();
    }
    return this;
  }

  /** `"nearest"` or `"bilinear"` (anisotropic footprint filtering on minification). */
  setFilter(mode) {
    this._style.resample = normalizeResample(mode);
    this._sendStyle({ resample: this._effectiveResample() });
    return this;
  }

  /** Alias of `setFilter`. */
  setResample(mode) {
    return this.setFilter(mode);
  }

  /** Shader hillshade on scalar (R32UI) data: `true`/`false` or `{ enabled, azimuth, altitude, strength, exaggeration }`. */
  setHillshade(options) {
    // An options object without `enabled` keeps the current on/off state.
    this._hillshade = normalizeHillshade(this._hillshade, options);
    this._requestRepaint();
    return this;
  }

  /** Debug overlay of the curved tile meshes and the streaming row frontier. */
  setMeshOverlay(enabled) {
    this._showMesh = Boolean(enabled);
    this._requestRepaint();
    return this;
  }

  /** Current style. */
  getStyle() {
    const s = this._style;
    return {
      colormap: s.colormap, range: [s.vmin, s.vmax],
      autoRange: this._range.kind === "awaitingSketch" || this._range.kind === "provisional",
      filter: filterName(s.resample),
      discrete: s.discrete, opacity: this._opacity, hillshade: { ...this._hillshade }, meshOverlay: this._showMesh,
    };
  }

  /** Read one sample per acquisition. RGB uses the first channel before styling. */
  async inspectSeries(lngLat, scenes, opts = {}) {
    const point = toLngLat(lngLat);
    if (!point || Math.abs(point[1]) > MAX_LAT) throw new RangeError("Expected longitude and Mercator latitude");
    const [x,y] = lonLatTo3857(...point);
    const msg = seriesRequest(x, y, { ...opts, scenes }, this._source?.rgbIrBytes?.[0] ?? this._source?.irBytes);
    if (msg.scenes) resolveSceneUrls(msg.scenes);
    const fetching = msg.fetch !== false;
    if (fetching) this._pendingFetchingSeries++;
    let reply;
    try {
      reply = await this._request(msg, opts.timeoutMs ?? 20000, opts.onSample);
    } finally {
      if (fetching) this._pendingFetchingSeries = Math.max(0, this._pendingFetchingSeries - 1);
      const interrupted = this._interruptedBySeries;
      if (this._pendingFetchingSeries === 0 && interrupted &&
          interrupted.viewportId === this._viewportId && interrupted.sourceRev === this._sourceRev) {
        this._interruptedBySeries = null;
        this._lastPlan = null;
        if (!this._plan(true)) this._requestRepaint();
      }
    }
    if (!reply?.result) throw new Error(reply?.message ?? "Series request did not complete");
    return reply.result;
  }

  /**
   * Value under `{ lng, lat }` / `[lng, lat]`. Resolves `{ value, valid, source, … }` from the texel
   * being drawn (`source: "gpu"`) and the engine's exact readout from its warm cache (`exact`);
   * `null` where nothing is loaded. Never fetches.
   */
  async inspect(lngLat, { timeoutMs = 2000 } = {}) {
    const ll = toLngLat(lngLat);
    if (!ll) throw new TypeError("inspect() takes { lng, lat } or [lng, lat]");
    const [lng, lat] = ll;
    if (Math.abs(lat) > MAX_LAT) return null;
    const [x, y] = lonLatTo3857(lng, lat);
    const gpu = this._lookup(x, y);
    let exact = null;
    if (this._worker && this.ready) {
      const reply = await this._request({ type: "inspect", x, y }, timeoutMs);
      exact = reply?.exact ?? null;
    }
    return composeInspection(lng, lat, x, y, gpu, exact);
  }

  /** Synchronous drawn-texel readout (scalar layers only); `null` where nothing is drawn. */
  inspectRendered(lngLat) {
    const ll = toLngLat(lngLat);
    if (!ll || Math.abs(ll[1]) > MAX_LAT) return null;
    const [x, y] = lonLatTo3857(ll[0], ll[1]);
    const gpu = this._lookup(x, y);
    return composeInspection(ll[0], ll[1], x, y, gpu, null);
  }

  /**
   * Probe the source headers and resolve its footprint as `[[west, south], [east, north]]` (or null).
   * A probe superseded by a newer plan or probe (e.g. the camera moved) rejects at once with
   * `error.superseded === true`.
   */
  async getSourceBounds({ timeoutMs = 20000 } = {}) {
    if (!this._source) return null;
    if (!this._worker || !this.ready) await this._whenReady(timeoutMs);
    const reply = await this._request({ type: "probe", sources: this._source.urls }, timeoutMs);
    // Whatever superseded the probe is already running: re-planning would cut it off.
    if (reply?.superseded) throw Object.assign(new Error(reply.message), { superseded: true });
    this._plan(true); // A probe supersedes the active render.
    if (!reply || reply.type !== "probed") {
      if (reply?.message) throw new Error(reply.message);
      return null;
    }
    const b = reply.bounds?.[0];
    if (!b) return null;
    const [w, s] = mercator3857ToLonLat(b[0], Math.max(-CAP, b[1]));
    const [e, n] = mercator3857ToLonLat(b[2], Math.min(CAP, b[3]));
    return [[w, s], [e, n]];
  }

  /** Fit the map to the source footprint (`map.fitBounds` options pass through). */
  async fitToSource(options = {}) {
    const bounds = await this.getSourceBounds();
    if (bounds && this.map) this.map.fitBounds(bounds, { padding: 40, maxZoom: 16, ...options });
    return bounds;
  }

  /** Snapshot of streaming, upload, GPU and state-hygiene counters. */
  getTelemetry() {
    const t = this._t, r = this._renderer, g = this._guard;
    const pools = r?.pools?.size ? [...r.pools.values()] : r?.pool ? [r.pool] : [];
    let mappedPages = 0, residentPages = 0;
    for (const p of pools) {
      mappedPages += (p.used ?? 0) - (p.parked ?? 0);
      residentPages += p.used ?? 0;
    }
    return {
      state: this._state !== "ready" ? TELEMETRY_STATES[this._state]
        : this._queue.length > this._queueHead ? "uploading" : t.inFlight ? "streaming" : "idle",
      apiVersion: this._apiVersion ?? null,
      projection: this._projection ?? null,
      bytesFetched: t.bytesFetched + this._run.bytes,
      httpRequests: t.httpRequests + this._run.gets,
      mappedPages,
      residentPages,
      // Manifest v4 executor, page pool and page table counters (null unless `pagedNative` is active).
      paged: r?.pagedEnabled ? r.pagedStats : null,
      scenesDrawn: this._stats?.scenesDrawn ?? 0,
      claimTarget: this._claimBudgetExceeded ? "budget-exceeded" : (this._stats?.claimTarget ?? "direct"),
      drawCalls: this._stats?.draws ?? 0,
      instances: this._stats?.instances ?? 0,
      culledCopies: this._stats?.culled ?? 0,
      worldCopies: this._stats ? [...this._stats.copies].sort((a, b) => a - b) : [],
      queuedUploads: this._queue.length - this._queueHead,
      queuedBytes: this._queuedBytes,
      uploadedBytes: t.uploadedBytes,
      pageTableBytes: t.pageTableBytes,
      uploadedOps: t.uploadedOps,
      strips: t.strips,
      maxUploadBytesPerFrame: t.maxUploadBytesPerFrame,
      uploadBudget: { ...this._uploadBudget },
      lastUploadMs: t.lastUploadMs,
      lastDrawMs: t.lastDrawMs,
      firstPaintMs: this._paint.ms,
      gpuBytes: r ? r.gpuBytes : 0,
      gpuBudgetBytes: this._caps?.gpuBudgetBytes ?? null,
      frames: t.frames,
      drawFrames: t.drawFrames,
      repaintsRequested: t.repaintsRequested,
      plans: t.plans,
      ifd: r?.ifd ?? null,
      sketch: t.sketch,
      stateHygiene: {
        checks: g?.checks ?? 0, leaks: g?.leaks ?? 0, lastLeak: g?.lastLeak ?? null,
        ok: (g?.leaks ?? 0) === 0, mode: this._verifyState,
      },
      selfTest: this._caps ? { tested: Boolean(this._caps.tested), df64Verified: Boolean(this._caps.df64Verified),
        tier: this._caps.tier ?? null } : null,
      contextLosses: t.contextLosses,
      contextRestores: t.contextRestores,
      resyncs: t.resyncs,
      errors: t.errors,
      lastError: t.lastError,
    };
  }

  /** True once the worker and WASM engine are ready. */
  get ready() { return this._state === "ready" || this._state === "ready-lost"; }

  // ------------------------------------------------------------------ GPU lifecycle

  /** Self-test under a full-profile guard with clean unpack/pack state. */
  _runProbe() {
    const gl = this._gl;
    return this._guard.run(() => {
      // The probe uploads texels, draws into an FBO, and reads back: MapLibre may have left
      // FLIP_Y / ROW_LENGTH / colorMask / culling / blend / samplers / unpack or pack buffers set.
      this._guard.prepareDraw();
      this._guard.prepareUploads();
      this._guard.prepareReadback();
      gl.activeTexture(gl.TEXTURE0);
      return this._probe(gl);
    }, { full: true, verify: true });
  }

  _probe(gl) {
    let caps;
    if (this._selfTest) {
      // Runs the native renderer's GLSL decode/LUT readback and df64 TwoSum probes on this context.
      caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: Boolean(this._pagedNative) });
    } else {
      // Budget tiering only; no shader probes.
      const maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      caps = { ...NativeRenderer.capabilities(null, {}), maxTextureSize, tested: false, reason: null };
      if (maxTextureSize <= 4096) caps.gpuBudgetBytes = Math.min(caps.gpuBudgetBytes, 32 * 1024 * 1024);
    }
    if (this._gpuBudgetBytes) caps.gpuBudgetBytes = this._gpuBudgetBytes;
    return caps;
  }

  _createGpu() {
    if (!this._pagedActive()) throw Error(this._caps.pagedReason ?? "MapLibre requires a verified GPU page pool");
    this._guard.run(() => {
      // Texture creation binds on the active unit; keep it on a guarded unit (MapLibre may leave TEXTURE3+ active).
      this._gl.activeTexture(this._gl.TEXTURE0);
      this._renderer = new SharedTileRenderer(this._gl, this._caps, new GpuLedger(), { pagedNative: this._pagedActive() });
      if (this._gpuExpr && this._caps.gpuExpr) {
        this._renderer.enableRaw();
        this._renderer.evalLane = (samples,scene) => this._cursorLane(samples,scene.rawLayer);
      }
      this._renderer.byteCap = this._caps.gpuBudgetBytes;
    }, { verify: true });
  }

  /** Whether this layer's renderer executes Manifest v4: asked for, and verified by the self-test. */
  _pagedActive() { return Boolean(this._pagedNative) && this._caps?.pagedNative === true; }

  /** The device limits and probe results the worker's engine plans against. */
  _relayCapabilities() {
    const caps = this._caps;
    const out = { maxTextureSize: caps.maxTextureSize, gpuBudgetBytes: caps.gpuBudgetBytes, tier: caps.tier,
      df64Verified: caps.df64Verified ?? false };
    // A successful probe supplies the limits for the page pool.
    if (this._pagedActive()) Object.assign(out, { pagedNative: true, stackLimit:caps.stackLimit ?? 0, gpuExpr: this._gpuExpr && caps.gpuExpr, rawFixedBytes:this._renderer?.rawPass?.ring.size, maxArrayTextureLayers: caps.maxArrayTextureLayers ?? 0 });
    return out;
  }

  _cursorLane(samples, layer) {
    if (!this._cursor) {
      if (!this._cursorModule) return null;
      const wasm = new WebAssembly.Instance(this._cursorModule).exports;
      this._cursor = new Abi(wasm, wasm.rg_engine_new(0,1));
    }
    const abi = this._cursor;
    if (abi.layer !== layer) {
      const bytes = layer.wire;
      const ptr = abi.x.rg_alloc(bytes.length);
      try {
        new Uint8Array(abi.memory.buffer,ptr,bytes.length).set(bytes);
        if (abi.x.rg_cursor_layer(abi.handle,1,ptr,bytes.length)<0) throw Error("Invalid cursor expression");
        abi.layer = layer;
      } finally { abi.x.rg_free(ptr,bytes.length); }
    }
    return abi.evalLane(1,samples);
  }

  _disposeGpu() {
    const r = this._renderer;
    this._renderer = null;
    if (!r) return;
    if (this._gl?.isContextLost?.()) return; // Objects died with the context; drop the references.
    this._guard.run(() => r.dispose());
  }

  _onContextLost() {
    if (this._lost) return;
    this._transition(`${this._state}-lost`);
    this._epoch++; // In-flight relay batches belong to the dead context.
    this._renderer = null;
    this._queue = [];
    this._queueHead = this._queuedBytes = this._pendingAck = 0;
    this._t.inFlight = false;
    this._t.contextLosses++;
    this._post({ type: "relaySuspend" }); // No frames, so no acks: stop streaming until the resync.
    this._emit("context", { state: "lost" });
    this._emitTelemetry();
  }

  _onContextRestored() {
    if (!this._lost || !this.map) return;
    this._transition(this._state.slice(0, -"-lost".length));
    try {
      // A restored context may come back on a different driver path: re-run the GLSL self-test.
      this._caps = { ...this._caps, ...this._runProbe() };
      if (this._caps.reason) throw new Error(`WebGL2 self-test failed after restore: ${this._caps.reason}`);
      this._createGpu();
    } catch (error) {
      this._fail(error);
      return;
    }
    this._t.contextRestores++;
    this._analyticsFails = 0;
    // A plan refused while lost means the worker's last query is stale: send a new one instead.
    const replan = this._replanOnRestore;
    this._replanOnRestore = false;
    this._resync("context restored", !replan);
    if (replan) this._plan(true);
    this._emit("context", { state: "restored" });
    this._requestRepaint();
  }

  /** The bound access scope closed: fence and retire the worker tree, release GPU bands, fail. */
  _closeScope() {
    if (this._scopeClosed) return;
    this._scopeClosed = true;
    this._cancelReAdd?.();
    this._post({ type: "closeScope", scopeId: this._requests?.scopeId });
    clearTimeout(this._planTimer);
    if (this._state !== "detached" && !this._failed) this._fail(new RequestContextClosedError());
    else this._terminateWorker();
    this._disposeGpu();
  }

  _releaseScope() {
    this._requestsOff?.();
    this._requestsOff = null;
  }

  /** `above`: ids of the layers that were above this one, nearest first. */
  _scheduleReAdd(map, above) {
    let awaited = "webglcontextrestored";
    const readd = () => {
      if (this._cancelReAdd !== cancel) return; // cancelled by an earlier listener of this very event
      // The restore reloads the style JSON, which is all `addLayer` needs. `isStyleLoaded()` stays
      // false until every source's tiles are in, and no `styledata` announces that.
      if (awaited !== "style.load" && map.isStyleLoaded && !map.isStyleLoaded()) {
        map.once(awaited = "style.load", readd);
        return;
      }
      cancel();
      if (this._scopeClosed || this._requests?.closed) return;
      try {
        if (map.getLayer?.(this.id)) return; // the app put another layer in its place
        // Other custom layers may not be back yet: go below the nearest layer that is. Each one that
        // re-adds itself this way ends up in its old position, whichever comes first.
        const t = this._t; // onAdd() replaces it
        map.addLayer(this, above.find((id) => map.getLayer?.(id)));
        if (this._t === t) throw new Error("the map refused the layer"); // it fires "error" and returns
        if (this._failed) return; // reported by onAdd(), and perhaps removed by the app since
        this._t.contextRestores++;
        this._analyticsFails = 0;
      } catch (error) {
        this._emit("error", { message: `Re-adding after context restore failed: ${error.message}`, error, fatal: true });
      }
    };
    const cancel = this._cancelReAdd = () => {
      if (this._cancelReAdd !== cancel) return; // as in `readd`
      map.off?.(awaited, readd);
      map.off?.("remove", cancel);
      this._cancelReAdd = null;
      this._releaseScope();
    };
    map.once(awaited, readd);
    map.once("remove", cancel);
  }

  /** Ids of the layers above this one, nearest first, or undefined when the map's style no longer lists this one. */
  _layersAbove(map) {
    try {
      const order = map.getLayersOrder?.() ?? map.style?._order ?? map.getStyle?.()?.layers?.map((l) => l.id) ?? [];
      const i = order.indexOf(this.id);
      return i >= 0 ? order.slice(i + 1) : undefined;
    } catch {
      return undefined; // no style: the map was removed
    }
  }

  /** Whether the map's current style draws this very instance. */
  _inStyle(map) {
    try {
      return map.getLayer(this.id)?.implementation === this;
    } catch {
      return false; // no style
    }
  }

  /**
   * Remove the layer once a style that replaced its own without a diff has loaded without it, or has
   * failed to load. The verdict waits for a microtask: the app may re-add the layer from a
   * `style.load` listener, or load another style from an `error` one. MapLibre fires no event at all
   * for `setStyle(null)`: `_checkStyle` looks for that.
   */
  _watchStyle(map, gl) {
    const failure = ["error", null]; // its listener, while a style is loading; onRemove() drops it too
    const settle = () => {
      map.off("error", failure[1]);
      failure[1] = null;
      queueMicrotask(() => {
        if (this._mapHandlers.includes(failure) && !failure[1] && !this._inStyle(map)) this.onRemove(map, gl);
      });
    };
    this._mapHandlers.push(failure);
    this._styleTimer = scheduleStyleCheck(new WeakRef(this));
    this._listen("style.load", settle);
    this._listen("styledataloading", () => {
      this._styleless = false;
      map.off("error", failure[1]);
      const failed = failure[1] = (event) => {
        if (failure[1] !== failed) return; // an earlier listener of this very event loads another style
        settle();
        // MapLibre logs an error only when nobody listens: do not hide this one.
        if (map.listens && !map.listens("error")) console.error(event.error);
      };
      map.on("error", failed);
    });
  }

  /**
   * Remove the layer from a map that has had no style for two looks in a row. An app that clears the
   * style to set another one thus has at least STYLE_CHECK_MS to do so; then `_watchStyle` decides.
   */
  _checkStyle(ref) {
    let none;
    try {
      none = !this.map.getLayer(this.id) && Boolean(this.map.isStyleLoaded) && this.map.isStyleLoaded() === undefined;
    } catch {
      none = true; // MapLibre 4 and 5: `getLayer` throws without a style, but not while one is loading
    }
    if (none && this._styleless) {
      this.onRemove(this.map, this._gl);
      return;
    }
    this._styleless = none;
    this._styleTimer = scheduleStyleCheck(ref);
  }

  _listen(type, fn) {
    if (!this.map?.on) return;
    // MapLibre still calls a listener that an earlier one of the very same event removed.
    const entry = [type, () => { if (this._mapHandlers.includes(entry)) fn(); }];
    this.map.on(...entry);
    this._mapHandlers.push(entry);
  }

  _fail(error) {
    this._transition(this._lost ? "failed-lost" : "failed");
    // Nothing will be drawn or acknowledged again: stop the worker before listeners run.
    clearTimeout(this._planTimer);
    this._terminateWorker();
    this._queue = [];
    this._queueHead = this._queuedBytes = this._pendingAck = 0;
    this._t.inFlight = false;
    this._t.errors++;
    this._t.lastError = error.message;
    this._emit("error", { message: error.message, error, fatal: true });
    this._emitTelemetry();
  }

  _onRenderError(error) {
    this._t.errors++;
    this._t.lastError = error.message;
    const renderer = this._renderer;
    this._emit("error", { message: error.message, error, fatal: false });
    if (this._renderer !== renderer) return; // a listener removed the layer: nothing to recover
    // A replayed manifest alone cannot reset the attempt count (see `_noteHealthy`).
    // Consecutive null analytics readbacks are tracked separately so drawing composite pixels
    // between failures cannot reset the retry counter indefinitely.
    if (error?.analyticsReadback) this._analyticsFails++;
    const attempt = Math.max((this._recovery?.attempt ?? 0) + 1, this._analyticsFails);
    if (attempt > 3) {
      this._fail(new Error(`Tile cache could not be resynchronized: ${error.message}`));
      return;
    }
    // A failed command leaves the cache in an unknown state: rebuild from the worker.
    this._queue = [];
    this._queueHead = this._queuedBytes = 0;
    this._resync(error.message);
    this._recovery = { epoch: this._epoch, attempt };
  }

  /**
   * Start a new relay epoch: queued and in-flight ops of the old epoch are dropped (the worker
   * resets its in-flight byte window, so no acks are owed) and the worker restarts from an empty
   * residency ledger. `resubmit` re-runs its last query; `false` when the caller posts a new one.
   */
  _resync(reason, resubmit = true) {
    this._recovery = null; // a deliberate resync (source change, context restore) is not a retry
    this._interruptedBySeries = null;
    this._epoch++;
    this._queue = [];
    this._queueHead = this._queuedBytes = this._pendingAck = 0;
    if (!resubmit) this._t.inFlight = false;
    this._t.resyncs++;
    this._t.lastResync = reason;
    const r = this._renderer, gl = this._gl;
    if (r && r.holdsResidency && gl && !gl.isContextLost?.()) this._guard.run(() => r.clear());
    // The capabilities ride along: a restored context may have come back with other limits,
    // and the engine sizes its GPU budget/tier (and page pool when paged) before it plans again.
    const resync = { type: "relayResync", epoch: this._epoch, resubmit };
    if (this._caps) resync.capabilities = this._relayCapabilities();
    this._post(resync);
  }

  // ------------------------------------------------------------------ uploads (bounded per frame)

  _drainUploads() {
    const start = performance.now(), budget = this._uploadBudget;
    const renderer = this._renderer, gl = this._gl;
    this._guard.prepareUploads();
    gl.activeTexture(gl.TEXTURE0);
    // `bytes` is charged to the budget (a pool allocation included); `wire` is what was uploaded.
    let bytes = 0, wire = 0, ops = 0, sawPixels = false;
    while (this._queueHead < this._queue.length) {
      if (ops > 0 && (bytes >= budget.bytes || performance.now() - start >= budget.ms)) break;
      const item = this._queue[this._queueHead];
      if (ops > 0 && item.cost + bytes > budget.bytes) break;
      this._queue[this._queueHead++] = undefined;
      this._queuedBytes -= item.cost;
      this._pendingAck += item.wire;
      if (item.op.op === "stackAnalytics") {
        const {query, request, address} = item.op;
        const [tile, first, rows, width] = request;
        let words;
        this._guard.prepareReadback();
        try {
          words = renderer.readAnalytics(address, first, width, rows);
        } finally {
          this._guard.prepareUploads();
        }
        if (!words) throw Object.assign(new Error("Analytics readback failed"), { analyticsReadback: true });
        this._analyticsFails = 0;
        this._post({type:"stackAnalytics",epoch:this._epoch,query,tile,first,words}, [words.buffer]);
      } else {
        const applied = renderer.apply(item.op), paint = this._paint;
        // Only the latest plan's own query counts: a superseded plan's straggler does not.
        if (paint.ms === null && paint.qid !== null && applied) {
          if (item.op.op === "strip" && item.op.desc[0] === paint.qid) paint.strips.add(item.op.desc);
          else if (item.op.op === "compositePatch" && item.op.query === paint.qid) keepNewest(paint.patches, item.op.rect);
        }
      }
      if (item.op.op === "strip") this._t.strips++;
      if (item.op.op === "strip" || item.op.op === "compositePatch") sawPixels = true;
      bytes += item.cost;
      wire += item.wire;
      ops++;
    }
    if (this._queueHead === this._queue.length) {
      this._queue = [];
      this._queueHead = 0;
    } else if (this._queueHead > 1024) {
      this._queue = this._queue.slice(this._queueHead);
      this._queueHead = 0;
    }
    const rec = this._recovery;
    if (sawPixels && rec && rec.epoch === this._epoch) rec.sawPixels = true;
    const t = this._t;
    // The page table rows the ops changed go up here, once, before the frame's draw.
    t.pageTableBytes += renderer.flushPages();
    t.uploadedBytes += wire;
    t.uploadedOps += ops;
    t.maxUploadBytesPerFrame = Math.max(t.maxUploadBytesPerFrame, bytes);
    t.lastUploadMs = performance.now() - start;
  }

  /** A drained replay needs drawn pixels or confirmation that the current plan emitted none. */
  _noteHealthy(drew) {
    const rec = this._recovery;
    if (!rec || rec.epoch !== this._epoch || this._queueHead < this._queue.length) return;
    if ((drew && rec.sawPixels) || rec.emptyViewportId === this._viewportId) this._recovery = null;
  }

  _draw(m, width, height) {
    const start = performance.now();
    const view = visibleBounds3857(m, width, height, { maxExtent: this._maxPitchExtent });
    if (!view) return false;
    const center = view.center;
    const u64 = relativeMatrix(m, center);
    const h = this._hillshade;
    this._guard.prepareDraw();
    const stats = this._renderer.drawLayer({
      u64, u32: Float32Array.from(u64), center,
      // Every copy within ±maxWorldCopies is frustum-culled in clip space; the planner's
      // horizon-clamped bounds must not hide far copies at 75–85° pitch.
      x0: -Infinity, x1: Infinity,
      opacity: this._opacity,
      hillshade: h,
      light: lightVector(h.azimuth, h.altitude),
      showMesh: this._showMesh,
      maxCopies: this.map?.getRenderWorldCopies?.() === false ? -1 : this._maxCopies,
    });
    // The frame's draw ends here: the first-paint probes below are not part of its time.
    const drawnAt = performance.now();
    this._stats = stats;
    this._t.drawFrames++;
    this._t.lastDrawMs = drawnAt - start;
    this._probePaint(stats, u64, center, drawnAt);
    return stats.flashing || (this._renderer.drawsPaged && this._renderer.gpuLayer && this._renderer.rawPass.pending);
  }

  _lookup(x, y) {
    const r = this._renderer;
    if (!r || this._lost || this._composite !== "first-valid") return null;
    if (!r.pagedView && !r.viewportComposite) return r.lookup(x, y);
    if (r.gpuLayer) return r.lookup(x, y);
    // The evaluated scalar path reads the texture through the read framebuffer.
    return this._guard.run(() => {
      this._guard.prepareReadback();
      return r.lookup(x, y);
    }, { full: true });
  }

  // ------------------------------------------------------------------ camera → planner

  _observeCamera(m, width, height) {
    if (width === this._viewport[0] && height === this._viewport[1] &&
        this._matrix && m.every((v, i) => v === this._matrix[i])) return;
    // extractMatrix gives us an owned copy, even if MapLibre reuses its input.
    this._matrix = m;
    this._viewport = [width, height];
    clearTimeout(this._planTimer);
    this._planTimer = 0;
    if (coversCamera(this._lastPlan, m, width, height)) return;
    const remaining = this._planMaxWait - (performance.now() - this._lastPlanAt);
    const wait = Math.max(0, Math.min(this._planDelay, remaining));
    this._planTimer = setTimeout(() => this._plan(), wait);
  }

  /** Submit the worker query for the latest camera (`force` re-submits even when unchanged). */
  _plan(force = false) {
    clearTimeout(this._planTimer);
    this._planTimer = 0;
    if (this._lost) this._replanOnRestore = true;
    if (this._state !== "ready" || !this._source || !this._matrix) return false;
    const [width, height] = this._viewport;
    if (!force && coversCamera(this._lastPlan, this._matrix, width, height)) return false;
    const plan = planViewport(this._matrix, width, height, { maxExtent: this._maxPitchExtent });
    if (!plan) return false;
    const boundsKey = this._pagedActive() ? null : plan.bounds.map(v => v.toFixed(3)).join(",") + `/${plan.width}x${plan.height}`;
    const last = this._lastPlan;
    const camera = { ...plannedCamera(this._matrix, width, height), boundsKey };
    // The same worker query as the last plan: only its camera moves, unless that plan failed.
    if (!force && last && boundsKey !== null && boundsKey === last.boundsKey && last.status !== "failed") {
      this._lastPlan = { ...camera, status: last.status };
      return false;
    }
    // The submitted camera and how far its query got:
    //   "posted"  sent to the worker    "viewed"  its first manifest arrived (`nativeView`)
    //   "done"    completed             "failed"  the worker reported an error for it
    this._lastPlan = { ...camera, status: "posted" };
    this._planRev = this._sourceRev;
    this._lastPlanAt = performance.now();
    this._paint = this._newPaint(this._lastPlanAt);
    const s = this._source, st = this._style;
    const msg = {
      type: s.scenes ? "nativeMosaic3857" : "nativeTiles3857",
      ...(s.scenes ? {scenes:s.scenes,claimSize:[width,height]} : {}),
      sources: s.urls,
      ...(s.scenes && this._composite !== "first-valid" ? {composite:compositeOptions(this._composite,s.env)} : {}),
      irBytes: s.irBytes,
      bounds: plan.bounds,
      width: plan.width,
      height: plan.height,
      dpr: globalThis.devicePixelRatio ?? 1,
      rampKind: st.rampKind,
      vmin: st.vmin,
      vmax: st.vmax,
      resample: this._effectiveResample(),
      discrete: st.discrete,
      arenaBytes: this._arenaBytes,
      bandRows: 16,
      mesh: false,
      slowMo: "off",
      viewportId: ++this._viewportId,
    };
    if (this._pagedActive()) msg.projection = { width, height, matrix: Array.from(this._matrix) };
    if (st.paletteBytes) msg.paletteBytes = st.paletteBytes;
    if (s.rgb) {
      msg.rgbIrBytes = s.rgbIrBytes;
      msg.gamma = s.gamma;
      msg.discrete = false;
      delete msg.irBytes;
      delete msg.paletteBytes;
    }
    this._interruptedBySeries = null;
    this._analyticsFails = 0;
    this._foldRun();
    this._t.plans++;
    this._t.inFlight = true;
    this._t.plan = { bounds: plan.bounds, width: plan.width, height: plan.height, resolution: plan.resolution };
    this._post(msg);
    return true;
  }

  _foldRun() {
    this._t.bytesFetched += this._run.bytes;
    this._t.httpRequests += this._run.gets;
    this._run = { bytes: 0, gets: 0 };
  }

  _effectiveResample() {
    return this._style.discrete && !this._source?.rgb ? 0 : this._style.resample;
  }

  _sendStyle(patch) {
    if (this.ready) this._post({ type: "nativeStyle", style: patch });
    this._requestRepaint();
  }

  _applyAutoRange(sketch) {
    if (!sketch?.valid || !(sketch.p2 < sketch.p98)) return false;
    this._style.vmin = sketch.p2;
    this._style.vmax = sketch.p98;
    this._range = { kind: "applied", rev: this._sourceRev, range: [sketch.p2, sketch.p98] };
    this._sendStyle({ vmin: sketch.p2, vmax: sketch.p98 });
    return true;
  }

  // ------------------------------------------------------------------ worker

  /**
   * The default branch must stay a literal `new Worker(new URL(...), { type: "module" })`:
   * Vite, Webpack 5 and Turbopack only bundle workers written exactly that way.
   */
  _spawnWorker() {
    if (this._workerFactory) {
      // String() keeps bundlers from emitting a second, unbundled copy of the worker.
      return this._workerFactory(this._workerUrl ?? new URL("../host/worker.js", String(import.meta.url)));
    }
    if (this._workerUrl) return new Worker(this._workerUrl, { type: "module" });
    return new Worker(new URL("../host/worker.js", import.meta.url), { type: "module" });
  }

  _startWorker() {
    let worker;
    try {
      worker = this._spawnWorker();
    } catch (error) {
      this._fail(error);
      return;
    }
    this._worker = worker;
    worker.onmessage = (ev) => this._onWorkerMessage(ev.data);
    worker.onerror = (e) => {
      e?.preventDefault?.();
      this._fail(new Error("Rastergeist worker error: " + (e?.message ?? e)));
    };
    const init = { type: "init", relay: true, epoch: this._epoch, relayWindow: this._relayWindow,
      capabilities: this._relayCapabilities() };
    Object.assign(init,this._decodeBridge.options);
    if (globalThis.document) init.deviceProfile = {
      hardwareConcurrency: navigator.hardwareConcurrency, deviceMemory: navigator.deviceMemory,
      mobile: navigator.userAgentData?.mobile, coarse: globalThis.matchMedia?.("(pointer: coarse)").matches,
    };
    init.gpuExpr = this._gpuExpr;
    init.pagedNative = this._pagedNative;
    if (this._requests && !this._requests.closed) {
      init.scope = this._requests.wire();
      // Request hooks run on this thread; each worker incarnation gets its own broker port, so a
      // replaced worker's late calls are ignored.
      this._broker?.close();
      this._broker = this._requests.openBroker({ workerGen: ++this._workerGen });
      init.workerGen = this._workerGen;
      init.requestPort = this._broker.port;
      worker.postMessage(init, [init.requestPort]);
    } else {
      worker.postMessage(init);
    }
  }

  _terminateWorker() {
    this._decodeBridge.close();
    this._broker?.close();
    this._broker = null;
    if (this._worker) {
      this._worker.onmessage = null;
      this._worker.onerror = null;
      this._worker.terminate();
      this._worker = null;
    }
    for (const w of this._waiters.values()) {
      clearTimeout(w.timer);
      w.resolve?.(null); // a tombstone has nobody left to answer
    }
    this._waiters.clear();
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

  _post(msg, transfer) {
    if (!this._worker || (this._requests?.closed && msg?.type !== "closeScope")) return false;
    if (transfer) this._worker.postMessage(msg, transfer);
    else this._worker.postMessage(msg);
    return true;
  }

  _request(msg, timeoutMs, onSample) {
    if (!this._worker) return Promise.resolve(null);
    const seq = ++this._seq;
    const viewportId = this._viewportId;
    const sourceRev = this._sourceRev;
    return new Promise((resolve) => {
      const timer = timeoutMs > 0 ? setTimeout(() => {
        const waiter = this._waiters.get(seq);
        if (!this._waiters.delete(seq)) return;
        if (msg.type === "inspectSeries") {
          // A fetching series supersedes the render in the worker. If its `seriesStarted` was
          // seen, inspectSeries() re-plans as it settles. If not, that message (or the reply
          // ending the series) may still be on its way: leave a tombstone so it restarts the
          // tile stream instead of finding nobody to tell.
          if (this._post({type:"cancelSeries",seq}) && msg.fetch !== false && !waiter.started) {
            this._waiters.set(seq, { tombstone: true, viewportId, sourceRev });
          }
        }
        if (msg.type === "probe") this._post({ type: "cancelProbe", seq });
        resolve(null);
      }, timeoutMs) : 0;
      const fetching = msg.type === "inspectSeries" && msg.fetch !== false;
      this._waiters.set(seq, { resolve, timer, onSample, viewportId, sourceRev, fetching });
      this._post({ ...msg, seq });
    });
  }

  /**
   * A late `seriesStarted` / `seriesError` / `inspectedSeries` of a fetching series that already
   * timed out: nothing awaits it, but the series may have superseded the plan in the worker.
   * Re-plan if that plan is still the latest; a newer plan or source has replaced it otherwise.
   */
  _recoverFromSeries(seq, tombstone) {
    this._waiters.delete(seq);
    if (tombstone.viewportId !== this._viewportId || tombstone.sourceRev !== this._sourceRev) return;
    if (this._pendingFetchingSeries > 0) {
      this._t.inFlight = false;
      if (!this._interruptedBySeries) {
        this._interruptedBySeries = { seq, viewportId: tombstone.viewportId, sourceRev: tombstone.sourceRev };
      }
      return;
    }
    this._lastPlan = null;
    if (!this._plan(true)) this._requestRepaint();
  }

  /** Record how far the latest plan's query got (see `_plan`). */
  _markPlan(status) {
    if (this._lastPlan) this._lastPlan = { ...this._lastPlan, status };
  }

  _whenReady(timeoutMs) {
    if (this.ready) return Promise.resolve(true);
    if (this._failed) return Promise.resolve(false);
    return new Promise((resolve) => {
      const done = (ok) => { clearTimeout(timer); off(); offErr(); resolve(ok); };
      const timer = setTimeout(() => done(false), timeoutMs);
      const off = this.on("ready", () => done(true));
      const offErr = this.on("error", (e) => { if (e?.fatal) done(false); });
    });
  }

  _ack() {
    this._post({ type: "relayAck", epoch: this._epoch, bytes: this._pendingAck });
    this._pendingAck = 0;
  }

  _onWorkerMessage(m) {
    if (!m || typeof m !== "object" || !this.map || this._scopeClosed) return;
    const t = this._t;
    if (this._decodeBridge.handle(m,this._worker)) return;
    switch (m.type) {
      case "ready":
        this._cursorModule = m.cursorModule;
        if (this._state === "starting") this._transition("ready");
        else if (this._state === "starting-lost") this._transition("ready-lost");
        this._emit("ready", { renderer: m.renderer, capabilities: this._caps });
        this._plan(true);
        break;
      case "relay": {
        if (m.epoch !== this._epoch || this._lost || !this._renderer) {
          t.droppedOps += m.ops.length;
          return;
        }
        for (const op of m.ops) {
          const cost = SharedTileRenderer.cost(op);
          this._queue.push({ op, cost, wire: SharedTileRenderer.wireBytes(op) });
          this._queuedBytes += cost;
        }
        this._requestRepaint();
        break;
      }
      case "nativeView":
        if (!this._isCurrent(m, true)) return; // superseded plan or source
        this._claimBudgetExceeded = false;
        this._trackPaint(m.qid ?? null);
        this._markPlan("viewed");
        t.inFlight = true;
        this._emit("view", { type: "nativeView", viewportId: m.viewportId, rowStreaming: m.rowStreaming, proof: m.proof });
        break;
      case "progress":
        if (!this._isCurrent(m, false)) return;
        this._run = { bytes: m.bytesIn ?? this._run.bytes, gets: m.httpGets ?? this._run.gets };
        this._emit("progress", m);
        break;
      case "provisionalStretch": {
        if (!this._isCurrent(m, true) || this._range.kind !== "awaitingSketch" || this._range.rev !== this._sourceRev ||
            !Number.isFinite(m.p02) || !Number.isFinite(m.p98) || !(m.p02 < m.p98)) return;
        this._range = { kind: "provisional", rev: this._sourceRev, range: [m.p02, m.p98] };
        this._style.vmin = m.p02;
        this._style.vmax = m.p98;
        this._sendStyle({ vmin: m.p02, vmax: m.p98 });
        break;
      }
      case "done": {
        // A late result must neither end the current plan nor restretch it.
        if (!this._isCurrent(m, true)) return;
        // Resubmission reuses viewportId. Only an epoch-tagged completion proves an empty replay.
        if (this._recovery && m.epoch === this._epoch && m.stripBytes === 0) {
          this._recovery.emptyViewportId = m.viewportId;
          this._noteHealthy(false);
        }
        t.done++;
        t.inFlight = false;
        this._markPlan("done");
        this._run = { bytes: m.totalBytesIn ?? this._run.bytes, gets: m.httpGets ?? this._run.gets };
        this._interruptedBySeries = null;
        this._foldRun();
        t.lastDone = { elapsedMs: m.elapsedMs, firstEmitMs: m.firstEmitMs, httpGets: m.httpGets, bytes: m.totalBytesIn,
          ifd: m.stats?.resolvedIfd ?? null };
        if (m.sketch) {
          t.sketch = { ...m.sketch, bins: [...(m.sketch.bins ?? [])], rampColors: m.rampColors ?? [] };
          this._sketchStamp = { rev: this._sourceRev, viewportId: m.viewportId };
          const r = this._range;
          if (["awaitingSketch", "provisional"].includes(r.kind) && r.rev === this._sourceRev) this._applyAutoRange(m.sketch);
        }
        this._emit("done", m);
        this._emitTelemetry();
        break;
      }
      case "mode":
        break; // A relayed host has no screen-patch fallback (the worker reports an error instead).
      case "nativeStyled":
        // Refused before the first plan: the next plan carries the style.
        if (m.applied === false) return;
        if (!this._isCurrent(m, false)) return;
        if (t.sketch && m.bins) t.sketch = { ...t.sketch, bins: [...m.bins], rampColors: m.rampColors ?? t.sketch.rampColors };
        this._emit("styled", m);
        break;
      case "seriesStarted": {
        const waiter = this._waiters.get(m.seq);
        if (!waiter) break;
        if (waiter.tombstone) { this._recoverFromSeries(m.seq, waiter); break; }
        waiter.started = true;
        if (waiter.viewportId === this._viewportId && waiter.sourceRev === this._sourceRev) {
          t.inFlight = false;
          this._interruptedBySeries = { seq: m.seq, viewportId: waiter.viewportId, sourceRev: waiter.sourceRev };
        }
        break;
      }
      case "seriesSample": {
        const waiter = this._waiters.get(m.seq);
        if (waiter?.tombstone) return;
        try { waiter?.onSample?.(m.sample); }
        catch (error) {
          this._waiters.delete(m.seq);
          clearTimeout(waiter.timer);
          this._post({type:"cancelSeries", seq:m.seq});
          waiter.resolve({message:String(error)});
        }
        return;
      }
      case "inspectedSeries":
      case "seriesError":
      case "inspected":
      case "probed":
      case "probeError": {
        const w = this._waiters.get(m.seq);
        if (!w) return;
        if (w.tombstone) { this._recoverFromSeries(m.seq, w); break; }
        // A fetching series refused after retiring the active render reports `seriesError`
        // without `seriesStarted`: mark the plan interrupted so `inspectSeries()`'s finally
        // re-plans once no fetching series remain.
        if (m.type === "seriesError" && w.fetching && !w.started &&
            w.viewportId === this._viewportId && w.sourceRev === this._sourceRev &&
            (t.inFlight || (this._lastPlan !== null && this._lastPlan.status !== "done" && this._lastPlan.status !== "failed"))) {
          t.inFlight = false;
          this._interruptedBySeries = { seq: m.seq, viewportId: w.viewportId, sourceRev: w.sourceRev };
        }
        this._waiters.delete(m.seq);
        clearTimeout(w.timer);
        w.resolve(m);
        break;
      }
      case "requestError":
        // A redacted network diagnostic: stale plans' reports are dropped, not surfaced.
        if (m.viewportId !== undefined && !this._isCurrent(m, true)) return;
        if (m.error) this._emit("requestError", m.error);
        break;
      case "packInstalled":
      case "packError":
        this._emit(m.type, m);
        break;
      case "statsError":
        // Unscoped: `attachBlockStats` failed. Scoped: one plan's viewport statistics did.
        if (m.viewportId !== undefined && !this._isCurrent(m, true)) return;
        this._emit("statsError", m);
        break;
      case "error":
        // Errors without a viewportId (worker init) belong to no plan and always surface.
        if (m.viewportId !== undefined && !this._isCurrent(m, true)) return;
        // A pre-ready failure (relay/WASM startup) or an explicit fatal one is terminal.
        if (m.viewportId === undefined && (m.fatal === true || this._state === "starting" || this._state === "starting-lost")) {
          this._fail(new Error(m.message));
          return;
        }
        t.errors++;
        t.inFlight = false;
        t.lastError = m.message;
        if (m.viewportId !== undefined) {
          this._trackPaint(null); // a failed plan paints nothing more
          this._markPlan("failed");
        }
        this._claimBudgetExceeded = m.claimTarget === "budget-exceeded";
        this._emit("error", { message: m.message, fatal: false });
        this._emitTelemetry();
        break;
      default:
        break;
    }
  }

  // ------------------------------------------------------------------ repaint & telemetry

  _requestRepaint() {
    if (!this.map || this._lost || this._failed) return;
    this._t.repaintsRequested++;
    this.map.triggerRepaint();
  }

  _maybeTelemetry() {
    const now = performance.now();
    if (now - this._lastEmit < TELEMETRY_INTERVAL_MS) return;
    this._emitTelemetry(now);
  }

  _emitTelemetry(now = performance.now()) {
    if (!this._telemetryCallback && !this._listeners.get("telemetry")?.size) return;
    this._lastEmit = now;
    const snapshot = this.getTelemetry();
    if (this._telemetryCallback) {
      try { this._telemetryCallback(snapshot); } catch (e) { setTimeout(() => { throw e; }, 0); }
    }
    this._emit("telemetry", snapshot);
  }
}

function composeInspection(lng, lat, x, y, gpu, exact) {
  if (!gpu && !exact) return null;
  const primary = gpu ?? exact;
  return {
    lng, lat, x, y,
    source: gpu ? "gpu" : "engine",
    kind: gpu ? (gpu.rgb ? "rgb" : "scalar") : exact.kind,
    valid: Boolean(primary.valid),
    value: primary.valid ? primary.value : NaN,
    rgb: gpu?.rgb ?? exact?.rgb ?? null,
    rgba: gpu?.rgba ?? exact?.rgba ?? null,
    ifd: primary.ifd ?? null,
    tile: gpu ? { tx: gpu.tx, ty: gpu.ty, col: gpu.col, row: gpu.row } : null,
    gpu: gpu ?? null,
    exact: exact ?? null,
  };
}

/** Convenience factory: `createRastergeistLayer({ id, url, … })`. */
export function createRastergeistLayer(options) {
  return new RastergeistLayer(options);
}

export default RastergeistLayer;
