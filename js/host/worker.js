// Rastergeist raw-WASM Web Worker host (zero wasm-bindgen, zero frameworks).
// Supports both aligned queries (`run`) and continuous Web Mercator EPSG:3857 slippy-map
// queries (`viewport3857` / `xyzTile`) with dual-texture WebGL2 compositing (no blank flashes
// on pan/zoom, instant 60fps camera transforms while new patches stream in!).

import { sampleSize, sampleBins, readGrid, summarizeGrid } from "./gl/viewport_stats.js";
import { NativeRenderer } from "./gl_native.js";
import * as pixelViewMod from "./gl/pixel_view.js";
import { networkSample, timingTracker, responseHeaders, rangeHeaders, rangeReader, wholeReader, parseRetryAfter, MAX_ATTEMPTS } from "./fetch_timing.js";
import { createTexture, GpuAllocationError, linkProgram, GpuLedger, PAN_TELEMETRY_IDLE, RENDERER_BYTES, UPLOAD_STATUS } from "./gl_native.js";
import { RelayForwarder } from "./relay.js";
import { StripCoverage, boundsRegion, drawnCopy, gridRect, keepNewest, overviewView, rectsMeet } from "./gl/coverage.js";
import {
  DEFAULT_HEADER_TIMEOUT_MS, DEFAULT_IDLE_TIMEOUT_MS, DEFAULT_SLICE_MS, DEFAULT_WATCHDOG_MS,
  FetchTimeoutError, FrameSlice, PaceGate, deadline,
} from "./scheduler.js";
import { SCALES, TAP_LEVELS, initialQuality, reduceQuality } from "./quality.js";
import { ReaderPriority, requesterPays, cameraGrid } from "./prefetch.js";
import { FrameClock, LABEL_PERIOD_MS, IDLE_MS } from "./frame_clock.js";
import { Patches } from "./patches.js";
import { Submission } from "./submission.js";
import { DecodePool, decodeWorkerCap } from "./decode_pool.js";
import { JpegFallback } from "./jpeg_native.js";
import { ABI_VERSION, Abi, AbiError, POLL } from "./abi.js";
import { capabilityFlags, profileMismatch, selectProfile, verifyModule } from "./wasm_profiles.js";
import { createByteCache } from "./byte_cache.js";
import { classifyUrl } from "./request_context.js";
import { RequestAgent } from "./request_broker.js";
import { RequestHttpError, classifyResponse, diagnosticUrl, objectUrl, onlyAuthorizes, readsObject, redactText, redactUrl, requestErrorFor } from "./redact.js";
import { checkMosaicCounts } from "../stac/mosaic_limits.js";
import { STARTUP_ERROR, StartupError, loadWasmModule, preflightWasm } from "./wasm_startup.js";


const timings = timingTracker(performance);
const INGEST_SLAB_BYTES = 65536;
// Input-count limits come from the engine (`Cmd::Limits`, rg-session `limits`): the worker
// keeps no copy, so it can never disagree with what the engine accepts.
let limits = null;
const NATIVE_TYPES = ["nativeTiles3857", "nativeMosaic3857", "pixelGrid2D"];

function queryKind(msg) {
  if (!NATIVE_TYPES.includes(msg.type)) return "patches";
  if (msg.type === "nativeMosaic3857") return msg.composite != null ? "composite" : "mosaic";
  return "single";
}

// Normalize `scenes` (bottom first): each is { url, band?, revision?, bounds3857? } or
// { inputs: [{ url, band?, revision? }], bounds3857? }. Scalar expressions only.
function mosaicScenes(msg, maxScenes = limits.maxScenes) {
  const scenes = msg.scenes;
  if (!Array.isArray(scenes) || !scenes.length || scenes.length > maxScenes) {
    throw Error(`stack needs 1..${maxScenes} scenes`);
  }
  const inputs = [], counts = [], envelopes = [];
  for (const scene of scenes) {
    const group = scene?.inputs ?? [scene];
    if (!Array.isArray(group) || !group.length || group.some((i) => typeof i?.url !== "string")) {
      throw Error("Each mosaic scene needs a `url` or non-empty `inputs` of { url }");
    }
    const b = scene.bounds3857;
    if (b != null && !(Array.isArray(b) && b.length === 4 && b.every(Number.isFinite))) {
      throw Error("Mosaic scene bounds3857 must be [minX, minY, maxX, maxY]");
    }
    inputs.push(...group.map((i) => ({
      url: i.url, band: i.band ?? 0, revision: i.revision ?? msg.sourceRevision,
      sourceKind: i.sourceKind, selection: i.selection,
      branch: i.branch, tag: i.tag, snapshot: i.snapshot,
      prefetch: scene.prefetch !== false && i.prefetch !== false,
      ...(scene.cache === "off" || i.cache === "off" ? { cache: "off" } : {}),
    })));
    counts.push(group.length);
    envelopes.push(...(b ?? [NaN, NaN, NaN, NaN]));
  }
  try { checkMosaicCounts(counts, limits, maxScenes); } catch (e) { throw Error(e.message); }
  return { inputs, counts, envelopes };
}

let wasm = null;
let memory = null;
let abi = null; // typed rg_command / rg_poll wrapper; `abi.handle` is the live engine
let ingestPtr = 0;

// The access scope this worker tree belongs to (`RequestContext.wire()`, see
// request_context.js). One worker never serves two scopes: a closed scope retires it.
let scope = { scopeId: null, generation: 0, routes: [] };
// Request hooks of the scope (headers, credentials, signing, 401/403 refresh): see
// request_broker.js. Null without a scope; public and unrouted URLs never consult it.
let requestAgent = null;
/** The kind of a source's reads: a virtual store's resolved child object, or a raster. */
function requestKind(id) {
  return sourceOwner(id) !== id && sourceMeta.get(sourceOwner(id))?.virtual ? "child" : "raster";
}
/** The `{ routeId, kind, hooked }` decoders forward preparation for, or undefined for public reads. */
function decoderAuth(id, url) {
  const route = requestAgent?.route(url, requestKind(id));
  return route ? { routeId: route.id, kind: requestKind(id), hooked: route.hooked } : undefined;
}
/** The `http` policy of the configured route (public or protected) owning a read, or undefined. */
function decoderHttp(id, url) {
  return requestAgent?.anyRoute(url, requestKind(id))?.http ?? undefined;
}
let requestSerial = 0;
/**
 * The render a read is issued for: captured when a fetch starts (or a decoder read is dispatched),
 * so a late failure is attributed to its own render and dropped by the client/layer filter once
 * a newer render superseded it.
 */
function requestStamp() {
  return { viewportId: current?.viewportId, qid: current?.qid };
}
/**
 * Report a failed read as a redacted, typed `RequestError` to the client. `fields` come from
 * `requestErrorFor` (here or in a decode worker); the planner stamps the identity of the read
 * and `stamp` (from `requestStamp()` at issue time) names the render it belongs to.
 * Never called for stale reads or speculative fetches.
 */
function reportRequestError(fields, { url, kind, method = "GET", protectedRead = false, stamp }) {
  if (!fields) return;
  let origin;
  try { origin = new URL(url, self.location.href).origin; } catch {}
  const error = { ...fields, requestId: `rq${++requestSerial}`, kind: fields.kind ?? kind,
    method: fields.method ?? method, sourceRef: diagnosticUrl(url, protectedRead ? "protected" : "public") };
  if (origin) error.origin = origin;
  if (stamp?.qid !== undefined) error.queryId = stamp.qid;
  self.postMessage({ type: "requestError", viewportId: stamp?.viewportId, error });
}
const ZARRISH = /\.zarr\/?$|\/zarr\.json$/i;

// Source ids come from the engine's registry (URL + revision -> SourceId). A source of a
// protected route registers under its logical URL (path + version selectors), so a rotated
// managed signature keeps its source id and warm blocks; `wireUrl` is what goes on the wire.
const sourceMeta = new Map();
function sourceOwner(id) {
  return sourceMeta.has(id) ? id : (abi?.sourceParent(id) || id);
}
/** The URL to request for `id`: the current wire URL of a managed source, else the engine's. */
function fetchUrl(id) {
  return sourceMeta.get(id)?.wireUrl ?? abi.sourceUrl(id);
}
/**
 * The L2 scope of a read of `url` for source `id` (`undefined` when neither the owning source nor
 * the read is protected: the unscoped policy applies). Identity comes from the URL actually read:
 * child objects of one store, and representations of one path, never share a key or a pin. The
 * partition is null (no L2) unless every protected side names it and the headers only authorize;
 * `bypassed` then names it, because such a read still ends the object's live pin.
 */
function l2Scope(id, url) {
  const owner = sourceOwner(id);
  const meta = sourceMeta.get(owner);
  const read = classifyUrl(scope.routes, url, self.location?.href, requestKind(id));
  const sides = [read, meta].filter((side) => side?.access === "protected");
  if (!sides.length) return undefined;
  const [{ routeId, partition }] = sides;
  const named = partition && sides.every((side) => side.partition === partition) ? partition : null;
  const shared = named && onlyAuthorizes(requestAgent?.state.get(routeId)?.headers);
  return { access: "protected", scopeId: scope.scopeId, routeId, logicalUrl: objectUrl(url, self.location?.href),
    partition: shared ? named : null, bypassed: shared ? null : named, pin: owner === id ? meta?.pin ?? null : null };
}
/**
 * Strip every URL from a diagnostic: known protected URLs become "[protected]", any other URL
 * keeps only its origin and path (see redact.js).
 */
function redactMessage(text) {
  const out = String(text ?? "");
  if (!out.includes("://")) return out;
  const protectedUrls = new Set();
  for (const meta of sourceMeta.values()) {
    if (meta.access === "protected" && meta.rawUrl) protectedUrls.add(redactUrl(meta.rawUrl));
  }
  return redactText(out, protectedUrls);
}
/**
 * Engine identity of a managed (protected-route) source: its object URL (as sent, without
 * credentials and rotating signature metadata; selectors such as `?tenant=` kept)
 * plus the access route and cache partition in the fragment. A rotated signature keeps the
 * source id and warm blocks; another tenant, route or partition never reuses them. The engine
 * fetches through `wireUrl`, and `identity_key` drops the fragment for header-pack claims.
 */
function managedSourceKey(url, access) {
  const base = objectUrl(url, self.location?.href) ?? access.logicalUrl;
  return `${base}#rg-access=${encodeURIComponent(access.routeId ?? "")}:${encodeURIComponent(access.partition ?? "")}`;
}
const resolveSource = (url, revision, descriptor) => {
  // Raster sources classify as "raster" reads: a route limited to catalog kinds never owns them.
  const access = classifyUrl(scope.routes, url, self.location?.href, "raster");
  const path = String(url).split(/[?#]/, 1)[0];
  const managed = access.managed && access.logicalUrl && !descriptor?.sourceKind && !ZARRISH.test(path);
  const id = abi.resolveSource(managed ? managedSourceKey(url, access) : url, revision, descriptor);
  const prev = sourceMeta.get(id);
  const isVirtual = Boolean(descriptor?.sourceKind ?? prev?.virtual);
  let virtualOrigin = prev?.virtualOrigin ?? null;
  if (isVirtual && !virtualOrigin) {
    const parsed = new URL(url, self.location.href);
    if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || parsed.username || parsed.password) {
      throw new TypeError("Virtual Zarr source requires a clean HTTP(S) URL");
    }
    virtualOrigin = parsed.origin;
  }
  const samePin = prev && prev.logicalUrl === access.logicalUrl && prev.revision === (revision ?? null);
  sourceMeta.set(id, {
    revision: revision ?? null,
    cacheOff: Boolean(prev?.cacheOff || isVirtual),
    virtual: isVirtual,
    virtualOrigin,
    access: access.access,
    routeId: access.routeId,
    partition: access.partition,
    logicalUrl: access.logicalUrl,
    rawUrl: String(url),
    wireUrl: managed ? String(url) : null,
    pin: samePin ? prev.pin ?? null : null,
  });
  return id;
};
const resolveSources = (urls, inputs, defaultRevision, { updateCachePolicy = true } = {}) => {
  const srcIds = urls.map((url, i) => resolveSource(url, inputs?.[i]?.revision ?? defaultRevision, inputs?.[i]));
  const cacheOffSources = new Set(srcIds.filter((_, i) => inputs?.[i]?.cache === "off"));
  if (updateCachePolicy) {
    for (const id of srcIds) {
      const meta = sourceMeta.get(id);
      if (meta) meta.cacheOff = cacheOffSources.has(id);
    }
  }
  return { srcIds, cacheOffSources };
};

let diskCacheOptions = { diskCache: "off", diskCacheBytes: 256 << 20 };
let byteCache = createByteCache({ mode: "off" });
function l2Counters() {
  const p = byteCache.stats();
  const d = decodePool?.l2Stats?.();
  return {
    l2Hits: p.l2Hits + (d?.l2Hits ?? 0),
    l2BytesServed: p.l2BytesServed + (d?.l2BytesServed ?? 0),
    l2Misses: p.l2Misses + (d?.l2Misses ?? 0),
    l2Corruptions: p.l2Corruptions + (d?.l2Corruptions ?? 0),
    l2Backend: p.backend !== "off" ? p.backend : (d?.backend ?? "off"),
  };
}
// Structured disk-cache state: the planner's writer (`createWritable`) and each decoder's
// (`createSyncAccessHandle`), with backend, fallback reason, hits and dropped writes.
function l2Diagnostics() {
  return { planner: byteCache.diagnostics(), decoders: decodePool?.l2Diagnostics?.() ?? [] };
}

// Dual-texture WebGL2 compositor (patches.js holds its layers and textures).
let canvas = null;
let gl = null;
// The canvas's one WebGL2 context, kept while `gl` is null (lost, or a failed restore). A context
// survives its own loss: restoring revives this same object. Never ask the canvas for it again,
// because Firefox throws InvalidStateError on every later getContext of a transferred canvas.
let canvasGl = null;
let glProg = null;
let uFrontXfLoc = null;
let uBackXfLoc = null;
let uHasFrontLoc = null;
let uBackOnlyLoc = null;

let singleViewport = false, presentedBounds = null;
let curBounds = null;   // active camera [minX, minY, maxX, maxY]
let ctx2d = null;

// Run lifecycle. Exactly one `Run` is current; its terminal states are entered only on the
// session's terminal events: Done / Failed from `PollRecord`s, Superseded / Cancelled from the
// `Event::Terminal` a command returns (`abi.onTerminal`). Nothing else decides a run has ended.
//   Idle | Planning | Installing { job } | Streaming | Done { sketch } | Failed
//   | Superseded | Cancelled, with kind "render" | "probe" | "analysis" and the engine's qid.
// Upload backpressure is the run's pace gate (`gated` reads it: there is no copy to drift).
// `retiring` is the host side of ending a run: set by `retire()` before the engine's terminal
// event arrives, it makes the run's pump and slice waits exit at once.
const TERMINAL = new Set(["done", "failed", "superseded", "cancelled"]);
// Legal edges. Terminal states are reachable from every live state. A native run publishes a
// manifest before it streams (planning -> installing -> streaming, and again for a later
// manifest); only a run without manifests (Screen Patches, probes) streams straight from planning.
const EDGES = {
  idle: [],
  planning: ["installing"],
  installing: ["streaming"],
  streaming: ["installing"],
};
class Run {
  constructor(kind = "render", qid = 0, state = "planning", { manifests = true } = {}) {
    this.kind = kind;
    this.qid = qid;
    this.state = state;
    this.manifests = manifests; // false: no Manifest v4 precedes streaming
    this.retiring = false; // host side already ended it; the engine's terminal event is pending
    this.job = null;       // Installing: incremental manifest installation
    this.gate = null;      // PaceGate once attached (render runs)
    this.sketch = null;    // Done: the query's sketch summary, if any
    this.view = null;      // qid of the NativeView once seen
    this.oneShot = null;   // "probe" | "series" | "analysis": a job with no display of its own
    this.message = "";     // Failed: the engine's message
    this.steps = { credit: 0, waiters: [] }; // slowMo "step" pacing credits
    this.turn = null;      // a pending next-turn pump
    this.onEnd = null;     // called once with (terminal state, kind of the run that replaced it)
    this.endedBy = null;   // the submission retiring this run
    this.filter = null;
    this.viewportId = undefined;
  }
  get live() { return this.state === "planning" || this.state === "installing" || this.state === "streaming"; }
  /** Live and not being retired: the only state in which a pump or slice wait may proceed. */
  get active() { return this.live && !this.retiring; }
  get gated() { return Boolean(this.gate?.closed); }
  get viewed() { return this.view !== null; }
  /** Streams a view for display. The engine also files a point series under kind "render". */
  get displays() { return this.kind === "render" && this.oneShot === null; }
  legal(state) {
    if (TERMINAL.has(state)) return this.live;
    if (state === "streaming" && this.state === "planning") return !this.manifests;
    return EDGES[this.state]?.includes(state) ?? false;
  }
  // Move to `state`, merging `data`. A terminal state is final; re-entering the same state
  // only updates its data (e.g. Done's sketch, read after the terminal poll record).
  to(state, data) {
    if (state !== this.state && !this.legal(state)) throw Error(`illegal Run transition ${this.state} -> ${state}`);
    const ending = TERMINAL.has(state) && state !== this.state;
    this.state = state;
    if (testHooks) runLog.push({ kind: this.kind, qid: this.qid, state });
    if (data) Object.assign(this, data);
    if (ending) {
      decodePool?.armIdle();
      if (diskCacheOptions.diskCache !== "off") void byteCache.flush().catch(() => {});
      this.gate?.open("retire");
      this.steps.credit = 0;
      for (const wake of this.steps.waiters.splice(0)) wake();
      this.onEnd?.(state, this.endedBy);
    }
    return this;
  }
  step() {
    if (!this.live) return;
    if (this.steps.waiters.length) this.steps.waiters.shift()();
    else this.steps.credit++;
  }
}
// Test hook (`runLog` message): every transition of every run, oldest first.
const runLog = [];
const idleRun = () => new Run("render", 0, "idle");
let current = idleRun();
// Attach per-run behavior, keeping getters live.
const attach = (run, props) => Object.defineProperties(run, Object.getOwnPropertyDescriptors(props));
const activeControllers = new Map();
const creditWaiters = new Map();
const readerPriority = new ReaderPriority();
let prefetchPolicy = { enabled: false, throttledCeiling: false };
let runAllowsPrefetch = false, prefetchEnabled = false;
let prefetchSources = null;
let forecastTimer = null, lastSampleMs = -Infinity;

function stopForecast() {
  clearTimeout(forecastTimer);
  forecastTimer = null;
  lastSampleMs = -Infinity;
}
function applyPrefetchPolicy() {
  let enabled = prefetchPolicy.enabled && runAllowsPrefetch;
  let sourceOptOut = [];
  if (enabled && prefetchSources) {
    const {ids, inputs, urls} = prefetchSources;
    // Save the opt-outs for policy changes while this render is current.
    // With the default policy, the foreground path never parses billing URLs.
    if (!prefetchSources.optOut) {
      // Protected routes opt in explicitly: a guess must not spend a grant or a payer's bill.
      const blocked = new Set(ids.filter((_, i) => inputs?.[i]?.prefetch === false || requesterPays(urls[i]) ||
        (requestAgent && !requestAgent.allowsPrefetch(urls[i]))));
      prefetchSources.optOut = [...blocked];
      // Several band bindings may share one physical source.
      prefetchSources.allBlocked = ids.every(id => blocked.has(id));
    }
    sourceOptOut = prefetchSources.optOut;
    enabled = !prefetchSources.allBlocked;
  }
  if (!enabled) {
    stopForecast();
    if (!prefetchEnabled) return false;
  } else {
    // A submit can follow a long idle period without a new camera message.
    // Expire old reservations before admission can count them as hits.
    abi?.setClockMs(performance.now());
  }
  abi?.setPrefetch({ ...prefetchPolicy, sourceOptOut, enabled });
  prefetchEnabled = enabled;
  refreshReaders();
  return true;
}
function pumpBackground() {
  // A completed render has no active pump. Poll only for network actions so
  // predictions continue to use the idle link between debounced submissions.
  if (current.live || !abi?.handle) return;
  while (true) {
    const rec = abi.poll(0);
    if (rec.code === POLL.fetch && rec.class === "speculative") {
      const bypassL2 = Boolean(sourceMeta.get(sourceOwner(rec.source))?.cacheOff);
      void startFetch(rec.fetchId, rec.source, rec.offset, rec.len, false, true, rec.class, { mode: rec.mode, bypassL2 });
    } else if (rec.code === POLL.externalDecode) {
      void externalDecode(rec);
    } else if (rec.code === POLL.cancel) {
      activeControllers.get(rec.fetchId)?.abort();
      decodePool?.cancel(rec.fetchId);
    } else if (rec.code === POLL.readCredit) {
      creditWaiters.get(rec.fetchId)?.();
    } else break;
  }
}
function forecastTick() {
  forecastTimer = null;
  if (!abi?.handle || !prefetchEnabled || surface.name !== "active") return;
  const now = performance.now();
  slice.measure(() => abi.forecastTick(now));
  if (current.active) current.pump?.();
  else pumpBackground();
  refreshReaders();
  if (now - lastSampleMs < IDLE_MS) forecastTimer = setTimeout(forecastTick, LABEL_PERIOD_MS);
}
function observeCamera(msg) {
  if (!prefetchEnabled || !Number.isFinite(msg.t) || msg.bounds?.length !== 4) return;
  const t = msg.t - performance.timeOrigin;
  if (t <= lastSampleMs || performance.now() - t >= IDLE_MS) return;
  // The public display dimensions are backing pixels. Camera kinematics use CSS pixels.
  const {width, height, planningRatio} = cameraGrid(msg.width, msg.height, msg.dpr, nativeMode, capabilities?.tier);
  abi.setForecastScale(planningRatio);
  abi.cameraSample({ ...msg, t, width, height });
  lastSampleMs = t;
  if (forecastTimer == null) forecastTick();
}

function refreshReaders() {
  // The engine can discard a transfer while a gated render cannot poll its
  // Cancel action yet. Stop its physical reader even when it is awaiting bytes.
  for (const [id, ctrl] of activeControllers) {
    if (ctrl.fromSpeculation && !ctrl.settled && !ctrl.signal.aborted && wasm.rg_fetch_class(abi.handle, id) < 0) ctrl.abort();
  }
  readerPriority.changed();
}

function foregroundStreaming() {
  for (const [id, ctrl] of activeControllers) {
    if (ctrl.streaming && !ctrl.signal.aborted && abi.foregroundBytes(id, 1)) return true;
  }
  // Remote decoder workers own their readers. Reserve their body interval
  // from dispatch, so queued worker messages cannot let a speculative read slip in.
  for (const [id, route] of decodePool?.routes ?? []) {
    if (!route.cancelled && abi.foregroundBytes(id, 1)) return true;
  }
  return false;
}

async function waitReadCredit(fetchId, ctrl, limit) {
  while (!ctrl.signal.aborted) {
    const n = abi.readCredit(fetchId, limit);
    if (n) return n;
    await new Promise(resolve => {
      const wake = () => {
        creditWaiters.delete(fetchId);
        ctrl.signal.removeEventListener("abort", wake);
        resolve();
      };
      creditWaiters.set(fetchId, wake);
      ctrl.signal.addEventListener("abort", wake, { once: true });
    });
  }
  return 0;
}

// The renderer, as an explicit union: `native` is a NativeRenderer exactly when `rendererMode`
// is "local" (this worker owns the GL context, the tiles and the pan cache) and a
// RelayForwarder exactly when it is "relay" (the host owns them; the forwarder only relays ops).
// Only "local" has GPU residency to inspect, pan, fit or drop.
let native = null;
let rendererMode = "none"; // "none" | "local" | "relay"
const isLocal = () => rendererMode === "local";
let nativeMode = false;
function setRenderer(next) {
  native = next;
  // The renderer reports every change of its non-tile bytes (the pan ring).
  if (next && !relay) next.fixedChanged = syncFixedGpuBytes;
  rendererMode = next === null ? "none" : relay ? "relay" : "local";
}
// The host's latest submit and its pending re-plan (submission.js): the only record of what a
// replay re-submits.
const submission = new Submission(queryKind);
// The latest completed render, `{ qid, viewportId, sketch }`: set by its `done`, cleared when the
// next render is accepted. It outlives `current`, which a probe or a point series replaces, so a
// restyle can still re-bin the displayed render's sketch afterwards.
let lastRender = null;
let sampleJob = null;
let cancelledSampleId = null;

function cancelSample() {
  if (!sampleJob) return;
  clearTimeout(sampleJob.timer);
  sampleJob.controller.abort();
  sampleJob = null;
}

// Called only after presentation of the committed mosaic. A CSS-only gesture
// can cancel this even before the worker receives its next camera.
function scheduleSample(render) {
  if (!render?.grid || render.sketch || sampleJob || submission.token?.phase !== "accepted" ||
      render.viewportId === cancelledSampleId ||
      !curBounds.every((v, i) => v === render.grid.bounds[i])) return;
  const controller = new AbortController();
  const { signal } = controller;
  const job = sampleJob = { controller };
  job.timer = setTimeout(async () => {
    try {
      const { bounds, width, height } = render.grid;
      const [w, h] = render.grid.bytes ? [width, height] : sampleSize(width, height, native.byteCap - native.gpuBytes);
      const bytes = render.grid.bytes ?? await readGrid(native, bounds, w, h, signal);
      if (signal.aborted || lastRender !== render || !submission.token) return;
      if (!bytes) throw Error("Viewport sample unavailable");
      const { values, sketch } = summarizeGrid(bytes, w, h, submission.token.msg);
      render.values = values;
      render.sketch = sketch;
      self.postMessage({ type: "viewportSample", viewportId: render.viewportId, qid: render.qid, sketch, rampColors });
    } catch (error) {
      if (!signal.aborted && lastRender === render) {
        render.grid = null;
        self.postMessage({ type: "statsError", viewportId: render.viewportId, qid: render.qid, message: redactMessage(error.message) });
      }
    } finally {
      if (sampleJob === job) sampleJob = null;
    }
  }, 100);
}
// Run `fn` on a later macrotask: never start a run (and its synchronous first pump) inside the
// pump of the run it replaces, nor over a probe, drill or analysis that took over since.
const macrotask = (fn) => setTimeout(() => {
  if (!current.live || !current.oneShot) return fn();
  const { onEnd } = current;
  current.onEnd = (...end) => {
    onEnd(...end);
    macrotask(fn);
  };
}, 0);
let submittedQid = 0; // engine QueryId of the latest accepted render submission
// Phase two of a render submit: the engine accepted it as `qid`. This is the only point a submit
// un-blanks a cleared frame; one that throws first is rejected and leaves the display as it was.
function commitSubmit(qid, planned) {
  submittedQid = qid;
  lastRender = null;
  frameCleared = false;
  submission.accept(planned);
}
let rampColors = [];
// Surface lifecycle. `surface` is exactly one of:
//   { name: "active" }                    visible, with a usable context: the only drawing state
//   { name: "hidden", resumeQuery, under } `under` is the context state (any of the others)
//                                         that surfaces again when the page is shown
//   { name: "lost" }                      waiting for webglcontextrestored
//   { name: "restoring", retryOnSubmit }  rebuilding GL objects; under "hidden", deferred until shown
//   { name: "failed", retryOnSubmit, reason }
// A restore driven by webglcontextrestored that fails allows one retry, by the next submit. If that
// retry fails too, the failure is permanent: submits only record the query and report "failed"
// again, until the browser signals a new context (lost or restored).
const ACTIVE = { name: "active" };
let surface = ACTIVE;
// Counts departures from "active"; async work stamped with an older value is stale.
let generation = 0;

// The only writer of `surface` and `generation`.
function transition(next) {
  if (surface.name === "active" && next.name !== "active") {
    cancelSample();
    generation++;
  }
  surface = next;
}
function hiddenOver(under) {
  // `replay` stays the single record of what to replay: a submit or cancel while hidden updates it.
  return { name: "hidden", under, get resumeQuery() { return submission.token?.msg ?? null; } };
}
// The context's state, whether or not the page is visible.
function contextOf() {
  return surface.name === "hidden" ? surface.under : surface;
}
const ledger = new GpuLedger();
const patches = new Patches(ledger, createTexture);
let byteCap, bufferBytes = 0;
let capabilities, deviceProfile;
// Backing sizes snap to this many CSS pixels; growth needs a 4% margin.
const SIZE_STEP = 8, GROW_MARGIN = 1.04;
let governor = initialQuality(); // quality.js; replaced only by govern() and resetFrames()
const clock = new FrameClock();
const queries = [];
let timerExt;
let uploadMs = 0, stripMs = 0, frameUploads = 0;
let fullWidth = 1, fullHeight = 1, dpr = 1;
const totals = { httpGets: 0, stripUploads: 0, rows: 0 };

let meshOverlay = true;
let lastSlow = "off";
let testHooks = false, settledFramesOnly = false;
// ---- Paged native (Manifest v4) ---------------------------------------------------------
// The `pagedNative` init option asks for single views on the GPU page pool. It takes effect
// only where the capability probe verified the pool (`capabilities.pagedNative`); elsewhere
// the standalone worker uses screen patches. `true`, or `{ pageSize, maxArrayTextureLayers,
// maxTextureSize }` to force the page side (a power of two, 8..256) or to lower the device
// limits the ledger shapes the pool's atlas for (tests and diagnostics).
let pagedOption = null;
let gpuExprOption = true;
function setPagedOption(value = true) {
  pagedOption = value ? { pageSize: 0, ...(typeof value === "object" ? value : {}) } : null;
}
const pagedActive = () => Boolean(pagedOption) && capabilities?.pagedNative === true;
let lastDrawMs = 0;
// A camera message that re-sends the current camera asks for a full repaint (other
// redraws of an unchanged camera re-present the pan cache).
let repaintDue = false;
let previewMs = 0;
let wasmCpuMs = 0;
// Relay mode: the host owns the WebGL2 context (e.g. a MapLibre custom layer).
// Cache ops are batched per task, tagged with the host's epoch and flow-controlled
// by acknowledged bytes so decoding never outruns the host's upload budget.
let relay = null;
const RELAY_WINDOW = 8 * 1024 * 1024;
// One frame-slice budget for all engine and GL work on this thread (scheduler.js).
const slice = new FrameSlice({ budgetMs: DEFAULT_SLICE_MS });
// Network deadlines; a query may override them with `fetchTimeouts`.
let fetchTimeouts = { headerMs: DEFAULT_HEADER_TIMEOUT_MS, idleMs: DEFAULT_IDLE_TIMEOUT_MS };
let resizes = 0;
// Set by `cancel({ clear: true })`: frames draw only the background until the next render.
let frameCleared = false;

class Display {
  constructor() {


    this.shown = null; // { revision, painted, camera } of the last frame
    this.labelsPainted = false;
    this.installedRevision = 0;
    this.dropReason = null;
  }
  get painted() { return Boolean(this.shown?.painted); }
  get presentedRevision() { return this.shown?.revision ?? -1; }
  /** GPU inspection answers only for the frame on screen, and only while it shows the installed tiles. */
  get inspectable() { return this.painted && this.presentedRevision === this.installedRevision; }
  /** The renderer's tile contents changed. */
  touch() { this.installedRevision++; }
  /** A frame was drawn at the installed revision. */
  presented({ painted, camera }) {
    this.shown = { revision: this.installedRevision, painted: Boolean(painted), camera: camera ? [...camera] : null };
  }
  /** The drawing buffer no longer shows a frame (cleared, resized). */
  unpaint() { this.shown = null; }
  /** Every tile is gone, and with it every plan's floor. */
  dropAll(reason) {


    this.shown = null;
    this.dropReason = reason;
    this.touch();
  }
}
const display = new Display();
let nativeConfigured = false;
let fixedHold = 0, reportedFixed = null, pendingDrawableBytes = null;
function syncFixedGpuBytes() {
  if (!nativeConfigured || !native || !abi?.handle || fixedHold) return;
  // Never report a negative delta when a shrink is deferred: WebGL still holds
  // the old drawing buffer until drawFrame() physically executes resize().
  const drawableDelta = pendingDrawableBytes !== null ? Math.max(0, pendingDrawableBytes - bufferBytes) : 0;
  const bytes = native.fixedGpuBytes() + drawableDelta;
  if (bytes === reportedFixed) return;
  reportedFixed = bytes;
  abi.setNativeFixedGpuBytes(bytes);
}
// The engine's ledger commits Manifest v4 optimistically on delivery and keeps a rollback
// snapshot for `seq`; only an install failure notifies it so it undoes that delta.
function* installJob(job, seq) {
  try {
    yield* job;
  } catch (error) {
    // A Manifest v4 that failed part-way left the renderer empty: empty the ledger with it.
    // Otherwise the renderer still holds what the ledger's snapshot describes: roll back.
    if (native.takeResidencyLost?.() || !abi.manifestFailed(seq)) abi.clearNativeResidency();
    throw error;
  }
}
function retractLabels() {
  display.labelsPainted = false;
  self.postMessage({ type: "manifestLabels", labels: [] });
}
function drawNative(options = {}) {
  return native.draw(curBounds, canvas.width, canvas.height, meshOverlay, options);
}
// The one place every resident tile is dropped, on both sides of the ledger: the renderer's
// tiles (if this worker owns any), the engine's residency ledger (so they stream again), and the
// display's plans with their floors. `reason` names the caller for diagnostics.
// `renderer: false`: the renderer is brand new, so only the ledger and the display need dropping.
function dropAllTiles(reason, { renderer = true } = {}) {
  if (renderer && native) native.clear();
  if (abi?.handle) abi.clearNativeResidency();
  syncFixedGpuBytes();
  display.dropAll(reason);
}
// Release the native renderer and everything it holds. A frame without a renderer posts no
// labels, so retract the last published ones here (a lost context reports itself instead, and
// its restore republishes them).
function disposeNative(retract = true) {
  display.unpaint();
  if (native) {
    native.dispose();
    setRenderer(null);
    if (retract) retractLabels();
  }
  nativeConfigured = false;
  reportedFixed = null;
  pendingDrawableBytes = null;
  display.dropAll("dispose");
}
// Camera messages received since the host's last submit, merged. A replay (visibility, context
// restore, relay resync, filter refresh, planner fallback) of that submit plans the submitted
// view but shows this one; a newer submit brings its own view and resets it.
let movedCamera = null;
// The display state a replay keeps: the camera messages since the submit, if any.
const replayCamera = () => movedCamera;
// The camera the renderer currently shows (a fallback replans the submitted view under it).
function liveCamera() {
  return nativeMode && curBounds ? { bounds: curBounds, width: fullWidth, height: fullHeight, dpr } : null;
}
// Clear what a preserved drawing buffer still shows once nothing is drawn.
function clearDrawable() {
  if (!gl || surface.name !== "active") return;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.disable(gl.SCISSOR_TEST);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0.043, 0.059, 0.090, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
}

function fitScale(w, h, pixels) {
  const max = Number(capabilities.maxTextureSize) || Infinity;
  return Math.min(1, Math.min(max, Math.max(1, pixels)) / Math.max(w, h), Math.sqrt(Math.max(1, pixels) / (w*h)));
}

// Snap a backing dimension down to the size grid (never above `full`).
function snap(size, full) {
  return size >= full ? full : size < SIZE_STEP ? size : size - size % SIZE_STEP;
}

function sizeNative(maxDrawable = Infinity, { defer = false } = {}) {
  // Keep room for a tile working set. Apply the quality multiplier *after*
  // fitting the base size, so it still saves work on a budget-limited display.
  const base = fitScale(fullWidth, fullHeight, byteCap / 16);
  const budget = drawableBudget();
  const free = Math.min(maxDrawable, budget);
  const scale = Math.min(base * SCALES[governor.level], fitScale(fullWidth, fullHeight, free / 8));
  let w = snap(Math.max(1, Math.floor(fullWidth * scale)), fullWidth);
  let h = snap(Math.max(1, Math.floor(fullHeight * scale)), fullHeight);
  // Hysteresis: streaming tiles move the free budget by a few bytes per strip.
  // Shrink as soon as the budget or quality level requires it; grow only for a
  // real gain, back to the exact full size, or up to the coverage floor, so a
  // load does not reallocate the drawing buffer on every frame.
  const shrink = w < canvas.width || h < canvas.height;
  const full = w === fullWidth && h === fullHeight;
  if (!shrink && !full && w * h < canvas.width * canvas.height * GROW_MARGIN ** 2) {
    pendingDrawableBytes = null;
    syncFixedGpuBytes(); // the coverage floor may have moved without the drawable
    return;
  }
  if (w === canvas.width && h === canvas.height) {
    pendingDrawableBytes = null;
    syncFixedGpuBytes();
    return;
  }
  const coldCanvas = !native || canvas.width === 0 || canvas.height === 0;
  const capShrink = shrink && native && byteCap < native.byteCap && bufferBytes > byteCap / 2;
  if ((defer && !coldCanvas && !capShrink) || native?.installing) {
    // Defer the drawing-buffer reallocation to drawFrame() so an off-frame
    // resize never clears a live or mid-install frame to black; still report
    // the target drawable bytes so Rust's residency budget stays exact.
    pendingDrawableBytes = gl && !relay ? w * h * 8 : null;
    syncFixedGpuBytes();
    return;
  }
  pendingDrawableBytes = null;
  resize(w, h);
}
// Bytes the drawable may use. The pan cache ring is optional and yields to the drawable and
// the tiles: leave it out (the renderer re-fits or drops it at the new size). Before a
// renderer exists, reserve the LUT and world-copy origins it will allocate.
function drawableBudget() {
  return byteCap - (ledger.bytes - bufferBytes - (native?.panCacheBytes ?? 0)) - (native ? 0 : RENDERER_BYTES);
}

function quality() {
  const dprScale = canvas.width / fullWidth;
  return { maxTaps: TAP_LEVELS[governor.level], dprScale, effectiveDpr: dpr * dprScale, frameMs: governor.frameMs };
}
// Apply a quality event; a level step takes effect on the renderer and redraws.
function govern(event, { redraw = true } = {}) {
  const { level } = governor;
  governor = reduceQuality(governor, event);
  if (governor.level === level) return;
  discardQueries();
  native.maxTaps = TAP_LEVELS[governor.level];
  if (redraw) requestDraw();
}

function discardQueries() {
  for (const sample of queries) gl.deleteQuery(sample.query);
  queries.length = 0;
}
function pollGpuTime() {
  if (!timerExt) return;
  if (gl.getParameter(timerExt.GPU_DISJOINT_EXT)) return discardQueries();
  while (queries.length && gl.getQueryParameter(queries[0].query, gl.QUERY_RESULT_AVAILABLE)) {
    const { query, qualityLevel, qualityEpoch, upload, cpu, cheap } = queries.shift();
    const ms = gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6;
    gl.deleteQuery(query);
    govern({ type: "gpuSample", level: qualityLevel, epoch: qualityEpoch, ms, upload, cpu, cheap }, { redraw: false });
  }
}
function uploadBudgetSpent(paced) {
  if (relay) return relay.inflight > relay.window;
  const budget = paced ? 0.25 : 4 / (governor.level + 1);
  // Only a probed renderer submits GPU work. Minimal host adapters can
  // synchronously consume a range without providing a display frame clock.
  return capabilities.tested && frameUploads > 0 && uploadMs + stripMs >= budget;
}
function resetFrames() {
  presentedBounds = null;
  clock.reset(); // also cancels a pending pan-cache settle
  repaintDue = false;
  governor = initialQuality();
  frameUploads = uploadMs = stripMs = 0;
  discardQueries();
}

function resize(width, height) {
  pendingDrawableBytes = null;
  if (relay) return; // The host's drawable is not part of this worker's budget.
  if (canvas.width === width && canvas.height === height) return;
  // Reallocating the drawing buffer clears it.
  presentedBounds = null;
  display.unpaint();
  discardQueries();
  resizes++;
  // The pan cache ring matches the drawable size. Free it before the drawing buffer
  // grows, so the ledger peak never holds the old ring and the larger buffer at once.
  fixedHold++;
  try {
    if (isLocal()) native.releasePan("resize");
  } finally {
    fixedHold--;
  }
  // Assign only changed axes (each assignment reallocates the drawing buffer).
  // Shrink first when rotating: the intermediate buffer counts against the budget.
  function set(axis, size) {
    if (canvas[axis] === size) return;
    canvas[axis] = size;
    const bytes = gl ? (canvas.width || 0) * (canvas.height || 0) * 8 : 0;
    ledger.account(bytes - bufferBytes);
    bufferBytes = bytes;
  }
  // The ring and the drawable change together: report their sum once.
  fixedHold++;
  try {
    if (height < canvas.height) set("height", height);
    set("width", width);
    set("height", height);
  } finally {
    fixedHold--;
  }
  syncFixedGpuBytes();
}

function requestDraw(retry = true) {
  if (relay) return; // The host schedules its own frames when relayed ops arrive.
  if (surface.name !== "active") return;
  const epoch = generation;
  // A callback from an older generation must also leave the new run's PaceGate alone.
  clock.schedule(() => epoch !== generation, (requested) => {
    slice.newTurn();
    try {
      if (surface.name !== "active") return;
      drawFrame(epoch, requested);
    } catch (error) {
      // A final publication may have no more uploads to trigger another frame.
      if (retry && (native?.overview || native?.publishedOverview)) requestDraw(false);
      self.postMessage({ type: "renderError", message: error?.message ?? String(error), generation });
    } finally {
      // A frame opportunity always releases upload backpressure (PaceGate).
      current.onFrame?.();
    }
  });
}

function drawFrame(epoch, requested) {
  const uploadWork = uploadMs;
  uploadMs = frameUploads = 0;
  // The full-resolution mosaic oracle samples after commit. Keep frame
  // opportunities for upload backpressure without queuing partial redraws.
  if (settledFramesOnly && current.active && nativeMode) return;
  if (frameCleared) {
    presentedBounds = null;
    display.unpaint();
    if (gl) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0.043, 0.059, 0.090, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    } else if (ctx2d) {
      ctx2d.fillStyle = "#0b0f17";
      ctx2d.fillRect(0, 0, canvas.width, canvas.height);
    }
    if (singleViewport) self.postMessage({ type: "manifestLabels", labels: [], cleared: true });
    return;
  }
  if (!nativeMode || !native || !curBounds) {
    if (gl && (patches.front || patches.back)) {
      presentFrame(false);
      current.framePresented?.();
    }
    return;
  }
  // Mid-install the previous draw list may reference evicted tiles. The
  // drawing buffer is preserved, so the last frame stays on screen; the
  // installer requests a frame when it completes.
  if (native.installing) return;
  // Upload pacing still runs every frame in requestDraw's finally. Coalesce
  // intermediate paints only. A new camera, first data and Done draw immediately.
  if (current.active && current.viewed && current.paintedData &&
      !repaintDue && presentedBounds?.every((v, i) => v === curBounds[i]) &&
      performance.now() - clock.lastStart < 50) {
    requestDraw();
    return;
  }
  sizeNative();
  pollGpuTime();
  if (governor.changed) {
    govern({ type: "reported" });
    sizeNative();
    self.postMessage({ type: "quality", gpuBudgetBytes: byteCap, ...quality() });
  }
  const start = performance.now();
  const query = timerExt && queries.length < 4 ? gl.createQuery() : null;
  if (query) gl.beginQuery(timerExt.TIME_ELAPSED_EXT, query);
  let frame, painted;
  // Once panning stops, the next frame draws the exact camera (see clock.armSettle).
  const exact = clock.takeSettle(), repaint = repaintDue;
  repaintDue = false;
  try {
    painted = true;
    // Crossing the floor either way republishes labels at once.
    if (painted !== display.labelsPainted) clock.expireLabels();
    display.unpaint();
    frame = drawNative({ exact, repaint });
    if (frame.kind !== "lost") {
      display.presented({ painted, camera: curBounds });
      scheduleSample(lastRender);
      if (current.viewed && current.hasSamples) current.paintedData = true;
      current.framePresented?.();
    }
  } finally {
    if (query) {
      gl.endQuery(timerExt.TIME_ELAPSED_EXT);
      queries.push({ query, qualityLevel: governor.level, qualityEpoch: governor.epoch, upload: uploadWork, cpu: performance.now() - start,
        cheap: frame?.kind === "pan" || frame?.kind === "floor" });
    }
  }
  const { flashing } = frame;
  if (frame.snapped) {
    // An exact frame since (e.g. a readback) may already have settled the view.
    clock.armSettle(() => {
      if (generation !== epoch || !nativeMode || !native?.frame.snapped) return false;
      requestDraw();
      return true;
    });
  }
  lastDrawMs = performance.now() - start;
  govern({
    type: "drawn", start, requested, work: lastDrawMs + uploadWork,
    previousStart: clock.lastStart, previousEnd: clock.lastEnd, gpuTimed: !!timerExt,
    cheap: frame.kind === "pan" || frame.kind === "floor",
  });
  clock.lastStart = start;
  if (clock.takePan()) previewMs = lastDrawMs;
  // A composited preview must follow the camera actually drawn, including
  // intermediate frames during streaming. Do not wait for the label timer.
  const moved = frame.kind !== "lost" &&
    !presentedBounds?.every((v, i) => v === curBounds[i]);
  if (frame.kind !== "lost") presentedBounds = curBounds;
  if (clock.takeLabels(start) || (singleViewport && (moved || repaint))) {
    display.labelsPainted = painted;
    const message = { type: "manifestLabels", labels: painted ? frame.labels : [] };
    if (singleViewport && frame.kind !== "lost") message.bounds = curBounds;
    self.postMessage(message);
  } else if (!flashing && meshOverlay) {
    clock.deferLabels(start, () => { if (generation === epoch) requestDraw(); });
  }
  if (flashing || (native.drawsPaged && native.gpuLayer && native.rawPass.pending)) requestDraw();
  // Idle: restore full quality (see the "idle" quality event).
  clock.armIdle(governor.level && !flashing ? () => {
    if (generation === epoch && nativeMode && native && !clock.pending) govern({ type: "idle" });
  } : null);
}


const NO_RESIDENT = { tilesSkipped: 0, hiddenTiles: 0, filterRefresh: false, retainedRows: 0 };
// Counters are scoped to the latest accepted render (`submittedQid`): after a probe or a
// replacement they read zero rather than another query's numbers.
function liveCounters() {
  if (prefetchEnabled) abi.setClockMs(performance.now());
  const s = abi.nativeStats(submittedQid) ?? new Array(12).fill(0);
  // Incremental pan (Rust-owned): tiles satisfied by resident textures, the subset hidden
  // under valid resident pixels of higher scenes, and partial rows retained across views.
  const resident = abi.residentStats(submittedQid) ?? NO_RESIDENT;
  return {
    prefetch: abi.prefetchStats(),
    decodePool: decodePool?.counters(wasm.rg_planner_budget(abi.handle), abi.arena().peak),
    warpCalls: s[0],
    warpPx: s[1],
    visible: s[3],
    strips: s[5],
    rows: s[6] + resident.retainedRows,
    retainedRows: resident.retainedRows,
    residentCoveredTilesSkipped: resident.tilesSkipped,
    residentHiddenTiles: resident.hiddenTiles,
    verts: s[7],
    error: s[9] / 1e6,
    firstBytes: s[10],
    blockLen: s[11],
    missing_shards: s[12] ?? 0,
    resident: 0,
    // Manifest v4 executor and page pool counters (null unless this worker's renderer is paged).
    paged: isLocal() && native.pagedEnabled ? native.pagedStats : null,
    // The ledger's side of the same pool. Its `gpuBytes` is what Rust believes this context
    // holds in total: equal to `gpuBytes` below whenever host and ledger agree.
    pagedLedger: pagedOption ? abi.pagePoolStats() : null,
    gpuBytes: ledger.bytes, peakGpuBytes: ledger.peak, gpuBudgetBytes: byteCap,
    generation, ...quality(),
    lookupBytes: native?.cpuBytes ?? 0,
    cells: native?.cells,
    drawMs: previewMs,
    wasmCpuMs,
    sliceYields: slice.yields, maxTurnMs: slice.maxTurnMs, resizes,
    // The last frame's instanced tile draw calls and the world copies they drew.
    draws: native?.frame.draws ?? 0, instances: native?.frame.instances ?? 0,
    scenesDrawn: native?.frame.scenesDrawn ?? 0,
    claimTarget: native?.frame.claimTarget ?? null,
    // GPU pan cache: ring-shifted frames, full redraws, saved shading area, ring bytes. Only a
    // renderer this worker owns has one; a relayed host's cache is the host's to report.
    ...(isLocal() ? native.panTelemetry() : PAN_TELEMETRY_IDLE),
    ...l2Counters(),
    l2Diagnostics: l2Diagnostics(),
  };
}

// A startup failure is reported once, with the stable `code` of a classified failure.
function startupFailed(prefix, e) {
  self.postMessage({
    type: "error", message: prefix + (e?.message ?? String(e)), fatal: true, startup: true,
    ...(typeof e?.code === "string" ? { code: e.code } : {}),
    ...(e?.status !== undefined ? { status: e.status } : {}),
  });
}

// A context request may throw (a lost GPU process, a canvas already bound to another
// context type): that is "no context", not a startup failure.
function requestContext(offscreen, kind, attrs) {
  try {
    return offscreen.getContext(kind, attrs) ?? null;
  } catch {
    return null;
  }
}

// The 2D path clears with fillRect and presents with putImageData(new ImageData(...)): a
// context (or worker scope) missing any of them cannot draw, so it is "no 2D context".
function drawable2d(offscreen) {
  if (typeof globalThis.ImageData !== "function") return null;
  const ctx = requestContext(offscreen, "2d");
  return ctx && typeof ctx.fillRect === "function" && typeof ctx.putImageData === "function" ? ctx : null;
}

function initWebGL2(offscreen) {
  const ctx = canvasGl ??= requestContext(offscreen, "webgl2", {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: true,
    preserveDrawingBuffer: true,
  });
  if (!ctx) return null;

  const vsSrc = `#version 300 es
    const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    out vec2 v_uv;
    void main() {
      vec2 p = POS[gl_VertexID];
      gl_Position = vec4(p, 0.0, 1.0);
      v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    }
  `;
  const fsSrc = `#version 300 es
    precision highp float;
    uniform sampler2D u_back;
    uniform sampler2D u_mask;
    uniform sampler2D u_front;
    uniform vec4 u_back_xf;    // (scaleX, scaleY, offsetX, offsetY) mapping cur UV -> back UV
    uniform vec4 u_front_xf;   // (scaleX, scaleY, offsetX, offsetY) mapping cur UV -> front UV
    uniform int u_has_front;
    uniform int u_back_only;
    in vec2 v_uv;
    out vec4 outColor;
    void main() {
      vec3 bg = vec3(0.043, 0.059, 0.090);
      if (u_back_only == 1) {
        vec4 c = texture(u_back, v_uv);
        outColor = vec4(mix(bg, c.rgb, c.a), 1.0);
        return;
      }
      vec2 buv = v_uv * u_back_xf.xy + u_back_xf.zw;
      bool inBack = buv.x >= 0.0 && buv.x <= 1.0 && buv.y >= 0.0 && buv.y <= 1.0;
      float arrived = inBack ? texture(u_mask, buv).r : 0.0;
      if (arrived > 0.5) {
        vec4 c = texture(u_back, buv);
        outColor = vec4(mix(bg, c.rgb, c.a), 1.0);
        return;
      }
      if (u_has_front == 1) {
        vec2 fuv = v_uv * u_front_xf.xy + u_front_xf.zw;
        if (fuv.x >= 0.0 && fuv.x <= 1.0 && fuv.y >= 0.0 && fuv.y <= 1.0) {
          vec4 fc = texture(u_front, fuv);
          outColor = vec4(mix(bg, fc.rgb, fc.a), 1.0);
          return;
        }
      }
      outColor = vec4(bg, 1.0);
    }
  `;

  const prog = linkProgram(ctx, vsSrc, fsSrc);
  ctx.useProgram(prog);
  ctx.uniform1i(ctx.getUniformLocation(prog, "u_back"), 0);
  ctx.uniform1i(ctx.getUniformLocation(prog, "u_mask"), 1);
  ctx.uniform1i(ctx.getUniformLocation(prog, "u_front"), 2);
  uBackXfLoc = ctx.getUniformLocation(prog, "u_back_xf");
  uFrontXfLoc = ctx.getUniformLocation(prog, "u_front_xf");
  uHasFrontLoc = ctx.getUniformLocation(prog, "u_has_front");
  uBackOnlyLoc = ctx.getUniformLocation(prog, "u_back_only");
  glProg = prog;

  ctx.pixelStorei(ctx.UNPACK_ALIGNMENT, 1);
  ctx.pixelStorei(ctx.UNPACK_FLIP_Y_WEBGL, false);
  return ctx;
}

function createTex(format, width, height) {
  return createTexture(gl, format, width, height);
}

function ensureTextures(width, height, preserveFront, scalable) {
  if (gl) {
    if (byteCap < 17) throw Error("GPU budget cannot fit one Screen Patches pixel");
    const scale = fitScale(width, height, byteCap / 17);
    if (scale < 1 && !scalable) throw Error("Requested raster exceeds the GPU output budget");
    width = Math.max(1, Math.floor(width * scale));
    height = Math.max(1, Math.floor(height * scale));
    patches.fit(width, height);
  }
  resize(width, height);
  if (!gl) {
    if (ctx2d && !preserveFront) {
      ctx2d.fillStyle = "#0b0f17";
      ctx2d.fillRect(0, 0, width, height);
    }
    return;
  }
  gl.viewport(0, 0, width, height);
  patches.allocate(gl, width, height, preserveFront);
}

function computeBoundsXf(srcBounds, viewBounds) {
  const [fx0, fy0, fx1, fy1] = srcBounds;
  const [cx0, cy0, cx1, cy1] = viewBounds;
  const fw = fx1 - fx0;
  const fh = fy1 - fy0;
  return [(cx1 - cx0) / fw, (cy1 - cy0) / fh, (cx0 - fx0) / fw, (fy1 - cy1) / fh];
}

function presentFrame(backOnly = false) {
  if (!gl || surface.name !== "active") return;
  gl.useProgram(glProg);
  gl.bindVertexArray(null);
  gl.viewport(0,0,canvas.width,canvas.height);
  patches.bind();
  gl.uniform1i(uBackOnlyLoc, backOnly ? 1 : 0);
  const { front, back } = patches;
  if (!backOnly && back && curBounds) {
    const [bsx, bsy, box, boy] = computeBoundsXf(back, curBounds);
    gl.uniform4f(uBackXfLoc, bsx, bsy, box, boy);
  } else {
    gl.uniform4f(uBackXfLoc, 1, 1, 0, 0);
  }
  if (!backOnly && front && curBounds) {
    const [sx, sy, ox, oy] = computeBoundsXf(front, curBounds);
    gl.uniform4f(uFrontXfLoc, sx, sy, ox, oy);
    gl.uniform1i(uHasFrontLoc, 1);
  } else {
    gl.uniform4f(uFrontXfLoc, 1, 1, 0, 0);
    gl.uniform1i(uHasFrontLoc, 0);
  }
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function uploadFragment(x, y, w, h, ptr, len) {
  if (len !== w * h * 4) return;
  if (gl) {
    patches.upload(x, y, w, h, new Uint8Array(memory.buffer, ptr, len));
  } else if (ctx2d) {
    const pixels = new Uint8ClampedArray(len);
    pixels.set(new Uint8Array(memory.buffer, ptr, len));
    ctx2d.putImageData(new ImageData(pixels, w, h), x, y);
  }
}

let decodeOptions = {}, decodePool, stagePtr = 0, stageCap = 0;
let localJpeg = new JpegFallback();
const portRequests = new Map(), handedPorts = new Map();
let portSequence = 0;
function requestDecodePort(url, _worker, signal) {
  if (signal?.aborted) return Promise.reject(new Error("decoder port request aborted"));
  const token = ++portSequence;
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      if (!portRequests.delete(token)) return;
      self.postMessage({ type: "releaseDecodePort", token });
      reject(new Error("decoder port request aborted"));
    };
    if (signal) signal.addEventListener("abort", onAbort, { once: true });
    portRequests.set(token, {
      resolve(port) {
        signal?.removeEventListener("abort", onAbort);
        resolve(port);
      },
      reject(err) {
        signal?.removeEventListener("abort", onAbort);
        reject(err);
      },
    });
    self.postMessage({ type: "requestDecodePort", token, url: url == null ? undefined : String(url) });
  });
}
// Decoded strips go straight into their reserved block rows. Only compressed
// tee bytes still pass through the staging slab.
function deliverSlab(m, bytes) {
  if (m.type !== "tee") return abi.ingestRows(m, bytes);
  if (stageCap < bytes.length) {
    const cap = Math.max(128 << 10, bytes.length);
    const ptr = wasm.rg_alloc(cap);
    if (!ptr) throw new Error("decode strip staging allocation failed");
    wasm.rg_free(stagePtr, stageCap);
    stagePtr = ptr; stageCap = cap;
  }
  new Uint8Array(memory.buffer, stagePtr, bytes.length).set(bytes);
  return abi.remoteTee(m, stagePtr, bytes.length);
}

async function drainStrips(m, bytes, fresh) {
  while (slice.exhausted) await slice.turn();
  if (!fresh()) return false;
  const start = performance.now();
  const accepted = slice.measure(() => deliverSlab(m, bytes));
  if (m.type === "strip") decodePool.charge(performance.now()-start, () => wasm.rg_decode_backlog(abi.handle));
  return accepted;
}

function configureDecoders() {
  const o = decodeOptions;
  const hw = decodeWorkerCap(o.deviceProfile ?? globalThis.navigator ?? {});
  const cap = Number.isInteger(o.decodeWorkers) ? Math.max(0, o.decodeWorkers) : hw;
  const jpeg = o.decoders?.jpeg ?? (o.decodeWorkers === 0 && !o.decoders?.jpegBitmap ? "wasm" : "auto");
  const native = jpeg === "native" || (jpeg === "auto" &&
    (typeof globalThis.ImageDecoder === "function" || typeof globalThis.createImageBitmap === "function"));
  wasm.rg_set_external_jpeg(abi.handle, native ? 1 : 0);
  localJpeg = new JpegFallback();
  decodePool = new DecodePool({ module:compiledModule, cap, epoch:wasm.rg_decode_epoch(abi.handle),
    url:o.decodeWorkerUrl ?? null,
    // An explicit decodeWorkerFactory always goes through the UI thread (and is retried).
    // Otherwise a nested Worker is tried first (literal new Worker(new URL(...)) for bundlers)
    // and the UI-thread bridge once after it fails to start.
    ...(o.mainDecodeWorkers ? { spawn:requestDecodePort } : { transports:[
      ...(typeof Worker === "function" ? [{ kind:"nested", spawn:o.decodeWorkerUrl
        ? (url) => new Worker(url, { type:"module" })
        : () => new Worker(new URL("./decode_worker.js", import.meta.url), { type: "module" }) }] : []),
      { kind:"bridge", spawn:requestDecodePort },
    ] }),
    caps:o.decoders, diskCache:diskCacheOptions.diskCache, diskCacheBytes:diskCacheOptions.diskCacheBytes,
    busy:() => current.live,
    // Decoders prepare protected reads through this agent, outside the lane's strip queue.
    auth:(m, reply, lane) => requestAgent
      ? requestAgent.serveDecoder(m, reply, lane)
      : reply({ type: "authReply", id: m.id, ok: false, error: { name: "RequestRejectedError", code: "no-scope", message: "Request rejected: no access scope" } }),
    // A lane admitted while an origin cools down must not send to it (e.g. the bridge fallback).
    seed:() => (requestAgent?.cooldowns.active() ?? []).map((c) => ({ type:"cooldown", ...c })),
    activate:(...args) => wasm.rg_activate_decoder(abi.handle,...args),
    lost:worker => { abi.decoderLost(worker); current.pump?.(); refreshReaders(); },
    consume:async (m, route, fresh) => {
      const id = m.fetchId;
      if (m.type === "resumeGet") {
        route.onHttpGet?.();
        return;
      }
      const fromL2 = m.transportSource === "l2";
      if (!fromL2 && (m.type === "headers" || m.type === "end") && !route.httpCounted) {
        route.httpCounted = true;
        route.onHttpGet?.();
      }
      if (!fromL2 && (m.type === "headers" || (m.type === "end" && m.proto))) {
        observeProto(route.url, {nextHopProtocol:m.proto});
        configureTransport(route.url,route.source,id);
      }
      if (m.cursor !== undefined && m.cursor > route.cursor) {
        const owned = abi.foregroundBytes(id, m.cursor - route.cursor);
        abi.remoteProgress(id, m.cursor);
        route.cursor = m.cursor;
        current.onBytes?.(owned);
      }
      switch (m.type) {
        case "headers":
          try { abi.remoteResponse(m); } catch (e) { abi.fetchFail(id,e.message); }
          break;
        case "tee":
        case "strip":
          await drainStrips(m, new Uint8Array(m.slab,0,m.byteLen), fresh);
          break;
        case "block": abi.remoteBlock(m); break;
        case "cancelled": abi.remoteCancelled(m); break;
        case "jpegFallback": abi.externalFailed(m); break;
        case "end":
          if (!fromL2 && m.sample?.rtt > 0 && m.sample.end > m.sample.start)
            abi.observeFetch(id,m.sample.rtt,m.sample.start,m.sample.end);
          if (m.ok) abi.fetchEnd(id,true);
          else abi.fetchFail(id,redactMessage(m.cause));
          // The route closes here, so a Cancel still queued in the engine never reaches the
          // worker: `end` is its acknowledgement. Without a cancelling lease this is a no-op.
          abi.remoteCancelled({...m, freed:0});
          if (!m.ok) {
            // Stale generations never reach here (the pool fences them): forward the typed cause.
            reportRequestError(m.diagnostic, { url: route.url, kind: requestKind(route.source), stamp: route.stamp,
              protectedRead: sourceMeta.get(sourceOwner(route.source))?.access === "protected" || Boolean(requestAgent?.route(route.url, requestKind(route.source))) });
          }
          break;
      }
      current.pump?.();
      refreshReaders();
    }
  });
}

// Browser JPEG decodes in flight. They belong to the engine's decode epoch, not to the run that
// issued them: a superseded or finished run's tile stays reserved until its rows or
// `externalFailed` arrive, and its successor waits for them. Only retire("abort"), which ends the
// epoch, aborts them all. Each reserved tile is charged to the arena, which bounds how many can
// pile up; the deadline hands a tile the browser never answers for to the WASM decoder.
const jpegDecodes = new Set();
const JPEG_DEADLINE_MS = 10_000;
async function externalDecode(rec) {
  const owner = abi.handle, {spec} = rec;
  const run = current;
  const ctrl = new AbortController();
  const deadline = setTimeout(() => ctrl.abort(), JPEG_DEADLINE_MS);
  jpegDecodes.add(ctrl);
  const fresh = () => abi.handle === owner && wasm.rg_decode_epoch(owner) === rec.epoch;
  try {
    const canUpload = () => fresh() && run === current && run.active && run.state === "streaming" &&
      !run.gated && isLocal() && native?.isRgba && !native.installing;
    const uploadBitmap = decodeOptions.decoders?.jpegBitmap && canUpload() && abi.bitmapTile(run.qid, rec)
      ? bitmap => {
        if (!canUpload()) return false;
        const desc = abi.bitmapTile(run.qid, rec);
        if (!desc) return false;
        const start = performance.now();
        const status = native.uploadBitmap(desc, bitmap);
        if ((status !== UPLOAD_STATUS.WRITTEN && status !== UPLOAD_STATUS.SKIPPED) || gl?.isContextLost?.()) return false;
        if (!abi.bitmapTile(run.qid, rec, true)) throw Error("Bitmap target changed during upload");
        if (status === UPLOAD_STATUS.WRITTEN) {
          const work = performance.now() - start;
          slice.charge(work);
          run.bitmapUploaded(desc, work);
        }
        return true;
      } : undefined;
    const pixels = await localJpeg.decode(rec.key, rec.blob, spec, {wasm, uploadBitmap, signal: ctrl.signal});
    if (pixels === null || !fresh()) return;
    const stride = spec.width * spec.spp, rows = Math.max(1, Math.floor((128 << 10) / stride));
    for (let rowStart = 0; rowStart < spec.height; rowStart += rows) {
      if (!await drainStrips({...rec, worker:255, rowStart},
        pixels.subarray(rowStart * stride, (rowStart + rows) * stride), fresh)) return;
    }
    if (fresh()) abi.remoteBlock({...rec, worker:255, end:0, rows:spec.height});
  } catch {
    // A tile the WASM decoder rejects too fails its query, which reports it at the next poll:
    // the command's own rejection only repeats that.
    try { if (fresh()) abi.externalFailed(rec); } catch {}
  } finally {
    clearTimeout(deadline);
    jpegDecodes.delete(ctrl);
    current.pump?.();
  }
}

// Planner exports that startup (the Abi scratch buffers, the engine, configureDecoders())
// and the decode pool call unconditionally.
const STARTUP_EXPORTS = [
  "rg_alloc", "rg_free", "rg_engine_new", "rg_command", "rg_poll",
  "rg_set_external_jpeg", "rg_decode_epoch", "rg_activate_decoder", "rg_decode_backlog",
];
let wasmPromise = null, compiledModule = null;
// The loaded profile (scripts/wasm-profiles.json), its verified capability flags, and the
// PixelGrid2D view module, imported only for a pixel-grid profile.
let wasmProfile = null, wasmCaps = null, pixelView = null;
function ensureWasm() {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      // `features` and the `analysis` alias pick the profile; a module that is not exactly that
      // profile (ABI version or any capability mask) fails startup instead of falling back.
      const profile = selectProfile({ features: decodeOptions?.features, analysis: decodeOptions?.analysis });
      const wasmUrl = profile.name === "full"
        ? new URL("../wasm/rg_full.wasm", import.meta.url)
        : profile.name === "analysis"
          ? new URL("../wasm/rg_analysis.wasm", import.meta.url)
          : new URL("../wasm/rg_wasm.wasm", import.meta.url);
      // Fails before any binary is fetched on a browser that cannot run it.
      await preflightWasm();
      const { instance, module } = await loadWasmModule(wasmUrl, {
        checkExports(ex) {
          if (!(ex?.memory?.buffer instanceof ArrayBuffer)) return "planner requires ordinary linear memory";
          // A binary without a version cannot be trusted to speak this ABI.
          if (typeof ex.rg_abi_version !== "function") return "WASM ABI mismatch: missing export rg_abi_version";
          const abiVersion = ex.rg_abi_version();
          if (abiVersion !== ABI_VERSION) return `WASM ABI mismatch: expected ${ABI_VERSION}, got ${abiVersion}`;
          // Every export startup calls before `ready`, so a partial build fails here classified
          // rather than as a TypeError inside configureDecoders().
          const missing = STARTUP_EXPORTS.filter((k) => typeof ex[k] !== "function");
          if (missing.length) return `WASM ABI mismatch: missing exports ${missing.join(", ")}`;
          // Serving the wrong profile is classified as an ABI mismatch too.
          return profileMismatch(ex, profile);
        },
      });
      const ex = instance.exports;
      const caps = capabilityFlags(verifyModule(ex, profile));
      const view = caps.pixelGrid ? pixelViewMod : null;
      compiledModule = module;
      const iPtr = ex.rg_alloc(INGEST_SLAB_BYTES);
      const eng = ex.rg_engine_new(16 * 1024 * 1024, 16);
      if (!iPtr || !eng) throw new Error("WASM scratch allocation failed");
      wasm = ex;
      memory = ex.memory;
      ingestPtr = iPtr;
      wasmProfile = profile;
      wasmCaps = caps;
      pixelView = view;
      abi = new Abi(ex, eng);
      abi.onTerminal = ({ query, kind, outcome }) => {
        if (!current.live || current.qid !== query || current.kind !== kind) return;
        // The engine drops a render whose undelivered manifest a residency change (a resized
        // drawable, say) made stale. Nobody asked for that: plan the view again. A cancel
        // while a manifest installs is that install failing, and is reported.
        const dropped = outcome === "cancelled" && current.displays && !current.retiring && !current.job;
        current.to(outcome);
        if (dropped) replanDropped();
      };
      limits = abi.limits();
      configureDecoders();
    })();
  }
  return wasmPromise;
}

// End the current run's host side, and the engine's side as `kind` says:
//   "settle"    host only: a submission follows and supersedes the run (its terminal event).
//   "supersede" the engine replaces the run, keeping its in-flight GETs for the next
//               submission to adopt.
//   "abort"     abort every in-flight GET and cancel the run.
// `by` names what replaces the run ("render" | "probe" | "series" | "analysis"), when something does: the
// run's `onEnd` receives it with the terminal state.
// The run first becomes `retiring`, so its pump and slice waits exit at once. The host side
// finishes an interrupted manifest installation so the renderer's tile set and draw list stay
// consistent for the next query (rare: a retire mid-install), settles streaming tiles and opens
// the pace gate. The run itself ends only on the session's terminal event.
function finishManifestInstall(run) {
  if (relay && native && abi?.handle) {
    abi.setNativeResidencyCap(native.byteCap);
    syncFixedGpuBytes();
  }
  clock.expireLabels();
  requestDraw();
  if (native && abi?.handle) {
    self.postMessage({
      type: "nativeView",
      ...(relay && { epoch: relay.epoch }),
      qid: run.view,
      viewportId: run.viewportId,
      rowStreaming: native.rowStreaming,
      proof: liveCounters(),
    });
  }
}

function retire(kind, by = null) {
  const run = current;
  if (run.live) {
    run.retiring = true;
    run.endedBy = by;
  }
  const job = run.job;
  run.job = null;
  if (job) {
    try {
      for (const _ of job) display.touch();
      display.touch();
      // The finished tiles are drawable: they bring their plan's floor.
      finishManifestInstall(run);
    } catch {
      if (native?.publishedOverview) {
        display.touch();
        requestDraw();
      } else dropAllTiles("retire: interrupted install failed");
    }
  }
  if (native?.overview) {
    native.cancelOverview();
    display.touch();
    requestDraw();
  }
  // Which streamed tiles count as complete is Rust's call: it reads the engine's completed set.
  if (native?.streaming) native.streaming = false;
  run.gate?.open("retire");
  for (const wake of run.steps.waiters.splice(0)) wake();
  if (!run.live) current = idleRun();
  if (kind === "abort") {
    runAllowsPrefetch = false;
    applyPrefetchPolicy();
    for (const ctrl of activeControllers.values()) ctrl.abort();
    activeControllers.clear();
    for (const ctrl of jpegDecodes) ctrl.abort();
  }
  if (abi?.handle) {
    if (kind === "abort") { abi.cancelActive(); localJpeg?.clear(); decodePool?.reset(wasm.rg_decode_epoch(abi.handle)); }
    else if (kind === "supersede") abi.supersedeActive();
  }
  refreshReaders();
}

// Replace the current run transactionally: settle the host side first so any in-progress
// install finishes cleanly before the engine supersedes the predecessor (preserving shared
// in-flight GETs), then run `submitFn` (`by` is the kind of run it submits). If `submitFn`
// throws before the replacement is installed, abort the predecessor through the session so no
// retiring run is ever stranded, and plan the view it displayed again.
function replaceRun(submitFn, by) {
  retire("settle", by);
  try {
    return submitFn();
  } catch (err) {
    if (current.live && current.retiring) {
      const { displays } = current;
      retire("abort");
      if (displays) replanDropped();
    }
    throw err;
  }
}

function isLutOpaque(lut) {
  if (!lut) return true;
  for (let i = 3; i < lut.length; i += 4) if (lut[i] !== 255) return false;
  return true;
}

// Without an explicit `discrete`, custom palettes and the land-cover ramps are categorical.
function isDiscreteStyle({ rampKind = 0, paletteBytes = null, discrete = null }) {
  return discrete !== null && discrete !== undefined
    ? Boolean(discrete)
    : (paletteBytes instanceof Uint8Array || rampKind === 4 || rampKind === 5 || rampKind === 6 || rampKind === "nlcd" || rampKind === "worldcover");
}

function resolveStyle({ vmin, vmax, resample = 1, rampKind = 0, paletteBytes = null, discrete = null, rgbIrBytes = null }) {
  if (rgbIrBytes) {
    return {
      rgb: true,
      vmin,
      vmax,
      bilinear: resample === 1,
      discrete: false,
      lut: null,
      rampKind: undefined,
      lutOpaque: true,
    };
  }
  if (paletteBytes !== null && paletteBytes !== undefined) {
    if (!(paletteBytes instanceof Uint8Array) || paletteBytes.byteLength !== 1024) {
      throw Error("Custom paletteBytes must be a 1024-byte Uint8Array");
    }
  }
  const hasCustom = paletteBytes instanceof Uint8Array;
  const isDiscrete = isDiscreteStyle({ rampKind, paletteBytes, discrete });
  let lut = null;
  let nextRampKind = native?.rampKind;
  if (hasCustom) {
    lut = paletteBytes;
    nextRampKind = -1;
  } else if (rampKind !== native?.rampKind) {
    if (abi) {
      lut = typeof rampKind === "string"
        ? abi.rampLutByName(rampKind)
        : abi.rampLut(rampKind);
      if (!lut) throw Error("Invalid native color ramp");
    } else if (typeof rampKind === "string" ? !rampKind.trim() : (!Number.isInteger(rampKind) || rampKind < 0 || rampKind > 5)) {
      throw Error("Invalid native color ramp");
    }
    nextRampKind = rampKind;
  }
  const lutAlphaOpaque = lut ? isLutOpaque(lut) : (native?.lutAlphaOpaque ?? true);
  return {
    rgb: false,
    vmin,
    vmax,
    bilinear: resample === 1 && !isDiscrete,
    discrete: isDiscrete,
    lut,
    rampKind: nextRampKind,
    lutAlphaOpaque,
    lutOpaque: !isDiscrete && lutAlphaOpaque,
  };
}

function applyStyle(resolved) {
  if (resolved.rgb) {
    // lutAlphaOpaque is strictly a property of the uploaded LUT texture, which RGB never modifies.
    native.lutOpaque = true;
    native.style(resolved.vmin, resolved.vmax, resolved.bilinear, null, false);
    requestDraw();
    return;
  }
  if (resolved.lut) {
    native.rampKind = resolved.rampKind;
    native.lutAlphaOpaque = resolved.lutAlphaOpaque;
    // Sample 64 LUT entries for the HUD sparkline, one per 1/64 of the stretch.
    rampColors = Array.from({ length: 64 }, (_, i) => {
      const offset = 4 * (4 * i + 2);
      return `rgb(${resolved.lut[offset]} ${resolved.lut[offset + 1]} ${resolved.lut[offset + 2]})`;
    });
  }
  native.lutOpaque = resolved.lutOpaque;
  native.style(resolved.vmin, resolved.vmax, resolved.bilinear, resolved.lut, resolved.discrete);
  requestDraw();
}

function updateStyle(styleMsg) {
  applyStyle(resolveStyle(styleMsg));
}

// Only zero alpha changes which scene wins stencil. Encode the set of
// rejected indices, using the resident LUT when resolveStyle skipped upload.
function zeroAlphaMask(lut) {
  let mask = "";
  for (let i = 0; i < 256; i++) if (lut[4 * i + 3] === 0) mask += String.fromCharCode(i);
  return mask;
}

function canRestyleOverview(signature, desired) {
  return signature?.scalar && signature.query === submittedQid && !desired.rgb &&
    signature.bilinear === desired.bilinear && signature.discrete === desired.discrete &&
    (!signature.continuousHasTransparent ||
      (signature.vmin === desired.vmin && signature.vmax === desired.vmax)) &&
    signature.zeroAlphaMask === zeroAlphaMask(desired.lut ?? native.lutCopy);
}

function needsReplan(planned, desired) {
  // The engine gave the plan up (`abi.onTerminal`): plan again whatever the style. A job that
  // runs now does so when it ends.
  const dropped = Boolean(planned?.dropped) && !(current.live && current.oneShot);
  if (!planned || planned.kind === "composite" || planned.kind === "patches" || !pagedActive()) {
    return { replan: dropped, filterUpgrade: false };
  }
  const mosaic = planned.kind === "mosaic";
  const upgradingBilinear = current.live && current.filter === "upgrading" && desired.bilinear;
  const filterUpgrade = mosaic && !planned.bilinear && desired.bilinear && !upgradingBilinear;
  const needsPages = !mosaic || !isLocal() || (native?.pagedScenes?.some(scene => scene.levels.length > 1) ?? false);
  const lutExposed = mosaic && planned.lutOpaque === true && desired.lutOpaque === false;
  const filterChanged = !upgradingBilinear && desired.bilinear !== planned.bilinear && (filterUpgrade || needsPages);
  return { replan: dropped || filterChanged || lutExposed, filterUpgrade };
}

// The displayed render ended before its view was complete, and the host asked for neither.
function replanDropped() {
  if (!submission.token) return;
  submission.replan({ ...submission.token.planned, dropped: true });
  scheduleReplan();
}

// Submit the displayed query again on a later macrotask, if its plan is still out of date by then.
function scheduleReplan() {
  submission.scheduleReplan(({ msg: latest, planned }) => {
    if (surface.name !== "active" || relay?.suspended) return;
    let desired;
    try { desired = resolveStyle(latest); } catch { return; }
    const check = needsReplan(planned, desired);
    if (!check.replan) return;
    void submit({ ...latest, coldReload: false, forceReplay: false },
      { camera: replayCamera(), filterUpgrade: check.filterUpgrade, resubmit: true });
  });
}

// Re-bin the completed sketch of `query` for a style (empty once the engine dropped the query).
function sketchBins(query, { vmin, vmax }) {
  return abi.sketchRebin(query, vmin, vmax, 64);
}

function readSketch(style, query) {
  const r = abi.sketchSummary(query);
  if (!r) return null;
  const [valid, invalid, min, max, mean, stddev, p2, p50, p98] = r;
  return { valid, invalid, min, max, mean, stddev, p2, p50, p98, bins: sketchBins(query, style) };
}

// Exact engine readout from the warm block cache (never fetches, never renders).
// Scalar layers report `value`; True-Color layers report the `rgb` channel values before the
// stretch plus the displayed `rgba` texel.
function exactAt(x, y, pixel = false) {
  if (!abi?.handle) return null;
  const hit = pixel ? abi.inspectPixel(x, y) : abi.inspect(x, y);
  if (!hit) return null;
  const r = hit.values;
  const rgb = hit.rgb;
  const packed = r[9];
  const mosaic = submission.token?.msg.type === "nativeMosaic3857";
  return {
    ...(mosaic && hit.scene !== 0xffffffff ? { scene: hit.scene } : {}),
    kind: rgb ? "rgb" : "scalar",
    valid: r[0] === 1,
    value: r[1],
    srcX: r[2],
    srcY: r[3],
    ifd: r[4],
    raw: r[5],
    rgb: rgb ? [r[6], r[7], r[8]] : null,
    rgba: rgb ? [packed & 255, (packed >>> 8) & 255, (packed >>> 16) & 255, (packed >>> 24) & 255] : null,
  };
}

// Value @ cursor: the exact drawn R32UI texel (native GPU mode, scalar layers) plus the engine
// readout. Pure reads: no draw is requested and no query is touched.
function inspectAt(x, y, pixel = false) {
  // Inspection answers for the frame on screen: none after a clear, a resize or a below-floor
  // frame (background or coarse preview), none mid-install (nothing is drawn then), and none
  // while the renderer holds tiles newer than the last frame (`display.inspectable`): the
  // screen would show older values than the lookup reads. The engine's exact readout answers.
  const gpu = !submission.token?.msg.composite && nativeMode && isLocal() && contextOf().name === "active" && !frameCleared && !native.installing &&
    display.inspectable && Boolean(native.isPixelGrid) === pixel ? native.lookup(x, y) : null;
  // A provisional tile retained from the previous view has no exact engine readout.
  return { gpu, exact: gpu?.fallback || native?.overview ? null : exactAt(x, y, pixel) };
}

// A BAND node stores its input slot and two literal f32 calibration coefficients.
function scenePrograms(ir, scenes) {
  if (!ir || !scenes?.some(s => s.inputs?.some(i => i.scale != null || i.addOffset != null))) return [];
  // Operand lengths of the SSA tags in expr.js, excluding the one-byte tag.
  // Tags 0..14 are pointwise; tags 15..25 are spatial stencils inside the version-1 envelope.
  const sizes = [9, 4, 4, 4, 4, 4, 2, 2, 2, 10, 4, 4, 6, 4, 2, 4, 4, 4, 4, 2, 2, 2, 4, 2, 8, 8];
  let changed = false;
  const programs = scenes.map(scene => {
    const bytes = Uint8Array.from(ir), view = new DataView(bytes.buffer);
    if (bytes.length < 2) throw Error("Invalid expression IR");
    let nodes = view.getUint16(0, true);
    let at = 2;
    if (nodes === 0) {
      if (bytes.length < 5 || view.getUint8(2) !== 1) throw Error("Invalid expression IR");
      nodes = view.getUint16(3, true);
      at = 5;
    }
    for (let i = 0; i < nodes; i++) {
      const tag = view.getUint8(at++);
      if (sizes[tag] === undefined || at + sizes[tag] > bytes.length) throw Error("Invalid expression IR");
      if (tag === 0) {
        const input = scene.inputs[bytes[at]];
        for (const [offset, coefficient] of [[at + 1, input?.scale], [at + 5, input?.addOffset]]) {
          if (coefficient == null) continue;
          if (!Number.isFinite(coefficient) || !Number.isFinite(Math.fround(coefficient))) throw Error("Invalid scene calibration");
          if (!Object.is(view.getFloat32(offset, true), Math.fround(coefficient))) {
            view.setFloat32(offset, coefficient, true);
            changed = true;
          }
        }
      }
      at += sizes[tag];
    }
    return bytes;
  });
  return changed ? programs : [];
}

// A scene coefficient overrides the corresponding band operand. Start from the
// original IR on every edit so a warm calibration change never compounds.
function prepareRenderPrograms(msg) {
  const mosaic = msg.type === "nativeMosaic3857";
  const scenes = mosaic ? msg.scenes : msg.inputs ? [{ inputs: msg.inputs }] : null;
  if (!scenes || msg.sceneValues) return msg;
  if (msg.rgbIrBytes) {
    // Keep the shared program when all referenced bands have the same
    // coefficients. Otherwise send R/G/B triplets in canonical painter order.
    const channels = msg.rgbIrBytes.map(ir => scenePrograms(ir, scenes));
    if (channels.every(programs => !programs.length)) return msg;
    const rgbIrBytes = channels.map((programs, c) => programs[0] ?? msg.rgbIrBytes[c]);
    const varies = channels.some((programs, c) =>
      programs.some(p => p.some((byte, i) => byte !== rgbIrBytes[c][i])));
    if (!varies) return { ...msg, rgbIrBytes };
    const sceneValues = scenes.flatMap((_, i) => channels.map((programs, c) => programs[i] ?? rgbIrBytes[c]));
    return { ...msg, rgbIrBytes, sceneValues };
  }
  const sceneValues = scenePrograms(msg.irBytes, scenes);
  const sceneKeys = scenePrograms(msg.composite?.keyIr, scenes);
  if (!sceneValues.length && !sceneKeys.length) return msg;
  if (mosaic && msg.composite) return { ...msg, sceneValues, sceneKeys };
  const irBytes = sceneValues[0];
  const varies = sceneValues.some(p => p.some((byte, i) => byte !== irBytes[i]));
  return varies ? { ...msg, sceneValues } : { ...msg, irBytes };
}

// Header probes and fetching point drills share the same cancellable network pump.
async function probe(msg) {
  const series = msg.type === "inspectSeries";
  const started = performance.now();
  const ready = new Set();
  const fail = (message) => self.postMessage({ type: series ? "seriesError" : "probeError", seq: msg.seq, message: redactMessage(message) });
  try {
    if (!wasm) await ensureWasm();
    if (contextOf().name !== "active") throw Error("WebGL context lost");
    const previous = submission.token?.msg;
    const scenes = msg.scenes ?? previous?.scenes ?? (previous?.inputs || previous?.sources ?
      [{inputs: previous.inputs ?? previous.sources.map(url => ({url}))}] : null);
    if (series && !scenes) throw Error("No active stack; supply scenes for a series");
    const stack = series && scenes ? mosaicScenes({
      scenes,
      sourceRevision: msg.sourceRevision ?? (!msg.scenes ? previous?.sourceRevision : undefined),
    }, 1024) : null;
    const sources = series ? stack?.inputs.map(i => i.url) ?? [] : msg.sources;
    if (!series && (!Array.isArray(sources) || !sources.length || sources.length > limits.maxProbeSources)) {
      throw Error(`probe needs 1..${limits.maxProbeSources} source URLs`);
    }
    const { srcIds, cacheOffSources } = stack?.inputs
      ? resolveSources(sources, stack.inputs, msg.sourceRevision, { updateCachePolicy: false })
      : (() => {
          const ids = sources.map(url => resolveSource(url, msg.sourceRevision));
          return { srcIds: ids, cacheOffSources: new Set(ids.filter(id => sourceMeta.get(id)?.cacheOff)) };
        })();
    const args = stack ? {bindings:srcIds.flatMap((id,i) => [id,stack.inputs[i].band]),
      counts:stack.counts,nScenes:stack.counts.length,x:msg.x,y:msg.y,level:msg.level,
      ir:msg.irBytes ?? previous?.irBytes} : null;
    if (args) args.sceneValues = scenePrograms(args.ir, scenes);
    const label = sample => {
      const scene = scenes?.[sample.scene];
      return {...sample, ...(scene?.id != null ? {id:scene.id}:{}), ...(scene?.datetime != null ? {datetime:scene.datetime}:{})};
    };
    const publish = sample => {
      if (ready.has(sample.scene)) return;
      ready.add(sample.scene);
      self.postMessage({type:"seriesSample",seq:msg.seq,sample:label(sample)});
    };
    let fromCache = 0;
    const done = (samples,bytesFetched,httpGets) => {
      samples.forEach(publish);
      self.postMessage({type:"inspectedSeries",seq:msg.seq,result:{x:msg.x,y:msg.y,samples:samples.map(label),
        bytesFetched,httpGets,fromCache,ms:performance.now()-started}});
    };
    let warm = null, warmReady = null;
    if (series) {
      warm = abi.inspectSeries(msg.x, msg.y, msg.level, args);
      warmReady = [];
      const warmScenes = new Set();
      for (const sample of warm) {
        if (!["not-resident", "error"].includes(sample.status) && !warmScenes.has(sample.scene)) {
          warmScenes.add(sample.scene);
          warmReady.push(sample);
        }
        if (["ok", "nodata"].includes(sample.status)) fromCache++;
      }
      if (!msg.fetch || (warm.length && warmScenes.size === warm.length)) {
        warmReady.forEach(publish);
        return done(warm, 0, 0);
      }
    }
    if (stack?.inputs) {
      for (const id of srcIds) {
        const meta = sourceMeta.get(id);
        if (meta) meta.cacheOff = cacheOffSources.has(id);
      }
    }
    sources.forEach((url, i) => configureTransport(url, srcIds[i]));
    runOneShot(msg, {
      kind: series ? "series" : "probe", cacheOffSources, fail,
      submit: () => series ? abi.submit("pointSeries", args, { sceneValues: args.sceneValues }) : abi.submit("probe", { sources: srcIds }),
      started() {
        if (series) {
          self.postMessage({ type: "seriesStarted", seq: msg.seq });
          warmReady.forEach(publish);
        }
      },
      sample: series ? publish : null,
      end(run, state, record, bytesMeta, httpGets) {
        if (series) {
          if (state === "done") done(record.series,bytesMeta,httpGets);
          else fail(run.error ?? (run.message || `Series ${state}`));
          return;
        }
        if (state === "done") {
          // [min_x, min_y, max_x, max_y, width, height] per source, or null without usable georeferencing.
          const bounds = srcIds.map((id) => abi.sourceBounds(id));
          self.postMessage({ type: "probed", seq: msg.seq, sources, bounds, bytesMeta, httpGets });
        } else if (state === "failed" || run.error) {
          fail(run.error ?? run.message);
        } else if (state === "cancelled") {
          const message = "Probe cancelled";
          self.postMessage({ type: "probeError", seq: msg.seq, superseded: false, cancelled: true, message, error: message });
        } else {
          const message = "Probe superseded by a newer request";
          self.postMessage({ type: "probeError", seq: msg.seq, superseded: true, message, error: message });
        }
      },
    });
  } catch (err) {
    fail(err.message);
  }
}

function analyze(msg) {
  const fail = message => self.postMessage({type:"analysisError", seq:msg.seq, message: redactMessage(message)});
  try {
    if (msg.operation === "zonal") {
      if (!abi?.supportsZonalStats) throw Error("Unsupported analysis: WASM lacks zonal-stats");
    } else if (!abi?.supportsContours || !["contours","isobands","polygonize"].includes(msg.operation)) {
      throw Error("Unsupported vector analysis: WASM lacks contours");
    }
    if (contextOf().name !== "active") throw Error("WebGL context lost");
    const {inputs, irBytes} = msg;
    const sources = inputs.map(i => i.url);
    const {srcIds, cacheOffSources} = resolveSources(sources, inputs, msg.sourceRevision);
    const ir = scenePrograms(irBytes, [{inputs}])[0] ?? irBytes;
    const bindings = srcIds.flatMap((id,i) => [id, inputs[i].band ?? 0]);
    sources.forEach((url,i) => configureTransport(url, srcIds[i]));
    runOneShot(msg, {
      kind:"analysis", cacheOffSources, fail,
      submit: () => abi.submit("analysis", {...msg, bindings, ir}),
      end(run, state, record, bytesFetched, httpGets) {
        if (state === "done") {
          const {result} = record;
          self.postMessage({type:"analysisResult", seq:msg.seq, result, bytesFetched, httpGets},
            result instanceof Uint8Array ? [result.buffer] : []);
        }
        else fail(run.error ?? (run.message || `Analysis ${state}`));
      },
    });
  } catch (err) {
    fail(err.message);
  }
}

// All non-display jobs share the session terminal hook, network pump and read credits.
function runOneShot(msg, {kind, cacheOffSources, submit, started, sample, end, fail}) {
  const run = replaceRun(() => {
    const qid = submit();
    submittedQid = 0;
    return current = new Run(kind === "series" ? "render" : kind, qid, "planning", { manifests: false });
  }, kind);
  // The job is newer than a re-plan still scheduled for the display, which resumes after it.
  const replan = submission.cancelReplan();
  run.oneShot = kind;
  let completed, httpGets = 0, bytesMeta = 0;
  run.onEnd = state => {
    // A settled run can remain current until the next submission. Release
    // closures holding the request geometry and terminal buffer immediately.
    run.onEnd = run.pump = run.onBytes = null;
    end(run, state, completed, bytesMeta, httpGets);
    if (replan && submission.token) scheduleReplan();
  };
  started?.();
  // Bound the number of cells between opportunities to handle cancellation.
  const work = kind === "analysis" && msg.operation !== "zonal" ? 65536 : 1_000_000;
  const pump = () => {
    if (!run.active) return;
    try {
      while (true) {
        const rec = abi.poll(work);
        const code = rec.code;
        if (code === POLL.readCredit) { creditWaiters.get(rec.fetchId)?.(); continue; }
        if (code === 0) break;
        if (code === 1 || code === POLL.fetchWhole) {
          const onHttpGet = rec.class !== "speculative" ? () => { httpGets++; totals.httpGets++; } : null;
          void startFetch(rec.fetchId, rec.source, rec.offset, rec.len, false, true, rec.class, { mode: rec.mode,
            bypassL2: cacheOffSources.has(sourceOwner(rec.source)),
            onHttpGet,
          });
        } else if (code === POLL.seriesSample && sample) {
          sample(rec.sample);
        } else if (code === (kind === "analysis" ? POLL.analysisDone : POLL.done)) {
          completed = rec;
          run.to("done");
          break;
        } else if (code === 4) {
          setTimeout(pump, 0);
          break;
        } else if (code === POLL.extendDecode) {
          decodePool.extend(rec);
        } else if (code === POLL.externalDecode) {
          void externalDecode(rec);
        } else if (code === POLL.decodeFetch) {
          const onHttpGet = () => { httpGets++; totals.httpGets++; };
          const owner = sourceOwner(rec.source);
          decodePool.dispatch(rec, {
            validator: abi.fetchValidator(rec.fetchId),
            url: fetchUrl(rec.source),
            revision: sourceMeta.get(owner)?.revision ?? null,
            scope: l2Scope(rec.source, fetchUrl(rec.source)),
            auth: decoderAuth(rec.source, fetchUrl(rec.source)),
            http: decoderHttp(rec.source, fetchUrl(rec.source)),
            bypassL2: cacheOffSources.has(owner),
            onHttpGet,
            stamp: requestStamp(),
            measure: true,
            ...fetchTimeouts,
          });
        } else if (code === 5) {
          decodePool.cancel(rec.fetchId);
          activeControllers.get(rec.fetchId)?.abort();
          activeControllers.delete(rec.fetchId);
        } else if (code < 0) {
          run.to("failed", { message: rec.message || "Engine returned failure state" });
          retire("abort");
          break;
        } else {
          throw Error(`unexpected ${kind} poll code ${code}`);
        }
      }
    } catch (err) {
      if (run.live) {
        run.error = err.message;
        retire("abort");
        // A decoder error after consuming AnalysisDone leaves no session
        // terminal for cancelActive to deliver.
        if (kind === "analysis" && run.live) run.to("failed", {message:err.message});
      } else fail(err.message);
    }
  };
  attach(run, {
    pump,
    seq: msg.seq,
    error: null,
    async waitForSlice() {},
    measureNetwork: true,
    onBytes(n) { bytesMeta += n; },
    bytesPerMs: 0,
    maxSlice: INGEST_SLAB_BYTES,
  });
  pump();
}

// `camera`: the display state a replay keeps (see replayCamera()).
// `filterUpgrade`: sample nearest until the replacement's filter donors are ready.
// `resubmit`: `msg` re-sends the host's last submit, so the camera moved since it survives.
async function submit(msg, { camera = null, filterUpgrade = false, resubmit = false } = {}) {
  // With the engine up, reject a mosaic over its live limits before anything (the active run,
  // the replay token) is touched. Before init nothing is active; runQuery re-checks.
  if (limits && msg.type === "nativeMosaic3857") {
    try { mosaicScenes(msg); } catch (err) {
      self.postMessage({ type: "error", message: err.message, qid: 0, viewportId: msg.viewportId });
      return;
    }
  }
  cancelSample();
  if (resubmit) self.postMessage({ type: "replayStarted", viewportId: msg.viewportId });
  try {
    msg = prepareRenderPrograms(msg);
  } catch (err) {
    // Never replay an older source or pair it with the rejected expression.
    retire("abort");
    submission.forget();
    submittedQid = 0;
    self.postMessage({ type: "error", message: redactMessage(err.message), qid: 0, viewportId: msg.viewportId });
    return;
  }
  // Phase one: record the submit. It is accepted (`commitSubmit`) only once `abi.submit`
  // returns its qid in runQuery(), and rolled back if anything throws before that.
  if (resubmit && submission.token) {
    submission.resubmit(msg);
  } else {
    movedCamera = null;
    submission.prepare(msg);
  }
  const { epoch: submitted } = submission.token;
  const stale = (gen) => submission.token?.epoch !== submitted || gen !== generation || relay?.suspended;
  const context = contextOf();
  if (context.name === "failed") {
    // A successful restore replays `replay`, so nothing else is left to do here.
    if (context.retryOnSubmit) requestRestore(false);
    else reportContext("failed", context.reason);
    return;
  }
  // A suspended relay only records the query: `relayResync` restarts it.
  if (surface.name !== "active" || relay?.suspended) return;
  const epoch = generation;
  try {
    if (!wasm) await ensureWasm();
    if (stale(epoch)) return;
    const query = submission.token.msg;
    if (NATIVE_TYPES.includes(query.type) && (capabilities.reason || !pagedActive())) {
      fallback(query, capabilities.reason ?? capabilities.pagedReason ?? "GPU page pool disabled", { camera, scope: "device" });
    } else {
      runQuery(query, { camera, filterUpgrade });
      // Screen Patches render the submitted view; show the replay's camera.
      if (camera && !nativeMode) applyCamera(camera);
    }
  } catch (err) {
    if (stale(epoch)) return;
    retire("abort");
    submission.reject(submitted);
    self.postMessage({ type: "error", message: redactMessage(err.message), qid: 0, viewportId: msg.viewportId });
  }
}

// `qid` is the engine query the report concerns, or 0 if none was submitted. `camera` is the
// display state a replay keeps (see replayCamera()). `scope` says what the reason is about:
//   "device"  this device/session cannot render natively at all (failed capability probe, page
//             pool unavailable, renderer construction failed): later renders fall back too;
//   "query"   this one query missed (its GPU budget cannot fit it): the next may render natively.
function fallback(msg, reason, { qid = 0, camera = null, claimTarget, scope = "query" } = {}) {
  const stamp = { qid, viewportId: msg.viewportId, scope };
  if (relay) {
    // Screen patches need a worker-owned canvas; a relayed host has none. End the run the
    // rejected submission replaced: left live it would keep streaming into a view the host
    // was told failed.
    retire("abort");
    self.postMessage({ type: "error", message: redactMessage(reason), fallback: true, ...(claimTarget && { claimTarget }), ...stamp });
    return;
  }
  // Screen Patches composite one source set; a mosaic has no patch fallback.
  if (msg.type === "nativeMosaic3857") {
    // retire("abort") ends the run, so its plan no longer floors the drawable.
    retire("abort");
    if (capabilities) byteCap = Math.min(msg.gpuBytes ?? capabilities.gpuBudgetBytes, capabilities.gpuBudgetBytes);
    const message = "Native mosaic unavailable: " + reason;
    // A planner budget miss on a transient pan or zoom leaves the displayed manifest valid:
    // keep painting it while it still fits this cap. Its floor still gates every frame
    // (paintMode()), and frames republish its labels, so neither is retracted here.
    if (native?.mosaicClaims && !capabilities?.reason && ledger.bytes - bufferBytes + 8 <= byteCap) {
      patches.release();
      if (gl && surface.name === "active") {
        sizeNative(Infinity, { defer: true });
        requestDraw();
      }
      self.postMessage({ type: "error", message: redactMessage(message), ...stamp });
      return;
    }
    // Otherwise release what an earlier, larger budget kept resident, native tiles or Screen
    // Patches. Nothing replaces them, and this submit's cap may be below them (a capability
    // fallback never reaches runQuery's cap).
    disposeNative(false);
    dropAllTiles("fallback");
    patches.release();
    retractLabels();
    if (gl && surface.name === "active") {
      sizeNative();
      clearDrawable();
    }
    self.postMessage({ type: "error", message: redactMessage(message), ...stamp });
    return;
  }
  // PixelGrid2D has no Mercator Screen Patches fallback: fail explicitly.
  if (msg.type === "pixelGrid2D") {
    retire("abort");
    if (capabilities) byteCap = Math.min(msg.gpuBytes ?? capabilities.gpuBudgetBytes, capabilities.gpuBudgetBytes);
    disposeNative(false);
    dropAllTiles("fallback");
    patches.release();
    retractLabels();
    if (gl && surface.name === "active") {
      sizeNative();
      clearDrawable();
    }
    self.postMessage({ type: "error", message: "PixelGrid2D unavailable: " + reason, ...stamp });
    return;
  }
  // The replay is patches from here on: a later restyle or resubmission must not treat it as
  // native. It may carry a newer style than `msg`.
  const patchQuery = { type: "viewport3857", slowMo: "off" };
  if (msg.slowMo && msg.slowMo !== "off") patchQuery.suspendPrefetch = true;
  const next = { ...(submission.token?.msg ?? msg), ...patchQuery };
  submission.amend(patchQuery);
  self.postMessage({ type: "mode", mode: "patches", viewportId: msg.viewportId, scope });
  self.postMessage({ type: "fallback", reason, ...stamp });
  runQuery(next);
  // A replay keeps the camera moved since its submit.
  if (camera) applyCamera(camera);
}

// Apply a camera: the host's `camera` message, or the camera a replay keeps.
function applyCamera(msg) {
  clock.markPan(nativeMode);
  curBounds = msg.bounds;
  if (msg.width && msg.height) {
    if (nativeMode) {
      fullWidth = msg.width;
      fullHeight = msg.height;
      dpr = Math.max(1, msg.dpr ?? dpr);
    } else if (gl && surface.name === "active") {
      const scale = fitScale(msg.width, msg.height, (byteCap - patches.bytes) / 8);
      resize(Math.max(1, Math.floor(msg.width * scale)), Math.max(1, Math.floor(msg.height * scale)));
    }
  }
  requestDraw();
}

function openContext() {
  // The transferred canvas may arrive at an arbitrarily large device DPR.
  // Defer allocating its drawable until limits and the query size are known.
  canvas.width = canvas.height = 1;
  gl = initWebGL2(canvas);
  bufferBytes = gl ? 8 : 0;
  ledger.account(bufferBytes);
  timerExt = gl?.getExtension?.("EXT_disjoint_timer_query_webgl2");
  if (!timerExt?.TIME_ELAPSED_EXT) timerExt = null;
  capabilities = NativeRenderer.capabilities(gl, deviceProfile, ledger, { pagedNative: Boolean(pagedOption) });
  byteCap = capabilities.gpuBudgetBytes;
}
function reportContext(state, reason) {
  self.postMessage({ type: "context", state, generation, reason });
}

// Move the context to `next`, keeping the page's visibility, and tell the host.
function setContext(next) {
  transition(surface.name === "hidden" ? hiddenOver(next) : next);
  reportContext(next.name, next.reason);
}

// `retryOnSubmit` is what a "failed" outcome of this attempt will allow.
function requestRestore(retryOnSubmit) {
  const restoring = { name: "restoring", retryOnSubmit };
  // A hidden page defers the probe (and its report) until it is shown.
  if (surface.name === "hidden") transition(hiddenOver(restoring));
  else restoreContext(restoring);
}

function restoreContext(restoring) {
  setContext(restoring);
  try {
    openContext();
    if (!gl) throw Error("Restored WebGL2 context unavailable");
    setContext(ACTIVE);
    reportReady("restored");
    if (submission.token) void submit(submission.token.msg, { camera: replayCamera(), resubmit: true });
    else if (frameCleared) requestDraw();
  } catch (error) {
    if (glProg) gl?.deleteProgram(glProg);
    glProg = gl = null;
    ledger.account(-bufferBytes);
    bufferBytes = 0;
    setContext({ name: "failed", retryOnSubmit: restoring.retryOnSubmit, reason: error.message });
  }
}

function reportReady(type) {
  self.postMessage({ type, renderer: relay ? "relay" : gl ? "webgl2" : "2d", capabilities: {...capabilities, ...wasmCaps},
    profile: wasmProfile.name, features: [...wasmProfile.features],
    ...(relay && gpuExprOption ? {cursorModule:compiledModule} : {}),
    tier: capabilities.tier, gpuBudgetBytes: capabilities.gpuBudgetBytes, generation });
}

function relaySink(epoch, window) {
  const sink = {
    epoch, window, inflight: 0, ops: [], transfer: [], bytes: 0, queued: false, suspended: false,
    op(op, transfer = [], bytes = 0) {
      if (this.suspended) return;
      // Count before flushing so a long synchronous pump gates mid-batch.
      this.ops.push(op);
      this.transfer.push(...transfer);
      this.bytes += bytes;
      this.inflight += bytes;
      if (this.queued) return;
      this.queued = true;
      queueMicrotask(() => this.flush());
    },
    flush() {
      this.queued = false;
      if (this.suspended || !this.ops.length) {
        this.ops = [];
        this.transfer = [];
        this.bytes = 0;
        return;
      }
      const ops = this.ops, transfer = this.transfer, bytes = this.bytes;
      this.ops = [];
      this.transfer = [];
      this.bytes = 0;
      self.postMessage({ type: "relay", epoch: this.epoch, ops, bytes }, transfer);
    },
  };
  return sink;
}

function normalizeRelayCapabilities(caps = {}, prev = null) {
  const maxTextureSize = Number(caps.maxTextureSize);
  const gpuBudgetBytes = Number(caps.gpuBudgetBytes);
  return {
    tested: true, reason: null, relay: true,
    maxTextureSize: Number.isFinite(maxTextureSize) && maxTextureSize > 0 ? maxTextureSize : (prev?.maxTextureSize ?? 4096),
    gpuBudgetBytes: Number.isFinite(gpuBudgetBytes) && gpuBudgetBytes > 0 ? gpuBudgetBytes : (prev?.gpuBudgetBytes ?? 64 * 1024 * 1024),
    tier: caps.tier ?? prev?.tier ?? "relay",
    df64Verified: caps.df64Verified !== undefined ? Boolean(caps.df64Verified) : (prev?.df64Verified ?? false),
    // The host's probe decides whether its context can hold the page pool.
    stackLimit: caps.stackLimit ?? 0,
    gpuExpr: caps.gpuExpr === true,
    rawFixedBytes: caps.rawFixedBytes ?? 0,
    pagedNative: caps.pagedNative === true,
    maxArrayTextureLayers: Number(caps.maxArrayTextureLayers) || 0,
  };
}

function initRelay(msg) {
  relay = relaySink(msg.epoch ?? 0, Math.max(1 << 20, msg.relayWindow ?? RELAY_WINDOW));
  canvas = { width: 1, height: 1 };
  gl = null; // The host owns the context; the worker holds no GL objects.
  bufferBytes = 0;
  capabilities = normalizeRelayCapabilities(msg.capabilities);
  byteCap = capabilities.gpuBudgetBytes;
}

self.onmessage = async (ev) => {
  // Every message handler starts a fresh event-loop turn.
  slice.newTurn();
  const msg = ev.data;
  if (msg.type === "installHeaderPack" || msg.type === "attachBlockStats") {
    try {
      await ensureWasm();
      if (msg.type === "installHeaderPack") {
        // Packs claim sources by path + version only: a pack read under another scope never installs here.
        if (msg.scopeId != null && msg.scopeId !== scope.scopeId) throw new Error("Header pack belongs to another access scope");
        const entries = abi.installHeaderPack(msg.bytes, msg.trust);
        self.postMessage({ type: "packInstalled", entries });
      } else {
        const source = typeof msg.source === "string" ? resolveSource(msg.source, msg.revision) : msg.source;
        abi.attachBlockStats(source, msg.bytes);
      }
    } catch (e) {
      self.postMessage({
        type: msg.type === "installHeaderPack" ? "packError" : "statsError",
        message: redactMessage(e?.message ?? String(e)),
      });
    }
    return;
  }
  if (msg.type === "decodePortLost") {
    handedPorts.get(msg.token)?.onerror?.();
    return;
  }
  if (msg.type === "decodePorts") {
    const task = portRequests.get(msg.token);
    portRequests.delete(msg.token);
    const port = msg.ports?.[0];
    if (port && task) {
      handedPorts.set(msg.token,port);
      port.terminate = () => {
        handedPorts.delete(msg.token);
        self.postMessage({type:"releaseDecodePort",token:msg.token});
      };
      task.resolve(port);
    } else {
      if (port) {
        port.close();
        self.postMessage({type:"releaseDecodePort",token:msg.token});
      }
      task?.reject(new Error("decoder worker unavailable"));
    }
    return;
  }
  if (msg.type === "prefetchPolicy") {
    prefetchPolicy = { enabled: msg.enabled === true, throttledCeiling: !!msg.throttledCeiling };
    if (!applyPrefetchPolicy()) return;
    if (current.active) current.pump?.(); else pumpBackground();
    refreshReaders();
    return;
  }
  if (msg.type === "closeScope") {
    // The host closed this worker's access scope: fence every late reply and cache write.
    // The host terminates the worker tree next; until then nothing may run or persist.
    if (msg.scopeId !== scope.scopeId) return;
    scope = { ...scope, generation: Infinity, closed: true };
    submission.closeScope();
    retire("abort");
    byteCache.closeScope?.(msg.scopeId);
    decodePool?.closeScope?.(msg.scopeId);
    requestAgent?.close();
    for (const ctrl of activeControllers.values()) ctrl.abort();
    activeControllers.clear();
    sourceMeta.clear();
    self.postMessage({ type: "scopeClosed", scopeId: msg.scopeId });
    return;
  }
  if (scope.closed) return;
  if (msg.type === "clearDiskCache") {
    const errors = [];
    try {
      await decodePool?.clearDiskCache?.();
    } catch (e) {
      errors.push(e?.message ?? String(e));
    }
    try {
      await byteCache.clear();
    } catch (e) {
      errors.push(e?.message ?? String(e));
    }
    if (errors.length) {
      self.postMessage({ type: "diskCacheCleared", seq: msg.seq, error: errors.join("; ") });
    } else {
      self.postMessage({ type: "diskCacheCleared", seq: msg.seq });
    }
    return;
  }
  if (msg.type === "init") {
    decodeOptions = msg;
    if (msg.scope && typeof msg.scope.scopeId === "string") {
      scope = { scopeId: msg.scope.scopeId, generation: msg.scope.generation ?? 1, routes: msg.scope.routes ?? [] };
      requestAgent?.close();
      requestAgent = new RequestAgent({ scope: msg.scope, port: msg.requestPort ?? null, workerGen: msg.workerGen ?? 1 });
      requestAgent.broadcast = (m) => decodePool?.broadcast(m);
    }
    diskCacheOptions = {
      diskCache: msg.diskCache ?? "off",
      diskCacheBytes: msg.diskCacheBytes ?? (256 << 20),
    };
    byteCache = createByteCache({
      mode: diskCacheOptions.diskCache,
      maxBytes: diskCacheOptions.diskCacheBytes,
      writerMode: "async",
    });
  }
  if (msg.type === "init" && msg.relay) {
    testHooks = !!msg.testHooks;
    setPagedOption(msg.pagedNative);
    gpuExprOption = msg.gpuExpr !== false;
    try {
      initRelay(msg);
      await ensureWasm();
    } catch (e) {
      startupFailed("Relay init failed: ", e);
      return;
    }
    reportReady("ready");
    return;
  }
  if (relay && msg.type === "stackAnalytics") {
    if (msg.epoch === relay.epoch && current.live && current.qid === msg.query) {
      current.supplyStack?.(msg);
    }
    return;
  }
  if (relay && msg.type === "relayAck") {
    if (msg.epoch !== relay.epoch) return;
    relay.inflight = Math.max(0, relay.inflight - (msg.bytes ?? 0));
    if (relay.inflight <= relay.window) current.onFrame?.();
    return;
  }
  if (relay && msg.type === "relaySuspend") {
    // The host has no context to replay into (and will send no acks). Stop streaming until
    // `relayResync`. Only a displayed run has a pace gate; a probe or point series may finish.
    relay.suspended = true;
    relay.inflight = Math.max(0, relay.inflight - relay.bytes);
    relay.ops = [];
    relay.transfer = [];
    relay.bytes = 0;
    if (current.live && current.displays) retire("abort");
    return;
  }
  if (relay && msg.type === "relayResync") {
    // The host lost its GPU cache (context loss, replay error). Start a new epoch from
    // an empty mirror so the engine re-emits every visible tile from its warm cache.
    // End the run before clearing: its pump must not upload into the emptied mirror, and
    // settling finishes a half-installed manifest. `resubmit: false` also aborts its fetches.
    // `resubmit: false` when the host follows up with its own (new-source) query.
    const replays = msg.resubmit !== false && submission.token && surface.name === "active";
    if (msg.resubmit === false) retire("abort");
    // The resync replays the render (below, or once the surface is active again): the
    // superseded run's style is the replay's to apply. With no replay to make way for, a
    // probe, point series or analysis keeps running: it has nothing in the mirror.
    else if (replays || !current.live || current.displays) retire("supersede", "render");
    relay.suspended = false;
    relay.epoch = msg.epoch;
    // A restored context can come back on another adapter: the host re-probes its limits.
    if (msg.capabilities) {
      capabilities = normalizeRelayCapabilities(msg.capabilities, capabilities);
      byteCap = Math.min(submission.token?.msg?.gpuBytes ?? capabilities.gpuBudgetBytes, capabilities.gpuBudgetBytes);
      if (native) native.byteCap = byteCap;
    }
    relay.ops = [];
    relay.transfer = [];
    relay.bytes = relay.inflight = 0;
    if (native) {
      dropAllTiles("relay resync");
      // The host's new renderer starts with an all-zero LUT: forget the uploaded ramp so the
      // next updateStyle() relays the 1024-byte table again (custom palettes always resend).
      native.rampKind = undefined;
    }
    if (replays) {
      await submit(submission.token.msg, { camera: replayCamera(), resubmit: true });
    }
    return;
  }
  if (msg.type === "init") {
    canvas = msg.canvas;
    canvasGl = null;
    testHooks = !!msg.testHooks;
    singleViewport = msg.singleViewport === true;
    settledFramesOnly = testHooks && msg.settledFramesOnly === true;
    setPagedOption(msg.pagedNative);
    gpuExprOption = msg.gpuExpr !== false;
    if (!canvas || typeof canvas.getContext !== "function") {
      startupFailed("Worker init failed: ", new StartupError(STARTUP_ERROR.NO_DRAWING_SURFACE,
        "init needs an OffscreenCanvas (none was transferred)"));
      return;
    }
    try {
      deviceProfile = msg.deviceProfile;
      openContext();
    } catch (e) {
      startupFailed("WebGL2 init failed: ", e);
      return;
    }
    if (!gl) {
      // 2D readiness needs a real 2D context: without one there is nothing to draw into.
      ctx2d = drawable2d(canvas);
      if (!ctx2d) {
        startupFailed("Canvas init failed: ", new StartupError(STARTUP_ERROR.NO_DRAWING_SURFACE,
          "Neither a WebGL2 nor a 2D context is available for the canvas (context creation refused, " +
          "already claimed by another context type, the GPU process is unavailable, or the 2D " +
          "context lacks fillRect/putImageData/ImageData)"));
        return;
      }
    }
    if (gl) {
      canvas.addEventListener("webglcontextlost", (event) => {
        event.preventDefault();
        if (contextOf().name === "lost") return;
        setContext({ name: "lost" });
        resetFrames();
        retire("abort");
        disposeNative(false);
        patches.release();
        gl?.useProgram(null);
        if (glProg) gl.deleteProgram(glProg);
        ledger.account(-bufferBytes);
        bufferBytes = 0;
        glProg = gl = null;
      });
      canvas.addEventListener("webglcontextrestored", () => {
        if (contextOf().name !== "active") requestRestore(true);
      });
    }
    try {
      await ensureWasm();
    } catch (e) {
      startupFailed("WASM init failed: ", e);
      return;
    }
    reportReady("ready");
    return;
  }
  if (msg.type === "visibility") {
    if (Boolean(msg.hidden) === (surface.name === "hidden")) return;
    if (msg.hidden) {
      const under = surface;
      transition(hiddenOver(under));
      if (under.name !== "active") return;
      resetFrames();
      retire("abort");
      if (diskCacheOptions.diskCache !== "off") void byteCache.flush().catch(() => {});
      decodePool?.shrink();
      // The ledger tracks only whole-cache drops, so a hidden page releases every tile.
      dropAllTiles("hidden");
      patches.release();
    } else {
      const { under, resumeQuery } = surface;
      transition(under);
      if (under.name === "restoring") return restoreContext(under);
      if (under.name === "active" && resumeQuery) await submit(resumeQuery, { camera: replayCamera(), resubmit: true });
      else if (under.name === "active" && frameCleared) requestDraw();
    }
    return;
  }
  if (msg.type === "cancelViewportStats") {
    cancelledSampleId = msg.viewportId;
    if (native?.overview && current.viewportId === msg.viewportId) native.overview.sampleCancelled = true;
    cancelSample();
    return;
  }
  if (msg.type === "cancel") {
    cancelSample();
    // Retire first: an unfinished filter upgrade restores the host's latest style as it ends.
    retire("abort");
    submission.forget();
    if (msg.clear) {
      // Blank the display and labels but keep resident tiles: the next
      // render of the same area is still warm (no refetch, no reupload).
      frameCleared = true;
      if (isLocal()) {
        native.releasePan("clear");
        native.releasePublishedOverview();
      }
      clock.expireLabels();
      retractLabels();
      requestDraw();
    }
    self.postMessage({ type: "cancelled", cleared: Boolean(msg.clear) });
    return;
  }
  if (["cancelAnalysis", "cancelSeries", "cancelProbe"].includes(msg.type)) {
    // A timed-out request may already have been superseded.
    if (current.live && current.oneShot === msg.type.slice(6).toLowerCase() && current.seq === msg.seq) retire("abort");
    return;
  }
  if (msg.type === "camera") {
    cancelSample();
    // Reversing while every request is still waiting for headers costs no body
    // progress. Once any response starts, let the replacement match its blocks.
    if (msg.reverseWheel && current.live && current.displays && activeControllers.size &&
        [...activeControllers.values()].every(ctrl => !ctrl.receivedHeaders)) {
      retire("abort");
    }
    clock.cancelSettle();
    if (curBounds && msg.bounds?.every((v, i) => v === curBounds[i])) repaintDue = true;
    // Merge only what this message applies: a pan without a (nonzero) size keeps the last
    // size, exactly as applyCamera() does.
    movedCamera = { ...movedCamera, bounds: msg.bounds };
    if (msg.width && msg.height) {
      Object.assign(movedCamera, { width: msg.width, height: msg.height });
      if (msg.dpr) movedCamera.dpr = msg.dpr;
    }
    applyCamera(msg);
    observeCamera(msg);
    return;
  }
  if (msg.type === "nativeStyle") {
    // Always answered. `applied` means the retained query now carries this style (drawn now, or
    // on its next resubmission); false means there is no native query to restyle.
    const reply = (applied, extra) => self.postMessage({ type: "nativeStyled", applied, seq: msg.seq,
      qid: submittedQid, viewportId: submission.token?.msg.viewportId, ...extra });
    if (!NATIVE_TYPES.includes(submission.token?.msg.type)) return reply(false);
    const patch = {
      ...(Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "paletteBytes") ? { paletteBytes: null } : null),
      ...(Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "discrete") ? { discrete: null } : null),
      ...msg.style,
    };
    const candidate = { ...submission.token.msg, ...patch };
    let resolved;
    try {
      resolved = resolveStyle(candidate);
    } catch (error) {
      reply(false);
      throw error;
    }
    submission.amend(patch);
    const overview = native?.overview ?? native?.publishedOverview;
    if (overview && !canRestyleOverview(overview.signature, resolved)) {
      reply(true, { replaying: true });
      void submit(submission.token.msg, { camera: replayCamera(), resubmit: true });
      return;
    }
    let drawn = { bins: null, rampColors, styleMs: 0, rows: 0, uploads: 0, gets: 0 };
    if (native && surface.name === "active" && nativeMode) {
      try {
        const before = liveCounters(), {httpGets, stripUploads} = totals;
        const start = performance.now();
        if (overview) repaintDue = true;
        // An upgrading replacement keeps sampling nearest until its donors have arrived.
        applyStyle(current.live && current.filter === "upgrading"
          ? { ...resolved, bilinear: false }
          : resolved);
        if (overview && !native.overview) native.restylePublishedOverview();
        // The displayed render's sketch, even after a probe or a point series replaced
        // `current`. Never the previous render's for a submit the engine has not accepted.
        const rebinned = submission.token.phase === "accepted" && lastRender?.sketch
          ? (lastRender.values ? sampleBins(lastRender.values, submission.token.msg) : sketchBins(lastRender.qid, submission.token.msg))
          : null;
        const bins = rebinned?.length ? rebinned : null;
        const styleMs = performance.now() - start;
        drawn = { bins, rampColors, styleMs, rows: liveCounters().rows - before.rows,
          uploads: totals.stripUploads - stripUploads, gets: totals.httpGets - httpGets };
      } catch (error) {
        reply(false);
        throw error;
      }
    }
    reply(true, drawn);
    // Overview compatibility already accounts for every index that can change stencil ownership.
    if (overview) return;
    const plan = needsReplan(submission.token.planned, resolved);
    if (plan.replan) {
      if (plan.filterUpgrade && native && surface.name === "active" && nativeMode) {
        applyStyle({ ...resolved, lut: null, bilinear: false });
      }
      scheduleReplan();
    }
    return;
  }
  if (msg.type === "mesh") {
    submission.amend({ mesh: msg.enabled });
    meshOverlay = msg.enabled;
    requestDraw();
    return;
  }
  if (msg.type === "inspect") {
    self.postMessage({ type: "inspected", seq: msg.seq, x: msg.x, y: msg.y, ...inspectAt(msg.x, msg.y) });
    return;
  }
  if (msg.type === "inspectPixel") {
    if (!abi?.supportsPixelGrid) {
      self.postMessage({ type: "inspected", seq: msg.seq, x: msg.u, y: msg.v, error: "Unsupported inspectPixelPoint: WASM lacks pixel-grid feature" });
      return;
    }
    self.postMessage({ type: "inspected", seq: msg.seq, x: msg.u, y: msg.v, ...inspectAt(msg.u, msg.v, true) });
    return;
  }
  if (msg.type === "analysis") {
    analyze(msg);
    return;
  }
  if (msg.type === "probe" || msg.type === "inspectSeries") {
    await probe(msg);
    return;
  }
  if (msg.type === "netStep") {
    current.step();
    return;
  }
  if (testHooks && msg.type === "runLog") {
    self.postMessage({ type: "runLog", log: runLog.slice(), current: { kind: current.kind, qid: current.qid, state: current.state } });
    return;
  }
  if (testHooks && msg.type === "rendererState") {
    self.postMessage({ type: "rendererState", mode: rendererMode, bilinear: native?.bilinear ?? null,
      lutOpaque: native?.lutOpaque ?? null, lutAlphaOpaque: native?.lutAlphaOpaque ?? null,
      planned: submission.token?.planned ?? null,
      replayPhase: submission.token?.phase ?? null,
      submittedQid, frameCleared,
      lastRender: lastRender && { qid: lastRender.qid, viewportId: lastRender.viewportId, sketch: Boolean(lastRender.sketch) },
      replayStyle: submission.token ? {
        rampKind: submission.token.msg.rampKind,
        paletteBytes: submission.token.msg.paletteBytes?.byteLength ?? null,
        discrete: submission.token.msg.discrete ?? null,
        resample: submission.token.msg.resample ?? null,
      } : null,
      filter: current.filter, live: current.live, retiring: current.retiring,
      relayInflight: relay?.inflight ?? null, relaySuspended: relay?.suspended ?? null,
      installedRevision: display.installedRevision, presentedRevision: display.presentedRevision,
      inspectable: display.inspectable });
    return;
  }
  if (testHooks && msg.type === "testContextLoss" && gl) {
    const loss = gl.getExtension("WEBGL_lose_context");
    if (!loss) {
      self.postMessage({ type: "contextLossUnavailable", reason: "WEBGL_lose_context is not available" });
      return;
    }
    canvas.addEventListener("webglcontextlost", () => {
      const epoch = generation;
      setTimeout(() => { if (contextOf().name !== "active" && epoch === generation) loss.restoreContext(); }, 10);
    }, {once:true});
    loss.loseContext();
    return;
  }
  // Mid-install the draw list may reference evicted tiles and the plan's floor is not yet
  // promoted; frames are paused then, and so is readback.
  if (testHooks && msg.type === "readPixels" &&
      (surface.name !== "active" || !nativeMode || !native || native.installing || gl?.isContextLost?.() === true)) {
    self.postMessage({ type: "pixelsUnavailable", reason: "Native framebuffer unavailable" });
    return;
  }
  if (testHooks && msg.type === "readPixels" && nativeMode && native && surface.name === "active") {
    sizeNative();
      const painted = !frameCleared;
    let frame;
    if (frameCleared) drawFrame(generation, performance.now());
    else { display.unpaint(); frame = drawNative(true); }
    // Publish labels when a readback redraws a previously cleared frame.
    if (painted !== display.labelsPainted) requestDraw();
    if (!frameCleared && frame?.kind !== "lost") display.presented({ painted, camera: curBounds });
    const pixels = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    self.postMessage({
      type: "pixels",
      glError: gl.getError(),
      pixels,
      width: canvas.width,
      height: canvas.height,
      bounds: curBounds,
      painted,
      counters: liveCounters(), totals,
      activeControllers: activeControllers.size,
      pages: native.pool?.slots.filter(p => p && p.win >= 0),
      pageSize: native.pool?.pageSize,
      scenes: native.pagedScenes?.map(s => ({ index: s.index, group: s.group })),
    }, [pixels.buffer]);
    return;
  }
  if (relay && !pagedActive() && msg.type === "nativeMosaic3857") {
    // A relayed host draws at its own resolution, so the worker cannot hold a mosaic's
    // coverage floor (rg_mosaic::MOSAIC_MIN_DRAW_FRACTION) there.
    self.postMessage({ type: "error", message: "Native mosaics are not supported in relay mode",
      qid: 0, viewportId: msg.viewportId });
    return;
  }
  if (["run", "viewport3857", "xyzTile", ...NATIVE_TYPES].includes(msg.type)) {
    await submit(msg);
  }
};

// Fail a fetch in the engine, carrying the host's cause when there is one.
function failFetch(fetchId, reason) {
  if (reason) abi.fetchFail(fetchId, redactMessage(reason));
  else abi.fetchEnd(fetchId, false);
}

// Revisions and distinct source URLs can share a browser connection pool.
const originProto = new Map();
function originOf(url) {
  try { return new URL(url, self.location.href).origin; } catch { return ""; }
}
function guessProto(url) {
  const origin = originOf(url);
  if (originProto.has(origin)) return originProto.get(origin);
  try {
    const host = new URL(url, self.location.href).hostname.toLowerCase();
    if (host.endsWith(".amazonaws.com") || host.endsWith(".blob.core.windows.net")) return "h1";
  } catch {}
  return "h2";
}
function observeProto(url, entry) {
  const proto = entry?.nextHopProtocol;
  if (!proto) return null;
  const kind = proto === "h2" || proto === "h3" || proto.startsWith("h3-") ? "h2" : "h1";
  originProto.set(originOf(url), kind);
  return kind;
}
// The browser exposes no protocol before a response. A previous same-URL entry
// still identifies the origin's pool for a GET whose headers just arrived.
function latestEntry(url) {
  const entries = performance.getEntriesByName?.(url, "resource");
  return entries?.length ? entries[entries.length - 1] : null;
}
// The origin's transport drives the engine's cost model and per-origin connection
// limit. With a fetch ID, it also sets that physical GET's cancellation tail budget.
function configureTransport(url, sourceId, fetchId) {
  if (!abi?.handle) return;
  const kind = guessProto(url);
  abi.setTransport(sourceId, abi.resolveOrigin(originOf(url)), kind === "h1" ? 6 : 0);
  if (fetchId !== undefined) abi.setFetchTransport(fetchId, kind === "h2");
}

// A replay (filter refresh, visibility, restore) plans the submitted view, but keeps the
// display state (`camera`) that camera messages have moved since.
function runQuery(msg, { camera = null, filterUpgrade = false } = {}) {
  // Validate the mosaic shape against the live engine limits before retiring the active run.
  const mosaic = msg.type === "nativeMosaic3857" ? mosaicScenes(msg) : null;
  // Consume one-shot reload/force flags once execution actually begins so deferred submits
  // (while hidden, restoring context, relay-suspended, or falling back) still execute cold once,
  // while subsequent replays (tab hide/show, context restore, fallback, relay resync) stay warm.
  submission.consumeOneShot();
  // The host's current style for this submit: restyles replace `replay`, not `msg`.
  const style = () => submission.token?.msg ?? msg;
  const slowMo = msg.slowMo ?? "off";
  const cold = Boolean(msg.coldReload);
  const shouldReplay = cold || msg.forceReplay || slowMo !== lastSlow;
  const replaceEngine = cold || (shouldReplay && ["net1", "net02", "step"].includes(slowMo));
  if (replaceEngine) {
    retire("abort");
  } else {
    // The submission below supersedes the run (its terminal event); settle the host side now.
    retire("settle", "render");
    // Submit atomically so the engine can match even newly started shared GETs.
    if (abi.handle && abi.arena().used > msg.arenaBytes) abi.supersedeActive();
  }
  // Nothing is committed yet: `submittedQid`, `lastRender`, the replay token's phase and
  // `frameCleared` change only once `abi.submit` below returns a qid (`commitSubmit`).
  // Per-query scheduler knobs (all optional): frame-slice budget, pace-gate
  // watchdog and network deadlines. Defaults live in scheduler.js.
  slice.budgetMs = msg.sliceMs > 0 ? msg.sliceMs : DEFAULT_SLICE_MS;
  fetchTimeouts = {
    headerMs: msg.fetchTimeouts?.headerMs ?? DEFAULT_HEADER_TIMEOUT_MS,
    idleMs: msg.fetchTimeouts?.idleMs ?? DEFAULT_IDLE_TIMEOUT_MS,
  };

  const inputs = mosaic ? mosaic.inputs : msg.inputs;
  // A mosaic binds its scenes' inputs; any `sources` field is ignored.
  const sources = mosaic ? inputs.map((i) => i.url) : msg.sources ?? inputs?.map((i) => i.url);
  const {
    type,
    irBytes,
    rgbIrBytes = null,
    gamma = 1.0,
    ifd = 0,
    x0 = 0,
    y0 = 0,
    bounds = null,
    z = 0,
    tx = 0,
    ty = 0,
    tmsFlip = 0,
    resample = 1,
    arenaBytes = 16 * 1024 * 1024,
    bandRows = 16,
    throttleMbps = slowMo === "net02" ? 0.2 : slowMo === "net1" ? 1 : 0,
    vmin,
    vmax,
    rampKind,
  } = msg;

  if (!mosaic && sources.length > limits.maxBindings) {
    throw Error(`Too many sources (${sources.length} > ${limits.maxBindings})`);
  }

  const isRgb = Array.isArray(rgbIrBytes) && rgbIrBytes.length === 3;
  let { width, height } = msg;
  byteCap = Math.min(msg.gpuBytes ?? capabilities.gpuBudgetBytes, capabilities.gpuBudgetBytes);
  fullWidth = width;
  fullHeight = height;
  dpr = Math.max(1, msg.dpr ?? 1);
  const outH = type === "xyzTile" ? width : height;
  const isMap = type === "viewport3857";
  const isPixel = type === "pixelGrid2D";
  if (isPixel && !abi.supportsPixelGrid) {
    throw Error("Unsupported targetGrid \"pixel\": WASM lacks pixel-grid feature");
  }
  nativeMode = NATIVE_TYPES.includes(type);
  if (replaceEngine) {
    // Deliberately start the network demonstration cold, including displayed rows.
    const replacement = wasm.rg_engine_new(arenaBytes, bandRows);
    if (!replacement) throw Error("Failed to recreate the streaming engine");
    decodePool.shrink();
    wasm.rg_engine_free(abi.handle);
    abi.handle = replacement;
    // The replaced engine's query ids mean nothing to this one.
    submittedQid = 0;
    lastRender = null;
    configureDecoders();
    // The replacement engine's residency ledger and Manifest v4 sequence start empty.
    sourceMeta.clear();
    dropAllTiles("engine replaced");
    native?.resetSequence();
  }
  lastSlow = slowMo;
  abi.setDrainingEnabled(slowMo === "off");
  const { srcIds, cacheOffSources } = resolveSources(sources, inputs, msg.sourceRevision);
  runAllowsPrefetch = !isPixel && slowMo === "off" && !msg.suspendPrefetch && !cold && !msg.noStore && !(throttleMbps > 0);
  prefetchSources = { ids: srcIds, inputs, urls: sources };
  applyPrefetchPolicy();
  const bindings = srcIds.flatMap((id, i) => [id, inputs?.[i].band ?? 0]);
  if (nativeMode) {
    if (!gl && !relay) throw Error("Native Mesh requires WebGL2");
    patches.release();
    if (byteCap < RENDERER_BYTES + 8) {
      // Release what the previous, larger cap allowed before rejecting.
      disposeNative();
      sizeNative();
      return fallback(msg, "GPU budget cannot fit the native LUT and tile", { camera });
    }
    // A lowered cap reaches the resident tiles through Rust's ledger (setNativeResidencyCap
    // below): the next manifest evicts what no longer fits, nothing is trimmed here.
    // The engine plans mobile tiers in CSS pixels.
    const cssPlan = capabilities.tier !== "desktop";
    const planW = cssPlan ? Math.max(1, Math.round(width / dpr)) : width;
    const planH = cssPlan ? Math.max(1, Math.round(height / dpr)) : height;
    if (camera?.width && camera.height) ({ width: fullWidth, height: fullHeight } = camera);
    if (camera?.dpr) dpr = Math.max(1, camera.dpr);
    curBounds = camera?.bounds ?? bounds;
    sizeNative(Infinity, { defer: true });
    try {
      if (native && !relay && Boolean(native.isPixelGrid) !== isPixel) {
        disposeNative();
        dropAllTiles("target grid changed", { renderer: false });
      }
      if (!native) {
        const RendererCtor = isPixel ? pixelView.PixelRenderer : NativeRenderer;
        setRenderer(relay ? new RelayForwarder(relay)
          : new RendererCtor(gl, createTex, capabilities, ledger, { panCache: !isPixel && !singleViewport, pagedNative: pagedActive(), privateUnpack: true, rawCpuMirror: !abi.supportsResidentLane }));
        // A new renderer holds no tiles, whatever the engine's ledger still remembers.
        dropAllTiles("new renderer", { renderer: false });
      }
    } catch (error) {
      capabilities.reason = error.message;
      return fallback(msg, error.message, { camera, scope: "device" });
    }
    native.byteCap = byteCap;
    native.fitPanBeforeAllocation?.(0);
    native.maxTaps = TAP_LEVELS[governor.level];
    meshOverlay = msg.mesh ?? true;
    width = planW;
    height = planH;
    const exprKey = isRgb
      ? `rgb/${vmin}/${vmax}/${gamma}/${(msg.sceneValues ?? rgbIrBytes).map((b) => b.join(",")).join("|")}`
      : (!msg.composite && msg.sceneValues || [irBytes]).map((b) => b.join(",")).join("|");
    if (msg.composite) {
      display.touch();
      native.layer("composite", exprKey + "/" + JSON.stringify(msg.composite), false);
      native.setScenes(null);
    } else if (mosaic) {
      // Mosaic tiles are keyed by their scene's bindings, so scene edits keep residency.
      display.touch();
      native.layer("mosaic", exprKey, isRgb);
      let at = 0;
      native.setScenes(mosaic.counts.map(n => bindings.slice(2 * at, 2 * (at += n)).join(",")));
    } else {
      display.touch();
      native.layer(bindings.join(","), exprKey, isRgb);
      native.setScenes(null);
    }
    if (shouldReplay && (cold || slowMo === "paced")) {
      // A forced replay re-renders from scratch: the renderer and the ledger both start empty.
      dropAllTiles("forced replay");
    }
    if (cold || shouldReplay) requestDraw();
    updateStyle({
      vmin,
      vmax,
      rampKind,
      resample,
      paletteBytes: msg.paletteBytes ?? null,
      discrete: msg.discrete ?? null,
      rgbIrBytes,
    });
    // Rust's residency ledger decides evict/alloc/commit against the renderer's real byte cap
    // and its exact non-tile bytes (LUT, world-copy origins, drawable); the renderer only
    // executes. The planner's budget is that same cap less the fixed bytes: no safety factor,
    // no retry. A mosaic also reserves its coverage floor at the planned camera, so its tiles
    // always leave room to draw them at that floor.
    const claimBytes = relay && !msg.composite && mosaic?.counts.length >= 2 && msg.claimSize ? msg.claimSize[0] * msg.claimSize[1] * 8 : 0;
    if (claimBytes + RENDERER_BYTES >= byteCap) return fallback(msg, "GPU budget cannot fit the private mosaic claim target", { camera, claimTarget: "budget-exceeded" });
    abi.setNativeGpuBudget(Math.max(1, byteCap - RENDERER_BYTES - Math.max(8, claimBytes)));
    // Leave room for the next target during planning. The current target is
    // already in fixedGpuBytes; the manifest determines the actual replacement.
    abi.setNativeResidencyCap(native.byteCap - claimBytes + (native.claimBytes ?? 0));
    // The ledger skips coarse tiles the GL cannot allocate itself: no phantom textures.
    const maxTexture = Number(capabilities.maxTextureSize);
    const textureLimit = Number.isFinite(maxTexture) && maxTexture > 0 ? Math.floor(maxTexture) : 0;
    const paged = pagedActive();
    if (paged) {
      // The pool's atlas is shaped by the device limits (optionally lowered by the host).
      const lower = (limit, forced) => (forced > 0 ? Math.min(limit || forced, forced) : limit);
      const layers = Math.floor(Number(capabilities.maxArrayTextureLayers) || 0);
      abi.setGpuLimits(lower(textureLimit, pagedOption.maxTextureSize), lower(layers, pagedOption.maxArrayTextureLayers));
    } else {
      abi.setNativeMaxTextureSize(textureLimit);
    }
    // Single views go through the page pool (Manifest v4) when the renderer can execute it.
    // A change empties the ledger; the renderer is empty too (a new renderer or engine).
    abi.setPagedNative(paged, paged ? pagedOption.pageSize : 0);
    const raw = gpuExprOption && paged && capabilities.gpuExpr === true;
    abi.setGpuExpr(raw);
    if (typeof wasm.rg_set_bitmap_upload === "function") {
      wasm.rg_set_bitmap_upload(abi.handle, Number(Boolean(decodeOptions.decoders?.jpegBitmap &&
        typeof wasm.rg_bitmap_tile === "function" &&
        !relay && typeof globalThis.createImageBitmap === "function" && typeof gl?.copyTexSubImage3D === "function")));
    }
    abi.setStackLimit(paged ? capabilities.stackLimit ?? 0 : 0);
    if (raw) {
      if (relay) native.rawFixedBytes = capabilities.rawFixedBytes;
      else native.enableRaw();
    }
    if (relay) native.plannedClaimBytes = claimBytes;
    nativeConfigured = true;
    reportedFixed = null; // a replacement engine's ledger starts at zero: always report here
    syncFixedGpuBytes();
  } else {
    disposeNative();
    resetFrames();
    if (isMap && !cold && !patches.front && patches.back && patches.hasBackPixels) {
      patches.swap();
    }
    ensureTextures(width, outH, isMap, isMap || type === "xyzTile");
    width = canvas.width;
    height = canvas.height;
    if (cold && !patches.dropFront()) {
      throw new Error(`WebGL2 texture clear failed for ${width}x${height}`);
    }
    curBounds = isMap ? bounds : null;
    patches.stream(curBounds);
    // A cleared frame stays blank until this submit is accepted and paints.
    if (!frameCleared) presentFrame(!isMap);
  }

  abi.setBudget(arenaBytes, bandRows);
  // Start bounded parallel decode workers early on multi-scene desktop mosaics
  // (overlapping startup with header discovery and planning) without penalizing
  // small 1-4 scene views.
  if (
    mosaic &&
    !msg.composite &&
    mosaic.counts.length > 4 &&
    capabilities?.tier === "desktop" &&
    decodePool?.cap > 0 &&
    arenaBytes >= decodePool.budget * 4
  ) {
    void decodePool.prime(2, 5000);
  }
  sources.forEach((url, i) => configureTransport(url, srcIds[i]));


  const t0 = performance.now();
  wasmCpuMs = 0;

  const projection = pagedActive() ? msg.projection : null;
  const planned = Object.freeze({
    kind: queryKind(msg),
    bilinear: Boolean(native?.bilinear),
    lutOpaque: native ? native.lutOpaque !== false : true,
  });
  const sampled = mosaic && !msg.composite && !isRgb && !relay && msg.viewportStats === "sampled";
  // Exact histograms require global ownership. Keep those and relay/pitched
  // views on their existing paths. Only this worker owns standalone surfaces.
  const strategy = nativeMode && mosaic && !msg.composite && !relay && !projection &&
    (sampled || isRgb) ? msg.overview ?? "auto" : null;
  let overview = Boolean(strategy && strategy !== "auto");
  if (overview) filterUpgrade = false;
  let overviewGrid = null, sampleError = null, finalBatch = false;
  let qid = 0;
  if (isRgb) {
    if (isPixel) throw Error("RGB is not supported for pixelGrid2D");
    qid = mosaic ? abi.submit("nativeMosaicRgb", {
      bindings, counts:mosaic.counts, nScenes:mosaic.counts.length, envelopes:mosaic.envelopes,
      bounds,width,height,ir:rgbIrBytes,vmin,vmax,gamma,
    }, {overview: strategy, projection, nearestFilter: !native.bilinear, sceneValues: msg.sceneValues}) : nativeMode
      ? abi.submit("nativeCameraRgb", {
        bindings, bounds, width, height, ir: rgbIrBytes, vmin, vmax, gamma,
      }, { projection, nearestFilter: !native.bilinear })
      : abi.submit("viewportRgb", {
        bindings, bounds, width, height, resample, ir: rgbIrBytes, vmin, vmax, gamma,
      });
    if (mosaic && filterUpgrade) updateStyle({ ...style(), resample: 0 });
  } else {
    let effectiveRampKind = rampKind;
    let palette = null;
    const discrete = isDiscreteStyle(msg);
    if (!nativeMode && msg.paletteBytes !== null && msg.paletteBytes !== undefined) {
      if (!(msg.paletteBytes instanceof Uint8Array) || msg.paletteBytes.byteLength !== 1024) {
        throw Error("Custom paletteBytes must be a 1024-byte Uint8Array");
      }
      palette = msg.paletteBytes;
    } else if (!nativeMode && typeof rampKind === "string") {
      const namedLut = abi.rampLutByName(rampKind);
      if (!namedLut) throw Error("Invalid color ramp");
      palette = namedLut;
    } else if (!nativeMode && discrete !== (rampKind === 4 || rampKind === 5)) {
      // The style overrides how the built-in ramp is indexed.
      palette = abi.rampLut(rampKind);
    }
    if (palette) effectiveRampKind = discrete ? 6 : 7;
    const effectiveResample = discrete ? 0 : resample;
    // No histogram means no footprint masks, per-tile reduction or resident readback.
    // Sampled views use the committed page tables after presentation instead.
    // Viewport analytics and the custom palette are per-query submit options. A renderer
    // with its own textures mirrors their R32UI words: Rust asks for them instead of decoding
    // resident tiles again for analytics, and plans without bilinear gutter donors while the
    // mosaic samples nearest.
    const histogram = sampled ? null : { min: vmin, max: vmax, bins: 32 };
    if (mosaic) {
      qid = abi.submit(msg.composite ? "composite" : "nativeMosaic", {
        ...msg.composite,
        bindings, counts: mosaic.counts, nScenes: mosaic.counts.length, envelopes: mosaic.envelopes,
        bounds, width, height, ir: irBytes,
      }, { overview: strategy, histogram, projection, nearestFilter: !native.bilinear, residentAnalytics: !sampled && (!relay || Boolean(msg.composite && capabilities.stackLimit)), lutOpaque: native.lutOpaque !== false,
        sceneValues: msg.sceneValues, sceneKeys: msg.sceneKeys });
      if (filterUpgrade) updateStyle({...style(),resample:0});
    } else if (isPixel) {
      qid = abi.submit("pixelCamera", {
        bindings, bounds, width, height, ir: irBytes,
      }, { histogram, nearestFilter: !native.bilinear, residentAnalytics: !relay, lutOpaque: native.lutOpaque !== false });
    } else if (nativeMode) {
      qid = abi.submit("nativeCamera", {
        bindings, bounds, width, height, ir: irBytes,
        // The direct renderer can read a bounded rectangle of committed pool texels.
      }, { histogram, projection, nearestFilter: !native.bilinear, residentAnalytics: !relay, lutOpaque: native.lutOpaque !== false });
    } else if (isMap) {
      qid = abi.submit("viewport", {
        sources: srcIds, bands: msg.inputs ? msg.inputs.map((i) => i.band ?? 0) : null, bounds,
        width, height, resample: effectiveResample, vmin, vmax, ramp: effectiveRampKind, ir: irBytes,
      }, { palette });
    } else if (type === "xyzTile") {
      qid = abi.submit("xyzTile", {
        sources: srcIds, z, x: tx, y: ty, tmsFlip: Boolean(tmsFlip), tileSize: width,
        resample: effectiveResample, vmin, vmax, ramp: effectiveRampKind, ir: irBytes,
      }, { palette });
    } else {
      qid = abi.submit("ir", {
        sources: srcIds, numInputs: srcIds.length, ifd, window: [x0, y0, x0 + width, y0 + height],
        vmin, vmax, ramp: rampKind, ir: irBytes,
      });
    }
  }

  const upgrading = Boolean(filterUpgrade && mosaic && !msg.composite);
  const tokenEpoch = submission.token?.epoch ?? null;
  commitSubmit(qid, upgrading ? Object.freeze({ ...planned, bilinear: false }) : planned);
  const run = current = new Run("render", qid, "planning", { manifests: nativeMode });
  run.viewportId = msg.viewportId;
  function beginOverview() {
    native.beginOverview(qid, bounds, width, height, sampled && msg.viewportId !== cancelledSampleId);
    const scalar = !native.isRgba;
    const mask = scalar ? zeroAlphaMask(native.lutCopy) : "";
    native.overview.signature = {
      query: qid, scalar, bilinear: native.bilinear, discrete: native.discrete,
      zeroAlphaMask: mask, continuousHasTransparent: !native.discrete && mask.length > 0,
      vmin: style().vmin, vmax: style().vmax,
    };
    syncFixedGpuBytes();
  }
  if (overview) beginOverview();
  if (mosaic && !msg.composite) {
    run.filter = upgrading ? "upgrading" : native.bilinear ? "exact" : "nearestPending";
    run.onEnd = (state, by) => {
      if (upgrading && state === "done" && submission.token?.epoch === tokenEpoch) {
        submission.replan(planned);
      }
      // A superseding render applies its own style; a probe or a point series leaves this
      // render on screen, so the host's latest style comes back.
      if (upgrading && !(state === "superseded" && by === "render") && native && surface.name === "active") {
        updateStyle(style());
        run.filter = state === "done" ? "exact" : "nearestPending";
      }
    };
  }
  let firstEmitMs = null;
  // `firstEmitMs` is the engine's first emit: it precedes any draw and may be rows the camera
  // does not show (issue #60). `firstPaintMs` is the first presented frame holding this run's
  // pixels inside the camera. What the run has uploaded is kept until that frame or
  // the run's end, so a camera that looks away before the frame and comes back still counts:
  // `paintStrips` for native strips, `paintRects` for patches (composite and map screen patches
  // as EPSG:3857 rectangles, window patches as canvas pixels).
  let firstPaintMs = null;
  // Overview strips are bounded by the current scratch batch. Keep every tile
  // until its coverage is transferred to paintRects and the batch is released.
  const paintStrips = new StripCoverage(overview ? Infinity : undefined), paintRects = [];
  const georeferenced = isMap || Boolean(msg.composite);
  // Only the current run reports, while it streams or after its `done` (a render that completes
  // before its frame). A cancelled, retiring, failed or superseded run never does.
  const paintable = () => run === current && (run.active || run.state === "done");
  const notePatch = (rect) => {
    if (firstPaintMs !== null || !paintable()) return;
    const [x, y, w, h] = rect;
    keepNewest(paintRects, georeferenced ? gridRect(bounds, width, height, rect) : [x, y, x + w, y + h]);
  };
  const paintVisible = () => {
    const camera = overview && curBounds ? overviewView(bounds, curBounds) : curBounds;
    if (overview) {
      if (!camera) return false;
      if (paintRects.some(rect => rectsMeet(rect, camera))) return true;
      // A later live batch may be the first to reach the camera.
    } else if (paintRects.length) {
      if (!georeferenced) return paintRects.some((rect) => rectsMeet(rect, [0, 0, canvas.width, canvas.height]));
      if (!camera) return false;
      // A composite is drawn once, at the world copy nearest the camera; screen patches never wrap.
      if (msg.composite && !(native?.viewportComposite && !native.stale)) return false;
      const shift = msg.composite ? drawnCopy(bounds, (camera[0] + camera[2]) / 2) : 0;
      const view = [camera[0] - shift, camera[1], camera[2] - shift, camera[3]];
      return paintRects.some((rect) => rectsMeet(rect, view));
    }
    if (!paintStrips.size || !camera || !native?.stripVisible) return false;
    const region = isPixel ? pixelView.pixelBoundsRegion(camera) : boundsRegion(camera);
    return paintStrips.some((desc) => native.stripVisible(desc, region));
  };
  // Called after every presented frame of this run.
  run.framePresented = () => {
    if (firstPaintMs !== null) return;
    // The frame is on screen now: the probes below are not part of the time it took.
    const presentedAt = performance.now();
    if (paintable() && !paintVisible()) return;
    paintStrips.clear();
    paintRects.length = 0;
    if (!paintable()) return;
    firstPaintMs = presentedAt - t0;
    self.postMessage({ type: "firstPaint", qid, viewportId: msg.viewportId, firstPaintMs, firstEmitMs });
  };
  const present = (backOnly) => {
    presentFrame(backOnly);
    if (surface.name === "active") run.framePresented();
  };
  let totalBytesIn = 0;
  let httpGets = 0, headerGets = 0;
  let fragsEmitted = 0;
  const fetchedUrls = new Set();
  let lastProgressPost = 0;

  let stripBytes = 0;
  // Upload backpressure: closed when a frame's upload budget is spent, opened
  // by the next display frame or, if frames stall, by the watchdog.
  const gate = new PaceGate({
    watchdogMs: msg.paceWatchdogMs ?? DEFAULT_WATCHDOG_MS,
    onWatchdog() {
      if (!run.active) return;
      // A throttled frame clock must not hold this frame's upload budget forever.
      uploadMs = frameUploads = 0;
      if (testHooks) self.postMessage({ type: "paceWatchdog" });
      pump();
    },
  });
  // Backpressure is the gate itself (`run.gated`): closing it does not move the run's state.
  function gateUploads() {
    gate.close();
    requestDraw();
  }
  function finishNativeUpload(desc) {
    const queryId = desc[0];
    // The host draws relayed strips: it measures its own first paint.
    if (firstPaintMs === null && !relay && paintable()) paintStrips.add(desc);
    run.hasSamples = true;
    fragsEmitted++;
    const now = performance.now();
    firstEmitMs ??= now - t0;
    requestDraw();
    if (now - lastProgressPost > 50 || fragsEmitted === 1) {
      lastProgressPost = now;
      self.postMessage({
        type: "progress",
        qid: queryId,
        viewportId: msg.viewportId,
        firstEmitMs,
        firstPaintMs,
        elapsedMs: now - t0,
        bytesIn: totalBytesIn,
        fragsEmitted,
        httpGets, headerGets,
        arenaPeak: abi.arena().peak,
        proof: liveCounters(),
        stripBytes,
      });
    }
    if (uploadBudgetSpent(slowMo === "paced")) {
      gateUploads();
      return true;
    }
    return false;
  }
  run.bitmapUploaded = (desc, work) => {
    display.touch();
    stripMs += 0.25 * (work - stripMs);
    uploadMs += work;
    frameUploads++;
    totals.stripUploads++;
    totals.rows += desc[6];
    finishNativeUpload(desc);
  };
  // Resume pumping on the next macrotask (deduplicated).
  function queuePump() {
    if (run.turn) return;
    run.turn = slice.turn().then(() => {
      run.turn = null;
      if (testHooks) self.postMessage({ type: "sliceYield", maxTurnMs: slice.maxTurnMs });
      pump();
    });
  }
  const waitForSlice = async () => {
    // Re-check after every wake: a sibling reader resumed first may have closed the gate or
    // spent the slice again. A retiring run exits at once (its gate was opened for that).
    while (run.active) {
      if (run.gated) await gate.wait();
      else if (slice.exhausted) await slice.turn();
      else break;
    }
    if (slowMo === "step" && run.viewed && run.active) {
      if (run.steps.credit) run.steps.credit--;
      else await new Promise((resolve) => run.steps.waiters.push(resolve));
    }
  };

  // Advance the incremental manifest installation within the slice. Manifest
  // geometry is GL buffer work: charged to the slice and to this frame's
  // upload budget, like strips. Returns true once installed.
  function installManifest() {
    while (run.job) {
      const start = performance.now();
      let step;
      try {
        step = run.job.next();
      } catch (error) {
        // The installer can already have cancelled the build, so retire()
        // alone cannot tell that the preserved buffer contains a preview.
        if (overview) requestDraw();
        run.job = null; // a failed generator is closed; the pump reports the error
        throw error;
      } finally {
        const ms = performance.now() - start;
        uploadMs += ms;
        slice.charge(ms);
        display.touch();
      }
      if (step.done) {
        if (run.live) run.to("streaming", { job: null }); else run.job = null;
        finishManifestInstall(run);
        // A restyle may have arrived before this nearest plan published its footprint.
        // Only now can the planner tell whether it omitted a bilinear donor.

        return true;
      }
      if (slice.exhausted) {
        queuePump();
        return false;
      }
    }
    return true;
  }

  const pumpOnce = () => {
    if (!run.active || run.gated || gl?.isContextLost?.() === true) return;
    // No poll may run (and no strip may upload) until the manifest is installed.
    if (run.job && !installManifest()) {
      dispatchOnly();
      return;
    }
    if (nativeMode && uploadBudgetSpent(slowMo === "paced")) {
      gateUploads();
      return;
    }
    let dirty = false;
    while (run.active && gl?.isContextLost?.() !== true) {
      // Frame-slice scheduler: engine decoding plus GL uploads in this turn
      // are charged to `slice`. Once it is spent, poll with a zero CPU budget:
      // the engine still hands out queued Fetch/Cancel actions (so requests
      // are never delayed) but defers decoding, which resumes on the next
      // macrotask. Camera messages and rAF run in between.
      const spent = slice.exhausted;
      const pollStart = performance.now();
      const rec = abi.poll(spent ? 0 : 1_000_000);
      const code = rec.code;
      const pollMs = performance.now() - pollStart;
      wasmCpuMs += pollMs;
      slice.charge(pollMs);
      if (code === POLL.readCredit) { creditWaiters.get(rec.fetchId)?.(); continue; }
      if (code === 0) {
        // A zero-budget Idle may hide ready work or completion.
        if (spent) {
          if (dirty) present(!isMap);
          dirty = false;
          queuePump();
        }
        break;
      } else if (code === 1 || code === POLL.fetchWhole || code === POLL.decodeFetch) {
        issueFetch(rec);
      } else if (code === POLL.externalDecode) {
        void externalDecode(rec);
      } else if (code === POLL.extendDecode) {
        decodePool.extend(rec);
      } else if (code === POLL.provisionalStretch) {
        self.postMessage({ type: "provisionalStretch", ...(relay && { epoch: relay.epoch }), qid: rec.query, viewportId: msg.viewportId,
          p02: rec.p02, p98: rec.p98, approx: rec.approx });
      } else if (code === 8) {
        const [tile, first, rows, width] = rec.request;
        if (relay) {
          if (!run.supplyStack) {
            run.supplyStack = reply => {
              run.supplyStack = null;
              try { abi.supplyResidentAnalytics(reply.query, reply.tile, reply.first, reply.words); pump(); }
              catch (error) { failRun(-1,{query:reply.query,message:error.message}); }
            };
            relay.op({op:"stackAnalytics",query:rec.query,request:rec.request,address:rec.address});
          }
          break;
        }
        slice.measure(() => {
          const words = native.readAnalytics(rec.address, first, width, rows);
          if (!words) throw new Error("Analytics readback failed");
          abi.supplyResidentAnalytics(rec.query, tile, first, words);
        });
      } else if (code === POLL.overviewBegin) {
        if (strategy !== "auto" || overview || rec.query !== qid) throw Error("Unexpected overview begin");
        overview = true;
        paintStrips.limit = Infinity;
        // Overview batches have all their donors when committed. End the
        // temporary nearest preview before the first permanent draw.
        if (upgrading) {
          updateStyle(style());
          run.filter = native.bilinear ? "exact" : "nearestPending";
          submission.replan(planned);
        }
        beginOverview();
      } else if (code === POLL.overviewBatchReady) {
        if (!overview || rec.query !== qid || finalBatch) throw Error("Unexpected overview batch");
        const expected = reportedFixed + native.bytes;
        if (expected !== rec.gpuBytes) throw Error(`Overview residency mismatch ${rec.gpuBytes} vs ${expected}`);
        slice.measure(() => {
          // Pool IDs can be reused. Resolve this batch's ready rows against its
          // own mesh before compositeOverview releases the manifest and pools.
          if (paintStrips.size) {
            const region = boundsRegion(bounds);
            for (const desc of paintStrips.runs()) native.stripVisible(desc, region, paintRects);
            paintStrips.clear();
          }
          native.compositeOverview(qid, rec.seq, rec.last);
          // Only image publication gates the final ack and exact inspection.
          if (rec.last) overviewGrid = native.publishOverview(qid, error => { sampleError = error; });
        });
        abi.acknowledgeOverview(qid, rec.seq);
        if (native.bytes || abi.pagePoolStats().gpuBytes !== reportedFixed) throw Error("Overview scratch not released");
        finalBatch = rec.last;
        display.touch();
        requestDraw();
        if (!finalBatch) { queuePump(); break; }
      } else if (code === POLL.emit && msg.composite) {
        try {
          if (!run.viewed) {
            // Viewport reductions publish patch rectangles directly. The first patch establishes
            // one derived R32UI texture that will also receive subsequent style changes.
            dropAllTiles("viewport composite");
            native.beginViewportComposite(bounds,width,height,rec.query);
            syncFixedGpuBytes();
            run.manifests = false;
            run.to("streaming",{view:rec.query});
            self.postMessage({type:"nativeView",qid:rec.query,viewportId:msg.viewportId,rowStreaming:false,proof:liveCounters()});
          }
          const ptr = abi.fragmentPtr(rec.token);
          native.uploadCompositePatch(rec.rect,new Uint32Array(memory.buffer,ptr,rec.len / 4),rec.query);
          stripBytes += rec.len;
          fragsEmitted++;
          firstEmitMs ??= performance.now() - t0;
          // A composite patch is a rectangle of the planned viewport; the host measures relayed ones.
          if (!relay) notePatch(rec.rect);
          display.touch();
          requestDraw();
        } finally {abi.releaseFrag(rec.token);}
      } else if (code === 2) {
        // Screen Patches publish no manifest: their first fragment starts streaming.
        if (run.state === "planning" && !run.manifests) run.to("streaming");
        const [x, y, w, h] = rec.rect;
        const ptr = abi.fragmentPtr(rec.token), len = rec.len;
        try { slice.measure(() => uploadFragment(x, y, w, h, ptr, len)); }
        finally { abi.releaseFrag(rec.token); }
        dirty = true;

        fragsEmitted++;
        notePatch(rec.rect);
        const now = performance.now();
        if (firstEmitMs === null) {
          firstEmitMs = now - t0;
        }
        if (now - lastProgressPost > 30) {
          lastProgressPost = now;
          present(!isMap);
          dirty = false;
          self.postMessage({
            proof:liveCounters(),
            type: "progress",
            qid: rec.query,
            viewportId: msg.viewportId,
            elapsedMs: now - t0,
            firstEmitMs,
            firstPaintMs,
            bytesIn: totalBytesIn,
            httpGets, headerGets,
            fragsEmitted,
            arenaUsed: abi.arena().used,
            arenaPeak: abi.arena().peak,
          });
        }
      } else if (code === 6 || code === 9) {
        // Own the bytes: installation may span turns while readers ingest
        // (which can grow and detach WASM memory).
        const bytes = abi.view(rec.query);
        native.rawQuery = rec.query;
        if (code === 9 && !relay) {
          const query = rec.query;
          if (abi.supportsResidentLane) native.residentLane = (scene, level, x, y) => abi.residentLane(query, scene, level, x, y);
          else native.evalLane = (samples, scene) => abi.evalLane(query, native.mosaicClaims ? [scene.index, ...samples] : samples);
        }
        const seq = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(4, true);
        run.to("installing", { view: rec.query, job: installJob(native.manifestSteps(bytes), seq) });
        if (!installManifest()) {
          dispatchOnly();
          break;
        }
      } else if (code === 7 || code === 10) {
        const token = rec.token;
        let desc;
        try {
          desc = code === 7 ? rec.desc : [rec.query,rec.tileId,rec.ifd,rec.tx,rec.ty,rec.rowStart,
            rec.rowCount,rec.tileWidth,rec.tileHeight,rec.dtype,rec.poolId];
          if (desc[0] !== qid) throw Error("Strip belongs to a different query");
          const len = rec.len;
          const format = desc[9];
          const ptr = abi.fragmentPtr(token);
          const pixels = code === 10 ? abi.bandStrip(rec) : format === 0
            ? new Uint8Array(memory.buffer, ptr, len)
            : new Uint32Array(memory.buffer, ptr, len / 4);
          // initWebGL2 owns these defaults. The raw-input probe and bitmap
          // uploads must restore them. Check once per frame in debug workers.
          if (testHooks && !frameUploads && gl && native.privateUnpack &&
              (gl.getParameter(gl.UNPACK_ALIGNMENT) !== 1 ||
               gl.getParameter(gl.UNPACK_ROW_LENGTH) !== 0 ||
               gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING) !== null)) {
            throw Error("Local renderer lost private unpack state");
          }
          const start = performance.now();
          const uploaded = native.upload(desc, pixels);
          if (gl?.isContextLost?.() === true) return;
          if (uploaded) display.touch();
          const work = performance.now() - start;
          slice.charge(work);
          if (!uploaded) continue;
          stripMs += 0.25 * (work - stripMs);
          uploadMs += work;
          frameUploads++;
          if (testHooks && gl) {
            const error = gl.getError();
            if (error === (typeof gl.CONTEXT_LOST_WEBGL === "number" ? gl.CONTEXT_LOST_WEBGL : 0x9242)) return;
            if (error !== gl.NO_ERROR) throw Error(`Native strip upload GL error 0x${error.toString(16)}`);
          }
          totals.stripUploads++;
          totals.rows += desc[6];
          stripBytes += len;
        } finally {
          abi.releaseFrag(token);
        }
        if (finishNativeUpload(desc)) break;
      } else if (code === 3) {
        // Done is atomic: everything that can fail (a GL allocation in the commit, the sketch
        // read) runs while the run is still live, so a failure ends it Failed through the
        // pump's handler and the host hears an error, never a Done run with no `done` message.
        if (nativeMode) {
          if (overview && (!finalBatch || rec.query !== qid)) throw Error("Incomplete overview");
          // Settled: commit and reserve the pan cache ring once at the actual drawable size.
          native.commit(canvas.width, canvas.height);
          display.touch();
          requestDraw();
        }
        else if (isMap && gl && patches.back) {
          // Swap first, then present with the active curBounds so nothing ever snaps back!
          if (!patches.swap()) throw new Error("WebGL2 patch mask clear failed");
          present(false);
        } else {
          present(true);
        }
        const elapsedMs = performance.now() - t0;
        const { histogram } = rec;
        const resident = abi.residentStats(run.qid) ?? NO_RESIDENT;
        const stats = { ...rec.stats, residentCoveredTilesSkipped: resident.tilesSkipped,
          residentHiddenTiles: resident.hiddenTiles, ...l2Counters() };
        const sketch = nativeMode && !sampled ? readSketch(style(), rec.query) : null;
        // Deliver the last batch before completion, even when both occur in one pump turn.
        relay?.flush();
        run.to("done", { sketch }); // terminal poll record
        lastRender = { qid: rec.query, viewportId: msg.viewportId, sketch, grid: overview ? overviewGrid : (sampled ? { bounds, width, height } : null) };
        self.postMessage({
          type: "done", ...(relay && { epoch: relay.epoch }), sketch, rampColors, qid: rec.query, viewportId: msg.viewportId, proof:liveCounters(),stripBytes,
          elapsedMs,
          firstEmitMs,
          // Null while the frame showing the first visible rows is still to come (`firstPaint`).
          firstPaintMs,
          totalBytesIn,
          httpGets, headerGets,
          fetchedUrls: [...fetchedUrls],
          fragsEmitted,
          stats,
          histogram,
        });
        // The client accepts analytics only for the completed query.
        if (sampleError) self.postMessage({ type: "statsError", viewportId: msg.viewportId,
          qid: rec.query, message: redactMessage(sampleError.message) });
        break;
      } else if (code === 4) {
        // More CPU work (a planning step or decoding) is ready. Keep going
        // while this turn's slice has room; otherwise resume next turn.
        if (!slice.exhausted) continue;
        if (dirty) present(!isMap);
        dirty = false;
        queuePump();
        break;
      } else if (code === 5) {
        cancelFetch(rec);
      } else {
        failRun(code, rec);
        break;
      }
    }
    if (dirty && run.live) {
      present(!isMap);
    }
  };

  function issueFetch(rec) {
    const url = fetchUrl(rec.source);
    const metadata = wasm.rg_fetch_is_metadata(abi.handle, rec.fetchId) === 1;
    const owner = sourceOwner(rec.source);
    const meta = sourceMeta.get(owner);
    // Diagnostics name public objects by origin + path only and omit protected ones. A virtual
    // store's child object is classified on its own URL and kind: a public manifest may
    // resolve children a protected `kinds: ["child"]` route owns.
    const readAccess = meta?.access === "protected" ? "protected"
      : classifyUrl(scope.routes, url, self.location?.href, requestKind(rec.source)).access;
    const shown = readAccess === "protected" ? null : redactUrl(url);
    const onHttpGet = rec.class !== "speculative" ? () => {
      if (metadata) headerGets++;
      httpGets++;
      totals.httpGets++;
      if (shown) fetchedUrls.add(shown);
    } : null;
    const bypassL2 = cold || Boolean(msg.noStore) || cacheOffSources.has(owner) || Boolean(meta?.cacheOff);
    const revision = meta?.revision ?? null;
    const measure = slowMo === "off" && !(throttleMbps > 0);
    if (rec.code === POLL.decodeFetch) {
      decodePool.dispatch(rec, {
        validator: abi.fetchValidator(rec.fetchId),
        url,
        revision,
        scope: l2Scope(rec.source, url),
        auth: decoderAuth(rec.source, url),
        http: decoderHttp(rec.source, url),
        noStore: cold || msg.noStore,
        bypassL2,
        onHttpGet,
        stamp: requestStamp(),
        measure,
        ...fetchTimeouts,
      });
    } else void startFetch(rec.fetchId, rec.source, rec.offset, rec.len, cold || msg.noStore, measure, rec.class, { mode: rec.mode, bypassL2, onHttpGet });
  }

  function cancelFetch(rec) {
    decodePool.cancel(rec.fetchId);
    const ctrl = activeControllers.get(rec.fetchId);
    if (ctrl) {
      ctrl.abort();
      activeControllers.delete(rec.fetchId);
    }
  }

  function failRun(code, rec) {
    const failedQid = rec.query;
    run.to("failed", { message: rec.message || "Engine returned failure state" }); // terminal poll record
    retire("abort");
    const message = rec.message || "Engine returned failure state";
    if (nativeMode && (code === POLL.gridMismatch || code === POLL.gpuBudget)) {
      // The replacement run's first pump must not start inside this one: re-plan on a macrotask,
      // unless the view was planned again (or cancelled) since.
      const token = submission.token;
      macrotask(() => {
        if (!token || submission.token?.planned !== token.planned || surface.name !== "active") return;
        try {
          fallback(msg, message, { qid: failedQid, camera: liveCamera() });
        } catch (err) {
          retire("abort");
          submission.reject(token.epoch);
          self.postMessage({ type: "error", message: redactMessage(err.message), qid: failedQid, viewportId: msg.viewportId });
        }
      });
      return;
    }
    if (!overview && run.viewed) { dropAllTiles("run failed"); requestDraw(); }
    self.postMessage({ type: "error", message: redactMessage(message), qid: failedQid, viewportId: msg.viewportId });
  }

  // While a manifest installs across turns, keep the network busy: zero-budget
  // polls only hand out Fetch/Cancel (and failures), never strips or decoding.
  function dispatchOnly() {
    while (run.active) {
      const start = performance.now();
      const rec = abi.poll(0);
      const code = rec.code;
      slice.charge(performance.now() - start);
      if (code === POLL.readCredit) creditWaiters.get(rec.fetchId)?.();
      else if (code === 1 || code === POLL.fetchWhole || code === POLL.decodeFetch) issueFetch(rec);
      else if (code === POLL.extendDecode) decodePool.extend(rec);
      else if (code === POLL.externalDecode) void externalDecode(rec);
      else if (code === POLL.provisionalStretch) self.postMessage({ type: "provisionalStretch",
        qid: rec.query, viewportId: msg.viewportId, p02: rec.p02, p98: rec.p98, approx: rec.approx });
      else if (code === 5) cancelFetch(rec);
      else if (code < 0) failRun(code, rec);
      else break;
    }
  }

  // A real GL allocation failure (out of memory, tile beyond MAX_TEXTURE_SIZE) is terminal for
  // the run: Failed, then the tiles of the half-installed view are dropped on both sides of the
  // ledger and the error is reported with the failed query. Nothing retries or re-plans.
  function failAllocation(err) {
    if (run.live) run.to("failed", { message: redactMessage(err.message) });
    retire("abort");
    if (!overview) dropAllTiles("allocation failed");
    requestDraw();
    self.postMessage({ type: "error", message: redactMessage(err.message), qid, viewportId: msg.viewportId, gpu: true });
  }

  const pump = () => {
    try {
      pumpOnce();
      refreshReaders();
    } catch (err) {
      if (gl?.isContextLost?.() === true) return;
      if (err instanceof GpuAllocationError) return failAllocation(err);
      retire("abort"); // the engine's Cancelled terminal ends the run
      if (!overview && run.viewed) {
        dropAllTiles("run error");
        requestDraw();
      }
      self.postMessage({ type: "error", message: redactMessage(err.message), qid, viewportId: msg.viewportId });
    }
  };


  const bytesPerMs = throttleMbps > 0 ? throttleMbps * 125 : 0;
  attach(run, {
    pump,
    measureNetwork: slowMo === "off" && !(throttleMbps > 0),
    waitForSlice, gate,
    onFrame() {
      if (gate.open("frame")) pump();
    },
    onBytes(n) { totalBytesIn += n; },
    get bytesPerMs() { return run.viewed ? bytesPerMs : 0; },
    get maxSlice() {
      if (slowMo === "step" && run.viewed) return 1024;
      if (!this.bytesPerMs) return INGEST_SLAB_BYTES;
      const minSlice = throttleMbps <= 0.25 ? 1024 : 4096;
      return Math.min(INGEST_SLAB_BYTES, Math.max(minSlice, Math.floor(bytesPerMs * 16)));
    },
  });
  pump();
}

// Fetch IDs belong to the engine, while rendering and pacing belong to the current
// query. Hard cancellation aborts every signal before an engine handle can be reused.
// Only unpaced transfers measure the network. A later paced run can still own the body.
//
// Deadlines: `fetchTimeouts.headerMs` bounds fetch() until response headers and
// `fetchTimeouts.idleMs` bounds every body read. The idle clock only runs while
// awaiting the network, never while this worker deliberately parks the reader
// on backpressure (PaceGate, frame slices, step/throttle pacing). An expired
// deadline aborts the request and fails it through `Cmd::FetchFail` with the cause.
async function startFetch(fetchId, sourceId, offset, len, noStore, measureNetwork, fetchClass = "foreground", { mode, bypassL2 = false, onHttpGet = null } = {}) {
  const handle = abi.handle;
  const url = fetchUrl(sourceId);
  const stamp = requestStamp();
  const ctrl = new AbortController();
  const { headerMs, idleMs } = fetchTimeouts;
  let timedOut = null;
  const expire = (error) => { timedOut = error; ctrl.abort(error); };
  ctrl.fromSpeculation = fetchClass === "speculative";
  const stale = () => abi.handle !== handle || activeControllers.get(fetchId) !== ctrl ||
    (ctrl.signal.aborted && !timedOut);
  // Transport-level cause of this fetch's failure, handed to the engine with it
  // (per fetch, so concurrent failures on different scenes never clobber each other).
  let cause = "";
  activeControllers.get(fetchId)?.abort();
  activeControllers.set(fetchId, ctrl);
  let ticket;
  let writer = null;
  let diag = "[protected]";
  const transfer = { measure: measureNetwork };
  // One logical read: at most MAX_ATTEMPTS physical attempts across refresh, throttle retries
  // and suffix resume, with one retry count, wait allowance and refresh shared by the resume;
  // `phase` tracks where a failure happened for `RequestError.phase`.
  const budget = { used: 0, max: MAX_ATTEMPTS, transient: 0, waited: 0, refreshed: false };
  let phase = "headers";
  try {
    const href = new URL(url, self.location.href);
    href.hash = "";
    const whole = mode === "whole";
    const head = !whole && len === 0n;
    const meta = sourceMeta.get(sourceOwner(sourceId));
    const revision = meta?.revision ?? null;
    const isVirtual = Boolean(meta?.virtual);
    let l2 = l2Scope(sourceId, href.href);
    const kind = requestKind(sourceId);
    // A protected route owns this read: it is signed, never redirected and 401/403-intercepted.
    const authRoute = requestAgent?.route(href.href, kind) ?? null;
    // Any configured route (public or protected) carries the `http` policy; unrouted reads keep
    // their single attempt and compatible range handling.
    const policyRoute = authRoute ?? requestAgent?.anyRoute(href.href, kind) ?? null;
    const policy = policyRoute?.http ?? null;
    const isProtected = meta?.access === "protected" || Boolean(authRoute);
    diag = diagnosticUrl(url, isProtected ? "protected" : meta?.access);
    if (isVirtual) {
      if ((href.protocol !== "http:" && href.protocol !== "https:") ||
          href.username || href.password ||
          (meta.virtualOrigin && href.origin !== meta.virtualOrigin) ||
          /[\x00-\x1f\x7f\\]/.test(url)) {
        cause = "Disallowed virtual Zarr target URL";
        throw Error(cause);
      }
    }
    const sourceCacheOff = Boolean(meta?.cacheOff || isVirtual);
    const reqValidator = abi.fetchValidator(fetchId);
    const useL2 = !whole && !head && !isVirtual && !bypassL2 && !sourceCacheOff && !noStore && diskCacheOptions.diskCache !== "off";
    const parentUrl = kind === "child" ? redactUrl(fetchUrl(sourceOwner(sourceId))) : undefined;
    const requestOf = (headers, reason) => ({
      kind, url: href.href, parentUrl, method: head ? "HEAD" : "GET", mode: whole ? "whole" : head ? "head" : "range",
      range: headers.Range, ifMatch: headers["If-Match"], reason,
    });
    const last = offset + len - 1n;
    const sameOriginMatch = href.origin === self.location.origin || Boolean(policy?.crossOriginIfMatch);
    const firstHeaders = head || whole ? {} : rangeHeaders(offset, last, reqValidator, sameOriginMatch);
    const bypass = () => { l2 = { ...l2, partition: null, bypassed: l2.partition }; };
    // A hook may do more than sign: from then on this read neither uses nor fills L2.
    const onPrepared = (prepared) => {
      if (!l2?.partition || readsObject(prepared, l2.logicalUrl)) return;
      bypass();
      writer?.abort();
      writer = null;
    };
    let ahead = null;
    if (useL2 && l2?.partition && authRoute?.hooked) {
      ahead = requestAgent.prepare(authRoute, requestOf(firstHeaders, "initial"), { signal: ctrl.signal, fetchId });
      // A failed signature fails the request below, which awaits it again.
      await ahead.then(onPrepared, bypass);
      if (stale()) return;
    }
    if (useL2) {
      const hit = await byteCache.lookup({
        url: href.href,
        revision,
        scope: l2,
        start: offset,
        end: offset + len,
        validator: reqValidator,
        allowUnvalidated: reqValidator == null && offset === 0n,
        signal: ctrl.signal,
      });
      if (stale()) return;
      if (hit) {
        ctrl.receivedHeaders = true;
        abi.responseHeaders({ ...hit.headers, fetchId });
        current.pump?.();
        ctrl.streaming = true;
        const creditLimited = abi.readCredit(fetchId, 0xffffffff) !== 0xffffffff;
        const bytes = hit.bytes;
        let pos = 0;
        while (pos < bytes.byteLength && !stale()) {
          if (creditLimited && !await waitReadCredit(fetchId, ctrl, INGEST_SLAB_BYTES)) return;
          if (stale()) return;
          const available = Math.min(INGEST_SLAB_BYTES, bytes.byteLength - pos);
          const owned = abi.foregroundBytes(fetchId, available);
          const run = owned ? current : null;
          if (run) {
            await run.waitForSlice();
            if (stale()) return;
            while (current === run && !stale() && (run.gated || slice.exhausted)) {
              if (run.gated) await run.gate.wait();
              else await slice.turn();
            }
            if (stale()) return;
            if (current !== run) continue;
          } else {
            while (slice.exhausted) await slice.turn();
            if (stale()) return;
          }
          const limit = run ? Math.min(owned, run.maxSlice) : available;
          const n = creditLimited ? await waitReadCredit(fetchId, ctrl, limit) : limit;
          if (!n || stale()) return;
          new Uint8Array(memory.buffer, ingestPtr, n).set(bytes.subarray(pos, pos + n));
          const ingestStart = performance.now();
          const ok = wasm.rg_ingest_bytes(abi.handle, fetchId, ingestPtr, n);
          const ingestMs = performance.now() - ingestStart;
          wasmCpuMs += ingestMs;
          slice.charge(ingestMs);
          if (run && fetchClass === "foreground" && prefetchEnabled && ok === 0) {
            wasm.rg_observe_decode_us(abi.handle, fetchId, n, ingestMs * 1000);
          }
          if (run && fetchClass === "foreground" && transfer.measure) decodePool.charge(ingestMs, () => wasm.rg_decode_backlog(abi.handle));
          if (ok !== 0) { cause = "range decode failed: " + (abi.ingestError() || "invalid block data"); throw Error(cause); }
          pos += n;
          run?.onBytes?.(n);
          current.pump?.();
          if (stale()) return;
        }
        if (ctrl.signal.aborted || stale()) return;
        ctrl.settled = true;
        abi.fetchEnd(fetchId, true);
        current.pump?.();
        return;
      }
    }
    const started = performance.now();
    if (!head) onHttpGet?.();
    // Chromium can serialize same-URL ranges behind its HTTP cache entry.
    // Keep the validator-aware L2 policy independent of the browser cache.
    const bypassHttpCache = !head || noStore || isProtected;
    // Only foreground reads of a configured route retry a 429/503.
    const timed = (p) => deadline(p, headerMs, "headers", diag, expire);
    const request = (headers, reason = "initial") => policyRoute
      ? requestAgent.fetch(policyRoute, requestOf(headers, reason), {
        fetch: (target, init) => fetch(target, init),
        engineHeaders: headers,
        init: authRoute
          ? (fetchClass === "speculative" ? { priority: "low" } : {})
          : { ...(fetchClass === "speculative" ? { priority: "low" } : {}),
            cache: bypassHttpCache ? "no-store" : "default", ...(isVirtual ? { redirect: "error" } : {}) },
        signal: ctrl.signal,
        fetchId,
        http: fetchClass === "speculative" ? null : policy,
        budget,
        // Backoff, provider and discarded attempts say nothing about the network's speed.
        onDiscard: () => { transfer.measure = false; },
        attemptTimeout: timed,
        ahead: reason === "initial" ? ahead : null,
        onPrepared,
      })
      : (budget.used++, timed(fetch(href, {
        method: head ? "HEAD" : "GET",
        ...(fetchClass === "speculative" ? { priority: "low" } : {}),
        headers,
        cache: bypassHttpCache ? "no-store" : "default",
        ...(isVirtual ? { redirect: "error" } : {}),
        signal: ctrl.signal,
      })));
    const pending = request(firstHeaders);
    ticket = timings.track(href.href, started, performance.now());
    const resp = await pending;
    if (ctrl.signal.aborted) return;
    const headersAt = performance.now();
    // A readable 401/403/429/503 is classified before any header is parsed, the L2 cache is
    // touched or the engine hears of it: never a replaced object or a stale header pack.
    const denied = classifyResponse(resp, budget.used,
      parseRetryAfter(resp.headers?.get?.("Retry-After") ?? null));
    if (denied) {
      try { await resp.body?.cancel(); } catch {}
      throw denied;
    }
    ctrl.receivedHeaders = true;
    observeProto(url, latestEntry(href.href));
    configureTransport(url, sourceOwner(sourceId), fetchId);
    const headers = responseHeaders(resp, fetchId, offset, last, { strictRange: isVirtual || policy?.rangeMode === "strict" });
    // Only a successful read can pin: an error response removes the pin, so the next cached read
    // checks the live object. So does a read that bypassed L2: what it read may be another object.
    const served = resp.status === 200 || resp.status === 206;
    const partition = l2?.partition ?? l2?.bypassed;
    if (partition && meta && !head) {
      // A live network read in this scope pins (or unpins) the object for partitioned L2 reads.
      const pinned = byteCache.pin({ scope: { ...l2, partition }, revision, validator: served && l2.partition ? headers.validator : null,
        completeLength: headers.completeLength });
      // `meta` is the owner's: a child object's pin must not stand in for it.
      if (sourceOwner(sourceId) === sourceId) {
        meta.pin = pinned ? { etag: headers.validator, completeLength: headers.completeLength } : null;
      }
    }
    // Fetch decodes the body, but Content-Length counts encoded bytes and CORS
    // can hide Content-Encoding. Bound Whole reads by the reader's limit.
    if (whole) headers.len = null;
    if (!sourceCacheOff && diskCacheOptions.diskCache !== "off" &&
        (resp.status === 412 || (reqValidator && headers.validator && headers.validator !== reqValidator) ||
         (noStore && offset === 0n))) {
      await byteCache.expire?.({ url: href.href, revision, scope: l2 });
      if (stale()) return;
    }
    try {
      if (isVirtual && (abi.sourceCapabilities() & 8) === 8) {
        abi.virtualResponseHeaders(headers);
      } else {
        abi.responseHeaders(headers);
      }
    } catch (err) {
      if (!(err instanceof AbiError)) throw err;
      cause = whole ? "Whole object rejected: " + err.message : resp.status === 200
        ? "HTTP 200: the server ignored the Range header"
        // Never the raw statusText: a server may echo secrets into it.
        : resp.status !== 206 ? `HTTP ${resp.status}` : err.message || "Range response rejected";
      const rangeCode = resp.status === 200 ? "range-ignored" : resp.status === 416 ? "range-unavailable"
        : resp.status === 206 ? "range-invalid" : "http";
      throw new RequestHttpError(rangeCode, { status: resp.status, phase: "headers", attempt: budget.used,
        message: "Range response rejected" });
    }

    current.pump?.(); // Headers can release sibling ranges while the first body streams.
    if (head || resp.status === 404) {
      await resp.body?.cancel();
      if (stale()) return;
      ctrl.settled = true;
      abi.fetchEnd(fetchId, true);
      current.pump?.();
      return;
    }
    const spanEnd = headers.crEnd != null ? headers.crEnd + 1n : offset + len;
    const expectedBytes = headers.len != null ? Number(headers.len) : Number(spanEnd - offset);
    let writtenBytes = 0;
    if (useL2 && resp.status === 206) {
      writer = await byteCache.begin({
        url: href.href,
        revision,
        scope: l2,
        start: offset,
        end: spanEnd,
        headers: resp.headers,
        responseHeaders: headers,
        noStore,
        signal: ctrl.signal,
      });
      if (stale()) {
        writer?.abort();
        writer = null;
        return;
      }
    }
    const read = whole ? wholeReader(resp, len, reader =>
      deadline(reader.read(), idleMs, "body", diag, expire)) : rangeReader(resp, headers, ctrl.signal, {
      strictRange: isVirtual || policy?.rangeMode === "strict",
      read: reader => deadline(reader.read(), idleMs, "body", diag, expire),
      resume(suffix) {
        transfer.measure = false;
        phase = "resume";
        onHttpGet?.();
        return request(suffix, "resume");
      },
      changed: meta => {
        writer?.abort();
        writer = null;
        void byteCache.expire?.({ url: href.href, revision, scope: l2 });
        abi.responseHeaders(meta);
      },
    });
    ctrl.streaming = true;
    if (phase !== "resume") phase = "body";
    const creditLimited = abi.readCredit(fetchId, 0xffffffff) !== 0xffffffff;
    while (!stale()) {
      if (creditLimited && !await waitReadCredit(fetchId, ctrl, INGEST_SLAB_BYTES)) return;
      const { value, done } = await (fetchClass === "speculative" ? readerPriority.read({
        signal: ctrl.signal,
        shouldPark: () => {
          const owner = wasm.rg_fetch_class(handle, fetchId);
          if (owner < 0) ctrl.abort();
          return owner === 1 && foregroundStreaming();
        },
        transfer,
        read,
      }) : read());
      if (stale()) return;
      if (done) break;

      let pos = 0;
      while (pos < value.byteLength) {
        if (stale()) return;
        const available = Math.min(INGEST_SLAB_BYTES, value.byteLength - pos);
        const owned = abi.foregroundBytes(fetchId, available);
        const run = owned ? current : null;
        if (run && !run.measureNetwork) transfer.measure = false;
        if (run) {
          await run.waitForSlice();
          if (stale()) return;
          // Sibling readers can spend the shared slice between resolving
          // waitForSlice and this continuation. Check at the ingest site.
          while (current === run && !stale() && (run.gated || slice.exhausted)) {
            if (run.gated) await run.gate.wait();
            else await slice.turn();
          }
          if (stale()) return;
          if (current !== run) continue;
        } else {
          // Background (retained) bytes decode too: keep them inside frame slices.
          while (slice.exhausted) await slice.turn();
          if (stale()) return;
        }
        const limit = run ? Math.min(owned, run.maxSlice) : available;
        const n = creditLimited ? await waitReadCredit(fetchId, ctrl, limit) : limit;
        if (!n || stale()) return;
        const chunk = value.subarray(pos, pos + n);
        new Uint8Array(memory.buffer, ingestPtr, n).set(chunk);
        const ingestStart = performance.now();
        const ok = wasm.rg_ingest_bytes(abi.handle, fetchId, ingestPtr, n);
        const ingestMs = performance.now() - ingestStart;
        wasmCpuMs += ingestMs;
        slice.charge(ingestMs);
        if (run && fetchClass === "foreground" && prefetchEnabled && ok === 0) {
          wasm.rg_observe_decode_us(abi.handle, fetchId, n, ingestMs * 1000);
        }
        if (run && fetchClass === "foreground" && transfer.measure) decodePool.charge(ingestMs, () => wasm.rg_decode_backlog(abi.handle));
        if (ok !== 0) { cause = "range decode failed: " + (abi.ingestError() || "invalid block data"); throw Error(cause); }
        if (writer) {
          writer.append(chunk);
          writtenBytes += n;
        }
        pos += n;
        run?.onBytes?.(n);
        current.pump?.();
        if (stale()) return;
        const bytesPerMs = run?.bytesPerMs;
        if (bytesPerMs && n / bytesPerMs >= 1) {
          await new Promise(resolve => {
            const wake = () => {
              clearTimeout(timer);
              ctrl.signal.removeEventListener("abort", wake);
              resolve();
            };
            const timer = setTimeout(wake, n / bytesPerMs);
            ctrl.signal.addEventListener("abort", wake, { once: true });
          });
        }
      }
    }

    if (ctrl.signal.aborted) return;
    const entry = timings.entry(ticket);
    if (observeProto(url, entry ?? latestEntry(href.href))) configureTransport(url, sourceOwner(sourceId));
    const sample = transfer.measure && networkSample(entry, href.origin === self.location.origin,
      started, headersAt, performance.now(), bypassHttpCache);
    if (sample && sample.rtt > 0 && sample.end > sample.start) {
      abi.observeFetch(fetchId, sample.rtt, sample.start, sample.end);
    }
    ctrl.settled = true;
    abi.fetchEnd(fetchId, true);
    if (writer) {
      const w = writer;
      writer = null;
      if (writtenBytes === expectedBytes) void Promise.resolve(w.commit()).catch(() => {});
      else w.abort();
    }
    current.pump?.();
  } catch (err) {
    writer?.abort();
    writer = null;
    if (stale()) return;
    const timeout = timedOut ?? (err instanceof FetchTimeoutError ? err : null);
    if (timeout) cause = timeout.message;
    // fetch() rejects with a bare TypeError on DNS, TLS and CORS failures.
    else if (err?.name === "TypeError") cause = `network or CORS error: ${err.message}`;
    else cause ||= err?.message ?? String(err);
    if (fetchClass !== "speculative") {
      reportRequestError(requestErrorFor(timeout ?? err, { phase, kind: requestKind(sourceId),
        method: len === 0n && mode !== "whole" ? "HEAD" : "GET", attempt: budget.used || 1 }),
      { url, kind: requestKind(sourceId), method: len === 0n && mode !== "whole" ? "HEAD" : "GET", protectedRead: diag === "[protected]", stamp });
    }
    ctrl.abort();
    failFetch(fetchId, `${diag}: ${redactMessage(cause)}`);
    current.pump?.();
  } finally {
    writer?.abort();
    writer = null;
    if (ticket) timings.release(ticket);
    // A replacement engine may already have issued this numeric ID again.
    if (activeControllers.get(fetchId) === ctrl) {
      activeControllers.delete(fetchId);
      if (!current.live && prefetchEnabled) pumpBackground();
    }
    refreshReaders();
  }
}
