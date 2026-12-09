// Rastergeist raw-WASM Web Worker host (zero wasm-bindgen, zero frameworks).
// Supports both aligned queries (`run`) and continuous Web Mercator EPSG:3857 slippy-map
// queries (`viewport3857` / `xyzTile`) with dual-texture WebGL2 compositing (no blank flashes
// on pan/zoom, instant 60fps camera transforms while new patches stream in!).

import { NativeRenderer } from "./gl_native.js";
import { networkSample, timingTracker } from "./fetch_timing.mjs";
import { createTexture, NativeBudgetError, linkProgram, GpuLedger, PAN_TELEMETRY_IDLE } from "./gl_native.js";
import { headlessGL, relayRendererClass } from "./relay.js";
import { createCodecRegistry, fetchModule } from "./codecs.js";
import {
  DEFAULT_HEADER_TIMEOUT_MS, DEFAULT_IDLE_TIMEOUT_MS, DEFAULT_SLICE_MS, DEFAULT_WATCHDOG_MS,
  FetchTimeoutError, FrameSlice, PaceGate, deadline,
} from "./scheduler.js";

const RelayRenderer = relayRendererClass(NativeRenderer);
// Optional codec modules (blosc.wasm, ...) are fetched on first use, never with rg_wasm.wasm.
const codecs = createCodecRegistry({ load: fetchModule });

const timings = timingTracker(performance);
const INGEST_SLAB_BYTES = 65536;
const MAX_INPUTS = 16;
// rg_submit_native_mosaic_3857 accepts up to 256 painter scenes of up to 256 inputs each.
const MAX_MOSAIC_SCENES = 256;
const MAX_MOSAIC_INPUTS = 4096;
const NATIVE_TYPES = ["nativeTiles3857", "nativeMosaic3857"];

// Normalize `scenes` (bottom first): each is { url, band?, revision?, bounds3857? } or
// { inputs: [{ url, band?, revision? }], bounds3857? }. Scalar expressions only.
function mosaicScenes(msg) {
  const scenes = msg.scenes;
  if (!Array.isArray(scenes) || !scenes.length || scenes.length > MAX_MOSAIC_SCENES) {
    throw Error(`nativeMosaic3857 needs 1..${MAX_MOSAIC_SCENES} scenes`);
  }
  if (msg.rgbIrBytes) throw Error("RGB mosaics are not supported; use a scalar expression");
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
    inputs.push(...group.map((i) => ({ url: i.url, band: i.band ?? 0, revision: i.revision ?? msg.sourceRevision })));
    counts.push(group.length);
    envelopes.push(...(b ?? [NaN, NaN, NaN, NaN]));
  }
  if (inputs.length > MAX_MOSAIC_INPUTS) throw Error(`Too many mosaic inputs (${inputs.length} > ${MAX_MOSAIC_INPUTS})`);
  return { inputs, counts, envelopes };
}

// Copy `array` into a fresh WASM allocation for the duration of `use(ptr)`.
function withWasmArray(Type, values, use) {
  const size = values.length * Type.BYTES_PER_ELEMENT;
  const ptr = size ? wasm.rg_alloc(size) : 0;
  if (size && !ptr) throw Error("WASM allocation failed");
  try {
    if (size) new Type(memory.buffer, ptr, values.length).set(values);
    return use(ptr);
  } finally {
    if (ptr) wasm.rg_free(ptr, size);
  }
}

let wasm = null;
let memory = null;
let handle = 0;

let ingestPtr = 0;
let fetchInfoPtr = 0;
let rectPtr = 0;
let statsPtr = 0;
let histPtr = 0;
let srcIdsPtr = 0;
let f64Ptr = 0; // 10 x f64 scratch for rg_inspect_3857 / rg_source_bounds_3857

let nextSourceId = 1;
const urlToSourceId = new Map();
const sourceIdToUrl = new Map();

function getOrAssignSourceId(url, revision) {
  const key = JSON.stringify([url, revision]);
  let id = urlToSourceId.get(key);
  if (id === undefined) {
    id = nextSourceId++;
    urlToSourceId.set(key, id);
    sourceIdToUrl.set(id, url);
  }
  return id;
}

// Dual-texture WebGL2 compositor state (front = last completed frame, back = streaming frame).
let canvas = null;
let gl = null;
let glProg = null;
let uFrontXfLoc = null;
let uBackXfLoc = null;
let uHasFrontLoc = null;
let uBackOnlyLoc = null;

let frontTex = null;
let backTex = null;
let backMaskTex = null;
let glTexW = 0;
let glTexH = 0;
let maskFillBuf = null; // reusable 0xFF buffer for marking arrived patches in backMaskTex

let frontBounds = null; // [minX, minY, maxX, maxY]
let backBounds = null;  // [minX, minY, maxX, maxY]
let curBounds = null;   // active camera [minX, minY, maxX, maxY]
let ctx2d = null;

let activeRunId = 0;
let currentRun = null;
const activeControllers = new Map();

let native = null;
let nativeMode = false;
let lastQuery = null;
// During a nearest -> bilinear repair, keep drawing the last seamless nearest
// frame until the missing neighbouring texels have been validated and uploaded.
let waitingForFilterDonors = false;
let sketchReady = false;
let rampColors = [];
let contextState = "active", hidden = false, generation = 0;
let restorePending = false;
const ledger = new GpuLedger();
let byteCap, bufferBytes = 0;
let capabilities, deviceProfile;
// Quality ladder: shading cost (bilinear taps) drops before backing resolution,
// because every resolution change reallocates the WebGL drawing buffer.
const tapLevels = [24, 12, 6, 1];
const scales = [1, 1, 0.7, 0.55];
// Backing sizes snap to this many CSS pixels; growth needs a 4% margin.
const SIZE_STEP = 8, GROW_MARGIN = 1.04;
const intervals = [], queries = [];
let qualityChanged = false, timerExt, vsync = 1000 / 60;
let lastFrameStart = -Infinity, lastFrameEnd = -Infinity;
let level = 0, frameMs = 16, fastFrames = 0, slowFrames = 0;
let uploadMs = 0, stripMs = 0, frameUploads = 0, idleTimer = 0;
let fullWidth = 1, fullHeight = 1, dpr = 1;
// Mosaic coverage proofs pad by one planned camera pixel. With the >= 4
// subpixel bits OpenGL ES 3.0 guarantees, vertex snapping stays within half a
// planned pixel only while each drawable pixel spans at most
// MOSAIC_MIN_DRAW_FRACTION planned pixels. Neither budget nor quality governor
// may shrink the drawable below that while a manifest that relies on such a
// proof is displayed or about to be. Plans are { bounds, width, height,
// needsDrawFloor, coarsePreview } as submitted to the engine; the flags come
// from rg_mosaic_draw_flags once the manifest is published. Exact-only proofs
// (identical registration, bit-identical meshes) need no floor.
// displayedPlan is the plan of the drawable mosaic tiles (null when none are);
// pendingPlan is the active run's plan until its manifest installs.
// Keep in sync with rg_geo::MOSAIC_MIN_DRAW_FRACTION.
const MOSAIC_MIN_DRAW_FRACTION = 8;
// rg_mosaic_draw_flags bits (crates/rg-wasm/src/lib.rs).
const MOSAIC_NEEDS_DRAW_FLOOR = 1, MOSAIC_COARSE_PREVIEW = 2;
let displayedPlan = null, pendingPlan = null;
// Until its manifest says otherwise, a plan is assumed to rely on padded
// proofs, and its coarse level is not trusted to preview it.
function mosaicPlan(bounds, width, height) {
  return { bounds, width, height, needsDrawFloor: true, coarsePreview: false };
}
// The engine's flags for its last published mosaic manifest. An engine
// without the export keeps the floor unconditionally.
function mosaicDrawFlags() {
  return wasm.rg_mosaic_draw_flags?.(handle) ?? MOSAIC_NEEDS_DRAW_FLOOR;
}
// Apply the engine's flags for the run's published manifest to its plan.
// Returns whether the plan's floor changed.
function readDrawFlags(plan) {
  const flags = mosaicDrawFlags(), needs = Boolean(flags & MOSAIC_NEEDS_DRAW_FLOOR);
  plan.coarsePreview = Boolean(flags & MOSAIC_COARSE_PREVIEW);
  if (plan.needsDrawFloor === needs) return false;
  plan.needsDrawFloor = needs;
  return true;
}
function planFloor(plan) {
  if (!plan?.needsDrawFloor || !curBounds) return [1, 1];
  // Each drawable pixel may span at most MOSAIC_MIN_DRAW_FRACTION planned
  // pixels: zooming out raises the floor, zooming in lowers it.
  return [0, 1].map(axis => {
    const span = (curBounds[axis + 2] - curBounds[axis]) / (plan.bounds[axis + 2] - plan.bounds[axis]);
    return Math.max(1, Math.ceil((axis ? plan.height : plan.width) * span / MOSAIC_MIN_DRAW_FRACTION));
  });
}
// The drawable to aim for: both plans' floors, within the viewport and the
// hardware's maximum drawing-buffer size.
function drawFloor() {
  const [a, b] = [planFloor(displayedPlan), planFloor(pendingPlan)];
  const max = Number(capabilities?.maxTextureSize) || Infinity;
  return [Math.min(fullWidth, max, Math.max(a[0], b[0])), Math.min(fullHeight, max, Math.max(a[1], b[1]))];
}
// Whether the resident mosaic may be painted at the current drawable. Neither
// the viewport nor the GPU budget can always reach a zoomed-out floor; below
// it the frame never shows fine tiles whose proof may not hold (paintMode).
function meetsFloor(plan = displayedPlan) {
  const [w, h] = planFloor(plan);
  // The browser may allocate a smaller drawing buffer than requested.
  const buffer = (v) => (typeof v === "number" ? v : Infinity);
  const width = Math.min(canvas.width, buffer(gl?.drawingBufferWidth));
  const height = Math.min(canvas.height, buffer(gl?.drawingBufferHeight));
  return width >= w && height >= h;
}
// Whether the last frame painted mosaic tiles. GPU inspection answers only
// for what is on screen.
let lastPainted = false;
// Whether the last published labels were for painted tiles.
let labelsPainted = false;
function retractLabels() {
  labelsPainted = false;
  self.postMessage({ type: "manifestLabels", labels: [] });
}
// rg_plan's Camera3857::intersects: the camera clipped to the Mercator cap and
// reduced to at most two pieces in [-CAP, CAP], against periodic bounds `b`.
function cameraIntersects([x0, y0, x1, y1], b) {
  const CAP = Math.PI * 6378137, WORLD = 2 * CAP;
  const lo = Math.max(y0, -CAP), hi = Math.min(y1, CAP);
  if (lo >= hi) return false;
  let pieces;
  if (x1 - x0 >= WORLD) pieces = [[-CAP, lo, CAP, hi]];
  else {
    let x = x0 % WORLD;
    x = x >= CAP ? x - WORLD : x < -CAP ? x + WORLD : x;
    const end = x + (x1 - x0);
    pieces = [[x, lo, Math.min(end, CAP), hi]];
    if (end > CAP) pieces.push([-CAP, lo, end - WORLD, hi]);
  }
  return pieces.some(p => b[1] <= p[3] && b[3] >= p[1] &&
    Math.ceil((p[0] - b[2]) / WORLD) <= Math.floor((p[2] - b[0]) / WORLD));
}
// The plan of each installed manifest, by the renderer's view serial
// (NativeRenderer.viewSerial, each tile's `view`). The renderer keeps a
// manifest's tiles resident after it settles or is replaced, and may paint
// them again as fallback below a newer manifest (captureFallback), so each
// view keeps its own floor and preview certificate for as long as any tile
// of it stays resident, however often fallback is hidden in between.
const viewPlans = new Map();
// Record the plan of the manifest just installed (displayedPlan).
function recordViewPlan() {
  if (native && displayedPlan) viewPlans.set(native.viewSerial, displayedPlan);
}
// Fallback tiles were each certified at their own plan's floor. They are
// only a preview, so they never raise the drawable or charge the budget:
// below any of those floors (or without a known plan) they are released.
function holdFallbackFloor() {
  if (!native) return viewPlans.clear();
  const live = native.liveViews();
  for (const view of viewPlans.keys()) {
    if (view !== native.viewSerial && !live.has(view)) viewPlans.delete(view);
  }
  if (native.showsFallback && !native.fallbackTiles.every(t => viewPlans.has(t.view) && meetsFloor(viewPlans.get(t.view)))) {
    native.releaseFallback();
  }
}
// Whether the coarse level of `plan`'s manifest (renderer view `view`) may
// preview it: the engine certified no coarse tile was omitted on fine evidence
// or left a scene without one, and the renderer dropped none of its coarse tiles.
function coarsePreviewable(plan, view) {
  return Boolean(plan?.coarsePreview) && !native?.coarseDroppedViews.has(view);
}
// Fallback underlays may join a preview only if their own view could preview.
function previewView(view) {
  return coarsePreviewable(viewPlans.get(view), view);
}
// What the renderer may paint at the current drawable: everything (true) at
// or above the floor; below it only the coarse tiles ("coarse"), a preview,
// when coarsePreviewable() holds for the displayed manifest; otherwise only
// background (false). While the engine certifies the preview, overlap proofs
// cancel coarse tiles only on exact coarse witnesses, valid at any drawable
// size, so no proof is at stake.
function paintMode() {
  if (meetsFloor()) return true;
  return native && coarsePreviewable(displayedPlan, native.viewSerial) ? "coarse" : false;
}
// `options` as for NativeRenderer.draw (`true` = exact). Below the floor the
// renderer paints at most the coarse preview, bypassing its pan cache. Such a
// frame is not painted for inspection or labels (meetsFloor() is false).
function drawNative(options = {}) {
  const opts = options === true ? { exact: true } : options;
  holdFallbackFloor();
  return native.draw(curBounds, canvas.width, canvas.height, meshOverlay, { ...opts, paint: paintMode(), previewView });
}
// Drop the displayed mosaic tiles, and with them their floor.
function clearMosaic() {
  native?.clear();
  displayedPlan = null;
  viewPlans.clear();
  lastPainted = false;
}
// Release the native renderer and everything it holds. A frame without a
// renderer posts no labels, so retract the last published ones here (a lost
// context reports itself instead, and its restore republishes them).
function disposeNative(retract = true) {
  lastPainted = false;
  if (native) {
    native.dispose();
    native = null;
    if (retract) retractLabels();
  }
  displayedPlan = pendingPlan = null;
  viewPlans.clear();
}
// The camera that camera messages have moved to since the last submit. A
// replay (budget retry, visibility, context restore) plans the submitted view
// but must not rewind what is displayed.
function liveCamera() {
  return nativeMode && curBounds ? { bounds: curBounds, width: fullWidth, height: fullHeight, dpr } : null;
}
// Camera messages received since the host's last submit, merged. A replay
// (visibility, context restore) of that submit shows this view; a newer
// submit brings its own and resets it.
let movedCamera = null;
function replayCamera() {
  return movedCamera;
}
// Clear what a preserved drawing buffer still shows once nothing is drawn.
function clearDrawable() {
  if (!gl || contextState !== "active") return;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.disable(gl.SCISSOR_TEST);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0.043, 0.059, 0.090, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
}
let frameId, labelTimer;
const totals = { httpGets: 0, stripUploads: 0, rows: 0 };

let meshOverlay = true;
let framePending = false;
let labelsDue = 0;
let stepWaiters = [];
let stepCredit = 0;
let lastSlow = "off";
let replay = 0;
let testHooks = false;
let lastDrawMs = 0;
let panDrawPending = false;
// Pan-cache settle: a pan frame snapped to whole pixels shows the camera up to half a
// pixel off. SETTLE_MS after the last camera move, one exact frame re-anchors it.
const SETTLE_MS = 100;
let settleTimer = 0, settleDue = false;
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
// Incremental NativeRenderer manifest installation of the current run, if unfinished.
let manifestJob = null;
// Set by `cancel({ clear: true })`: frames draw only the background until the next render.
let frameCleared = false;

function fitScale(w, h, pixels) {
  const max = Number(capabilities.maxTextureSize) || Infinity;
  return Math.min(1, Math.min(max, Math.max(1, pixels)) / Math.max(w, h), Math.sqrt(Math.max(1, pixels) / (w*h)));
}

// Snap a backing dimension down to the size grid (never above `full`).
function snap(size, full) {
  return size >= full ? full : size < SIZE_STEP ? size : size - size % SIZE_STEP;
}

function sizeNative(maxDrawable = Infinity) {
  // Keep room for a tile working set. Apply the quality multiplier *after*
  // fitting the base size, so it still saves work on a budget-limited display.
  const base = fitScale(fullWidth, fullHeight, byteCap / 16);
  // Reserve the LUT a renderer about to be created allocates.
  const budget = drawableBudget();
  const free = Math.min(maxDrawable, budget);
  const scale = Math.min(base * scales[level], fitScale(fullWidth, fullHeight, free / 8));
  let w = snap(Math.max(1, Math.floor(fullWidth * scale)), fullWidth);
  let h = snap(Math.max(1, Math.floor(fullHeight * scale)), fullHeight);
  // The coverage floor overrides quality and a manifest's request to shrink,
  // never the GPU budget: installing rejects a manifest whose floor does not
  // fit. A zoomed-out preview of a displayed manifest can exceed the viewport
  // or budget; paintMode() then paints at most its coarse tiles. A manifest
  // without padded proofs (needsDrawFloor false) has no floor at all.
  const [fw, fh] = drawFloor();
  if (w < fw || h < fh) {
    w = Math.max(w, fw);
    h = Math.max(h, fh);
    // Give back the axis the floor did not raise, down to what the caller
    // allows (`free`), unless the floor itself needs more.
    const limit = Math.max(free, fw * fh * 8);
    if (w * h * 8 > limit && w > fw) w = Math.max(fw, Math.floor(limit / 8 / h));
    if (w * h * 8 > limit && h > fh) h = Math.max(fh, Math.floor(limit / 8 / w));
    if (w * h * 8 > budget) {
      const cap = fitScale(fullWidth, fullHeight, budget / 8);
      w = Math.max(1, Math.min(w, Math.floor(fullWidth * cap)));
      h = Math.max(1, Math.min(h, Math.floor(fullHeight * cap)));
    }
  }
  // Hysteresis: streaming tiles move the free budget by a few bytes per strip.
  // Shrink as soon as the budget or quality level requires it; grow only for a
  // real gain, back to the exact full size, or up to the coverage floor, so a
  // load does not reallocate the drawing buffer on every frame.
  const shrink = w < canvas.width || h < canvas.height;
  const full = w === fullWidth && h === fullHeight;
  const belowFloor = canvas.width < Math.min(w, fw) || canvas.height < Math.min(h, fh);
  if (!shrink && !full && !belowFloor && w * h < canvas.width * canvas.height * GROW_MARGIN ** 2) return;
  resize(w, h);
}
function drawableBudget() {
  // The pan cache ring is optional and yields to the drawable and the tiles: leave it
  // out of the free budget (the renderer re-fits or drops it at the new size).
  return byteCap - (ledger.bytes - bufferBytes - (native?.panCacheBytes ?? 0)) - (native ? 0 : 1024);
}
function floorBytes() {
  const [w, h] = drawFloor();
  return w * h * 8;
}

function quality() {
  const dprScale = canvas.width / fullWidth;
  return { maxTaps: tapLevels[level], dprScale, effectiveDpr: dpr * dprScale, frameMs };
}
function setLevel(next) {
  if (next === level) return;
  level = next;
  slowFrames = fastFrames = 0;
  native.maxTaps = tapLevels[level];
  qualityChanged = true;
  requestDraw();
}

// `cheap`: a pan-cache frame that shaded only edge strips. It can register a slow
// frame, but never counts toward a quality upgrade: blits would raise quality that
// the next full frame (zoom, settle) then has to shed again.
function observeFrame(cost, period, cheap = false) {
  frameMs = cost;
  slowFrames = cost > (period > 25 ? period * 1.25 : Math.max(16.6, period + 1)) ? slowFrames + 1 : 0;
  if (!cheap) fastFrames = cost < 12 ? fastFrames + 1 : 0;
  else if (cost >= 12) fastFrames = 0;
  // Hysteresis: a step that shrinks the drawing buffer needs one more slow frame.
  const needed = level + 1 < scales.length && scales[level + 1] !== scales[level] ? 3 : 2;
  if (slowFrames >= needed && level < 3) setLevel(level + 1);
  else if (fastFrames >= 90 && level > 0) setLevel(level - 1);
}

function discardQueries() {
  for (const sample of queries) gl.deleteQuery(sample.query);
  queries.length = 0;
}
function pollGpuTime() {
  if (!timerExt) return;
  if (gl.getParameter(timerExt.GPU_DISJOINT_EXT)) return discardQueries();
  while (queries.length && gl.getQueryParameter(queries[0].query, gl.QUERY_RESULT_AVAILABLE)) {
    const { query, qualityLevel, upload, cpu, cheap } = queries.shift();
    const ms = gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6;
    gl.deleteQuery(query);
    if (qualityLevel === level && ms > 0) observeFrame(Math.max(ms, cpu) + upload, vsync, cheap);
  }
}
function uploadBudgetSpent(paced) {
  if (relay) return relay.inflight > relay.window;
  const budget = paced ? 0.25 : 4 / (level + 1);
  // Only a probed renderer submits GPU work. Minimal host adapters can
  // synchronously consume a range without providing a display frame clock.
  return capabilities.tested && frameUploads > 0 && uploadMs + stripMs >= budget;
}
function scheduleSettle(epoch) {
  if (settleTimer) return;
  settleTimer = setTimeout(() => {
    settleTimer = 0;
    // An exact frame since (e.g. a readback) may already have settled the view.
    if (generation !== epoch || !nativeMode || !native?.frame.snapped) return;
    settleDue = true;
    requestDraw();
  }, SETTLE_MS);
}
// A camera move cancels a pending settle, including one whose timer already fired
// but whose frame has not run yet: the resumed drag must not draw the exact camera.
function cancelSettle() {
  clearTimeout(settleTimer);
  settleTimer = 0;
  settleDue = false;
}

function resetFrames() {
  cancelSettle();
  repaintDue = false;
  if (framePending) globalThis.cancelAnimationFrame?.(frameId);
  framePending = false;
  clearTimeout(labelTimer);
  clearTimeout(idleTimer);
  frameUploads = uploadMs = stripMs = labelsDue = 0;
  fastFrames = slowFrames = level = 0;
  frameMs = 16;
  qualityChanged = false;
  intervals.length = 0;
  vsync = 1000 / 60;
  discardQueries();
  lastFrameStart = lastFrameEnd = -Infinity;
  panDrawPending = false;
}

function resize(width, height) {
  if (relay) return; // The host's drawable is not part of this worker's budget.
  if (canvas.width === width && canvas.height === height) return;
  // Reallocating the drawing buffer clears it.
  lastPainted = false;
  resizes++;
  // The pan cache ring matches the drawable size. Free it before the drawing buffer
  // grows, so the ledger peak never holds the old ring and the larger buffer at once.
  native?.releasePan("resize");
  // Assign only changed axes (each assignment reallocates the drawing buffer).
  // Shrink first when rotating: the intermediate buffer counts against the budget.
  function set(axis, size) {
    if (canvas[axis] === size) return;
    canvas[axis] = size;
    const bytes = gl ? (canvas.width || 0) * (canvas.height || 0) * 8 : 0;
    ledger.account(bytes - bufferBytes);
    bufferBytes = bytes;
  }
  if (height < canvas.height) set("height", height);
  set("width", width);
  set("height", height);
}

function requestDraw() {
  if (relay) return; // The host schedules its own frames when relayed ops arrive.
  if (framePending || contextState !== "active" || hidden) return;
  framePending = true;
  const epoch = generation, requested = performance.now();
  frameId = requestAnimationFrame(() => {
    // A stale-generation callback belongs to a retired frame clock:
    // resetFrames() already cleared `framePending`, and the new generation may
    // have requested its own frame since. Touch neither that flag nor the
    // new run's PaceGate.
    if (epoch !== generation) return;
    slice.newTurn();
    // Clear before drawing: an early return or a throwing draw must not leave
    // the frame clock parked, or every later requestDraw() becomes a no-op.
    framePending = false;
    try {
      if (contextState !== "active" || hidden) return;
      drawFrame(epoch, requested);
    } catch (error) {
      // Report and keep the frame loop and ingestion alive; the next frame retries.
      self.postMessage({ type: "renderError", message: error?.message ?? String(error), generation });
    } finally {
      // A frame opportunity always releases upload backpressure (PaceGate).
      currentRun?.onFrame?.();
      lastFrameEnd = performance.now();
    }
  });
}

function drawFrame(epoch, requested) {
  const uploadWork = uploadMs;
  uploadMs = frameUploads = 0;
  if (frameCleared) {
    lastPainted = false;
    if (gl) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0.043, 0.059, 0.090, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    } else if (ctx2d) {
      ctx2d.fillStyle = "#0b0f17";
      ctx2d.fillRect(0, 0, canvas.width, canvas.height);
    }
    return;
  }
  if (!nativeMode || !native || !curBounds) {
    if (gl && (frontBounds || backBounds)) presentFrame(false);
    return;
  }
  // Mid-install the previous draw list may reference evicted tiles. The
  // drawing buffer is preserved, so the last frame stays on screen; the
  // installer requests a frame when it completes.
  if (native.installing) return;
  pollGpuTime();
  sizeNative();
  if (qualityChanged) {
    qualityChanged = false;
    self.postMessage({ type: "quality", gpuBudgetBytes: byteCap, ...quality() });
  }
  const start = performance.now();
  const query = timerExt && queries.length < 4 ? gl.createQuery() : null;
  if (query) gl.beginQuery(timerExt.TIME_ELAPSED_EXT, query);
  let frame, painted;
  // Once panning stops, the next frame draws the exact camera (see scheduleSettle).
  const exact = settleDue, repaint = repaintDue;
  settleDue = repaintDue = false;
  try {
    painted = meetsFloor();
    // Crossing the floor either way republishes labels at once.
    if (painted !== labelsPainted) labelsDue = 0;
    lastPainted = false;
    frame = drawNative({ exact, repaint });
    lastPainted = painted;
  } finally {
    if (query) {
      gl.endQuery(timerExt.TIME_ELAPSED_EXT);
      queries.push({ query, qualityLevel: level, upload: uploadWork, cpu: performance.now() - start,
        cheap: frame?.kind === "pan" || frame?.kind === "floor" });
    }
  }
  const { flashing } = frame;
  if (frame.snapped) scheduleSettle(epoch);
  lastDrawMs = performance.now() - start;
  const work = lastDrawMs + uploadWork, interval = start - lastFrameStart;
  const backlogged = requested <= lastFrameEnd + vsync && interval < 250;
  if (level === 0 && backlogged && interval >= 5 && interval <= 35 && work < 0.9 * interval) {
    if (intervals.length === 9) intervals.shift();
    intervals.push(interval);
    vsync = intervals.toSorted((a, b) => a - b)[intervals.length >> 1];
  }
  if (!timerExt) {
    // A queued redraw can reveal asynchronous GPU backpressure. Exclude
    // the time before the request and require a missed display interval.
    const wait = Math.min(interval, start - requested);
    const delayed = backlogged && wait > 1.25 * vsync && (intervals.length >= 3 || wait > 42);
    observeFrame(Math.max(work, delayed ? wait : 0), vsync, frame.kind === "pan" || frame.kind === "floor");
  }
  lastFrameStart = start;
  if (panDrawPending) {
    previewMs = lastDrawMs;
    panDrawPending = false;
  }
  if (start >= labelsDue) {
    labelsDue = start + 100;
    labelsPainted = painted;
    self.postMessage({ type: "manifestLabels", labels: painted ? frame.labels : [] });
  } else if (!flashing && meshOverlay) {
    clearTimeout(labelTimer);
    labelTimer = setTimeout(() => { if (generation === epoch) requestDraw(); }, labelsDue - start + 1);
  }
  if (flashing) requestDraw();
  clearTimeout(idleTimer);
  if (level && !flashing) {
    // Idle: restore full quality in one step, so the drawing buffer is
    // reallocated once instead of once per level every 500 ms.
    idleTimer = setTimeout(() => {
      if (generation === epoch && nativeMode && native && !hidden && !framePending) setLevel(0);
    }, 500);
  }
}


function liveCounters() {
  wasm.rg_native_stats(handle, statsPtr);
  const s = Array.from(new BigUint64Array(memory.buffer, statsPtr, 12), Number);
  return {
    warpCalls: s[0],
    warpPx: s[1],
    visible: s[3],
    strips: s[5],
    rows: s[6] + (native?.retainedRows ?? 0),
    retainedRows: native?.retainedRows ?? 0,
    verts: s[7],
    error: s[9] / 1e6,
    firstBytes: s[10],
    blockLen: s[11],
    resident: native?.tiles.size ?? 0,
    residentCoveredTilesSkipped: wasm.rg_resident_tiles_skipped(handle),
    residentHiddenTiles: wasm.rg_resident_hidden_tiles(handle),
    gpuBytes: ledger.bytes, peakGpuBytes: ledger.peak, gpuBudgetBytes: byteCap,
    generation, ...quality(),
    lookupBytes: native?.cpuBytes ?? 0,
    cells: native?.cells,
    drawMs: previewMs,
    wasmCpuMs,
    sliceYields: slice.yields, maxTurnMs: slice.maxTurnMs, resizes,
    // GPU pan cache: ring-shifted frames, full redraws, saved shading area, ring bytes.
    ...(native ? native.panTelemetry() : PAN_TELEMETRY_IDLE),
  };
}

function initWebGL2(offscreen) {
  const ctx = offscreen.getContext("webgl2", {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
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

function clearTex(tex) {
  const fb = gl.createFramebuffer();
  if (!fb) return false;
  try {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    if (ok) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    return ok;
  } finally {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fb);
  }
}

function releasePatchTextures() {
  for (const [texture, bpp] of [[frontTex, 4], [backTex, 4], [backMaskTex, 1]]) {
    if (texture) {
      gl.deleteTexture(texture);
      ledger.account(-glTexW * glTexH * bpp);
    }
  }
  frontTex = backTex = backMaskTex = null;
  frontBounds = backBounds = maskFillBuf = null;
  glTexW = glTexH = 0;
}

function ensureTextures(width, height, preserveFront, scalable) {
  if (gl) {
    if (byteCap < 17) throw Error("GPU budget cannot fit one Screen Patches pixel");
    const scale = fitScale(width, height, byteCap / 17);
    if (scale < 1 && !scalable) throw Error("Requested raster exceeds the GPU output budget");
    width = Math.max(1, Math.floor(width * scale));
    height = Math.max(1, Math.floor(height * scale));
    if (glTexW !== width || glTexH !== height) releasePatchTextures();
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
  if (glTexW !== width || glTexH !== height || !backTex || !frontTex || !backMaskTex) {
    glTexW = width;
    glTexH = height;
    try {
      frontTex = createTex(gl.RGBA8, width, height);
      ledger.account(width * height * 4);
      backTex = createTex(gl.RGBA8, width, height);
      ledger.account(width * height * 4);
      backMaskTex = createTex(gl.R8, width, height);
      ledger.account(width * height);
      frontBounds = null;
      if (!clearTex(frontTex) || !clearTex(backTex) || !clearTex(backMaskTex)) {
        throw new Error(`WebGL2 texture allocation failed for ${width}x${height}`);
      }
    } catch (error) {
      releasePatchTextures();
      throw error;
    }
  } else {
    clearTex(backTex);
    clearTex(backMaskTex);
    if (!preserveFront) {
      frontBounds = null;
    }
  }
}

function bindTextures() {
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, backTex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, backMaskTex);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, frontTex);
}

function computeBoundsXf(srcBounds, viewBounds) {
  const [fx0, fy0, fx1, fy1] = srcBounds;
  const [cx0, cy0, cx1, cy1] = viewBounds;
  const fw = fx1 - fx0;
  const fh = fy1 - fy0;
  return [(cx1 - cx0) / fw, (cy1 - cy0) / fh, (cx0 - fx0) / fw, (fy1 - cy1) / fh];
}

function presentFrame(backOnly = false) {
  if (!gl || hidden || contextState !== "active") return;
  gl.useProgram(glProg);
  gl.bindVertexArray(null);
  gl.viewport(0,0,canvas.width,canvas.height);
  bindTextures();
  gl.uniform1i(uBackOnlyLoc, backOnly ? 1 : 0);
  if (!backOnly && backBounds && curBounds) {
    const [bsx, bsy, box, boy] = computeBoundsXf(backBounds, curBounds);
    gl.uniform4f(uBackXfLoc, bsx, bsy, box, boy);
  } else {
    gl.uniform4f(uBackXfLoc, 1, 1, 0, 0);
  }
  if (!backOnly && frontBounds && curBounds) {
    const [sx, sy, ox, oy] = computeBoundsXf(frontBounds, curBounds);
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
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, backTex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      x,
      y,
      w,
      h,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array(memory.buffer, ptr, len),
    );
    // Mark arrived patch in backMaskTex so arriving alpha=0 nodata overrides stale frontTex.
    const maskLen = w * h;
    if (!maskFillBuf || maskFillBuf.byteLength < maskLen) {
      maskFillBuf = new Uint8Array(Math.max(maskLen, 64 * 64));
      maskFillBuf.fill(255);
    }
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, backMaskTex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      x,
      y,
      w,
      h,
      gl.RED,
      gl.UNSIGNED_BYTE,
      maskFillBuf.subarray(0, maskLen),
    );
  } else if (ctx2d) {
    const pixels = new Uint8ClampedArray(len);
    pixels.set(new Uint8Array(memory.buffer, ptr, len));
    ctx2d.putImageData(new ImageData(pixels, w, h), x, y);
  }
}

// Keep in sync with `RG_ABI_VERSION` in `crates/rg-wasm/src/lib.rs`.
const EXPECTED_WASM_ABI_VERSION = 1;
let wasmPromise = null;
function ensureWasm() {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const wasmUrl = new URL("../wasm/rg_wasm.wasm", import.meta.url);
      const resp = await fetch(wasmUrl);
      const { instance } = await WebAssembly.instantiateStreaming(resp, {});
      const ex = instance.exports;
      const abi = ex.rg_abi_version?.();
      if (abi !== EXPECTED_WASM_ABI_VERSION) {
        throw new Error(
          `rg_wasm ABI mismatch: expected ${EXPECTED_WASM_ABI_VERSION}, got ${abi ?? "none"} (rebuild rg_wasm.wasm)`
        );
      }
      const iPtr = ex.rg_alloc(INGEST_SLAB_BYTES);
      const fPtr = ex.rg_alloc(32);
      const rPtr = ex.rg_alloc(40);
      const sPtr = ex.rg_alloc(96);
      const hPtr = ex.rg_alloc(256);
      const idPtr = ex.rg_alloc(MAX_INPUTS * 8);
      const dPtr = ex.rg_alloc(80);
      const eng = ex.rg_engine_new(16 * 1024 * 1024, 16);
      if (!iPtr || !fPtr || !rPtr || !sPtr || !hPtr || !idPtr || !dPtr || !eng) {
        throw new Error("WASM scratch allocation failed");
      }
      wasm = ex;
      memory = ex.memory;
      ingestPtr = iPtr;
      fetchInfoPtr = fPtr;
      rectPtr = rPtr;
      statsPtr = sPtr;
      histPtr = hPtr;
      srcIdsPtr = idPtr;
      f64Ptr = dPtr;
      handle = eng;
    })();
  }
  return wasmPromise;
}

// Finish an interrupted manifest installation so the renderer's tile set and
// draw list stay consistent for the next query (rare: a retire mid-install).
function finishManifestJob() {
  const job = manifestJob;
  manifestJob = null;
  if (!job) return;
  try {
    for (const _ of job);
    // The finished tiles are drawable: they bring their plan's floor, or are
    // dropped if it no longer fits (as a completed install would be).
    if (pendingPlan && floorBytes() > drawableBudget()) clearMosaic();
    else if (pendingPlan) {
      displayedPlan = pendingPlan;
      recordViewPlan();
    }
  } catch {
    clearMosaic();
  }
}

function retireRun() {
  finishManifestJob();
  if (native?.streaming && native.visible.length) {
    const capacity = native.visible.length;
    const ptr = wasm.rg_alloc(4 * capacity);
    if (ptr) {
      try {
        const count = wasm.rg_native_completed_tiles(handle, ptr, capacity);
        for (const id of new Uint32Array(memory.buffer, ptr, count)) {
          const t = native.visible[id];
          if (t && t.genRows === t.h) t.complete = true;
        }
      } finally {
        wasm.rg_free(ptr, 4 * capacity);
      }
    }
    native.streaming = false;
  }
  currentRun?.releaseGate?.();
  currentRun = null;
  // A retired run installs no manifest; its plan no longer floors the drawable.
  pendingPlan = null;
  sketchReady = false;
  activeRunId++;
  stepCredit=0;
  for (const wake of stepWaiters.splice(0)) wake();
}

function abortActive() {
  retireRun();
  native?.abandonPartialRows();
  for (const ctrl of activeControllers.values()) ctrl.abort();
  activeControllers.clear();
  if (wasm && handle) {
    wasm.rg_cancel_active(handle);
  }
}

function updateStyle({ vmin, vmax, resample = 1, rampKind, paletteBytes = null, discrete = null, rgbIrBytes = null }) {
  let ptr = 0;
  try {
    if (rgbIrBytes) {
      native.style(vmin, vmax, resample === 1, null, false);
      requestDraw();
      return;
    }
    if (paletteBytes !== null && paletteBytes !== undefined) {
      if (!(paletteBytes instanceof Uint8Array) || paletteBytes.byteLength !== 1024) {
        throw Error("Custom paletteBytes must be a 1024-byte Uint8Array");
      }
    }
    const hasCustom = paletteBytes instanceof Uint8Array;
    const isDiscrete = discrete !== null && discrete !== undefined
      ? Boolean(discrete)
      : (hasCustom || rampKind === 4 || rampKind === 5);
    let lut = null;
    if (hasCustom) {
      lut = paletteBytes;
      native.rampKind = -1;
    } else if (rampKind !== native.rampKind) {
      ptr = wasm.rg_alloc(1024);
      if (!ptr || wasm.rg_ramp_lut(rampKind, ptr) !== 1024) throw Error("Invalid native color ramp");
      lut = new Uint8Array(memory.buffer, ptr, 1024);
      native.rampKind = rampKind;
    }
    if (lut) {
      // Sample 64 LUT entries for the HUD sparkline, one per 1/64 of the stretch.
      rampColors = Array.from({ length: 64 }, (_, i) => {
        const offset = 4 * (4 * i + 2);
        return `rgb(${lut[offset]} ${lut[offset + 1]} ${lut[offset + 2]})`;
      });
    }
    native.style(vmin, vmax, resample === 1 && !isDiscrete, lut, isDiscrete);
    requestDraw();
  } finally {
    if (ptr) wasm.rg_free(ptr, 1024);
  }
}

function sketchBins({ vmin, vmax }) {
  const n = wasm.rg_last_sketch_rebin(handle, vmin, vmax, histPtr, 64);
  return Array.from(new Uint32Array(memory.buffer, histPtr, n));
}

function readSketch(style) {
  if (!wasm.rg_last_sketch_summary(handle, histPtr)) return null;
  const [valid, invalid, min, max, mean, stddev, p2, p50, p98] =
    new Float64Array(memory.buffer, histPtr, 10);
  return { valid, invalid, min, max, mean, stddev, p2, p50, p98, bins: sketchBins(style) };
}

function lastErrorText() {
  const ep = wasm.rg_last_error_ptr(handle), el = wasm.rg_last_error_len(handle);
  return el > 0 ? new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el)) : "";
}

// Read `n` f64 written by an rg_* call that succeeded. Views are created after the call
// because the call may grow (and detach) WASM memory.
function readF64(n) {
  return Array.from(new Float64Array(memory.buffer, f64Ptr, n));
}

// Exact engine readout from the warm block cache (never fetches, never renders).
// Scalar layers report `value`; True-Color layers report the `rgb` channel values before the
// stretch plus the displayed `rgba` texel.
function exactAt(x, y) {
  if (!wasm || !handle) return null;
  const kind = wasm.rg_inspect_3857(handle, x, y, f64Ptr);
  if (!kind) return null;
  const r = readF64(10);
  const rgb = kind === 2;
  const packed = r[9];
  const mosaic = lastQuery?.type === "nativeMosaic3857";
  return {
    // Painter index of the mosaic scene that answered (topmost valid, else topmost covering).
    ...(mosaic ? { scene: wasm.rg_last_inspect_scene(handle) } : {}),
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
function inspectAt(x, y) {
  // Inspection answers for the frame on screen: none after a clear, a resize or
  // a below-floor frame (background or coarse preview), and none mid-install
  // (nothing is drawn then).
  const gpu = nativeMode && native && contextState === "active" && !frameCleared && !native.installing &&
    lastPainted ? native.lookup(x, y) : null;
  // A fallback texel belongs to an earlier plan; the engine answers for the current one.
  return { gpu, exact: gpu?.fallback ? null : exactAt(x, y) };
}

// Header-only probe: parse each source's TIFF header (no pixel blocks) and report its
// EPSG:3857 footprint. Like any submission this supersedes the active render.
async function probe(msg) {
  const fail = (message) => self.postMessage({ type: "probeError", seq: msg.seq, message });
  try {
    if (!wasm) await ensureWasm();
    if (contextState !== "active") throw Error("WebGL context lost");
    const sources = msg.sources;
    if (!Array.isArray(sources) || !sources.length || sources.length > MAX_INPUTS) {
      throw Error(`probe needs 1..${MAX_INPUTS} source URLs`);
    }
    retireRun();
    const runId = activeRunId;
    const srcIds = sources.map((url) => getOrAssignSourceId(url, msg.sourceRevision));
    sources.forEach((url, i) => configureTransport(url, srcIds[i]));
    new Uint32Array(memory.buffer, srcIdsPtr, srcIds.length).set(srcIds);
    const qid = wasm.rg_submit_probe(handle, srcIdsPtr, srcIds.length);
    if (!qid) throw Error(lastErrorText() || "probe submission failed");
    let httpGets = 0, bytesMeta = 0, done = false;
    const finish = (post) => {
      done = true;
      if (currentRun === run) currentRun = null;
      post();
    };
    const pump = () => {
      if (runId !== activeRunId || done) return;
      try {
        while (true) {
          const code = wasm.rg_poll(handle, 1_000_000n);
          if (code === 0) break;
          if (code === 1) {
            wasm.rg_last_fetch_info(handle, fetchInfoPtr);
            const dv = new DataView(memory.buffer, fetchInfoPtr, 32);
            const fetchId = dv.getBigUint64(0, true);
            const sourceId = Number(dv.getBigUint64(8, true));
            httpGets++;
            totals.httpGets++;
            void startFetch(fetchId, sourceId, dv.getBigUint64(16, true), dv.getBigUint64(24, true), false, true);
          } else if (code === 3) {
            // [min_x, min_y, max_x, max_y, width, height] per source, or null without usable georeferencing.
            const bounds = srcIds.map((id) => (wasm.rg_source_bounds_3857(handle, id, f64Ptr) ? readF64(6) : null));
            finish(() => self.postMessage({ type: "probed", seq: msg.seq, sources, bounds, bytesMeta, httpGets }));
            break;
          } else if (code === 4) {
            setTimeout(pump, 0);
            break;
          } else if (code === 5) {
            wasm.rg_last_fetch_info(handle, fetchInfoPtr);
            const fid = new DataView(memory.buffer, fetchInfoPtr, 8).getBigUint64(0, true);
            activeControllers.get(fid)?.abort();
            activeControllers.delete(fid);
          } else {
            const message = code < 0 ? lastErrorText() || "Engine returned failure state"
              : `unexpected probe poll code ${code}`;
            finish(() => {
              abortActive();
              fail(message);
            });
            break;
          }
        }
      } catch (err) {
        finish(() => {
          abortActive();
          fail(err.message);
        });
      }
    };
    const run = {
      pump,
      async waitForSlice() {},
      measureNetwork: true,
      onBytes(n) { bytesMeta += n; },
      bytesPerMs: 0,
      maxSlice: INGEST_SLAB_BYTES,
    };
    currentRun = run;
    pump();
  } catch (err) {
    fail(err.message);
  }
}

function applyCamera(msg) {
  panDrawPending = nativeMode;
  curBounds = msg.bounds;
  if (msg.width && msg.height) {
    if (nativeMode) {
      fullWidth = msg.width;
      fullHeight = msg.height;
      dpr = Math.max(1, msg.dpr ?? dpr);
    } else if (gl && contextState === "active" && !hidden) {
      const scale = fitScale(msg.width, msg.height, (byteCap - glTexW * glTexH * 9) / 8);
      resize(Math.max(1, Math.floor(msg.width * scale)), Math.max(1, Math.floor(msg.height * scale)));
    }
  }
  requestDraw();
}

function refreshMosaicFilter() {
  if (lastQuery?.type !== "nativeMosaic3857" || !native?.bilinear || !wasm.rg_resident_filter_refresh(handle)) {
    return false;
  }
  // Reuse the current render id, formula, textures, and engine cache. A style
  // edit must never replay a cold-load demonstration or discard a partial tile.
  // Like any replay it plans the submitted view, but must not rewind the
  // camera that camera messages have moved since.
  void submit({ ...lastQuery, coldReload: false, forceReplay: false },
    { camera: replayCamera(), filterUpgrade: true, replay: true });
  return true;
}

// `camera`: the display state a replay keeps (see replayCamera()).
// `filterUpgrade`: sample nearest until the replacement's filter donors are ready.
// `replay`: `msg` re-sends the host's last submit, so the camera moved since it survives.
async function submit(msg, { camera = null, filterUpgrade = false, replay = false } = {}) {
  if (msg !== lastQuery && !replay) movedCamera = null;
  lastQuery = msg;
  if (contextState === "failed") {
    restorePending = true;
    return restoreContext();
  }
  if (contextState !== "active" || hidden) return;
  const epoch = generation;
  try {
    if (!wasm) await ensureWasm();
    if (msg !== lastQuery || epoch !== generation || hidden) return;
    if (NATIVE_TYPES.includes(msg.type) && capabilities.reason) {
      fallback(msg, capabilities.reason, camera);
    } else {
      runQuery(msg, { camera, filterUpgrade });
      // Screen Patches render the submitted view; show the replay's camera.
      if (camera && !nativeMode) applyCamera(camera);
    }
  } catch (err) {
    if (msg !== lastQuery || epoch !== generation || hidden) return;
    abortActive();
    self.postMessage({ type: "error", message: err.message });
  }
}

function fallback(msg, reason, camera = null) {
  if (relay) {
    // Screen patches need a worker-owned canvas; a relayed host has none.
    self.postMessage({ type: "error", message: reason, fallback: true });
    return;
  }
  // Screen Patches composite one source set; a mosaic has no patch fallback.
  if (msg.type === "nativeMosaic3857") {
    // abortActive() retires the run, so its pendingPlan no longer floors the drawable.
    abortActive();
    if (capabilities) byteCap = Math.min(msg.gpuBytes ?? capabilities.gpuBudgetBytes, capabilities.gpuBudgetBytes);
    // A planner budget miss on a transient pan or zoom leaves the displayed
    // manifest valid: keep painting it while it still fits this cap. Its floor
    // still gates every frame (paintMode()), and frames republish
    // its labels, so neither is retracted here.
    if (native && displayedPlan && !capabilities?.reason && ledger.bytes - bufferBytes + 8 <= byteCap) {
      releasePatchTextures();
      if (gl && contextState === "active") {
        sizeNative();
        requestDraw();
      }
      self.postMessage({ type: "error", message: "Native mosaic unavailable: " + reason });
      return;
    }
    // Otherwise release what an earlier, larger budget kept resident, native
    // tiles or Screen Patches. Nothing replaces them, and this submit's cap may
    // be below them (a capability fallback never reaches runQuery's cap).
    disposeNative(false);
    releasePatchTextures();
    retractLabels();
    if (gl && contextState === "active") {
      sizeNative();
      clearDrawable();
    }
    self.postMessage({ type: "error", message: "Native mosaic unavailable: " + reason });
    return;
  }
  self.postMessage({ type: "fallback", reason });
  runQuery({ ...msg, type: "viewport3857", slowMo: "off" });
  // A replay keeps the camera moved since its submit.
  if (camera) applyCamera(camera);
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
  capabilities = NativeRenderer.capabilities(gl, deviceProfile, ledger);
  byteCap = capabilities.gpuBudgetBytes;
}
function setContext(state, reason) {
  contextState = state;
  self.postMessage({ type: "context", state, generation, reason });
}

function restoreContext() {
  if (!restorePending || hidden) return;
  restorePending = false;
  setContext("restoring");
  try {
    openContext();
    if (!gl) throw Error("Restored WebGL2 context unavailable");
    setContext("active");
    reportReady("restored");
    if (lastQuery) void submit(lastQuery, { camera: replayCamera() });
  } catch (error) {
    if (glProg) gl?.deleteProgram(glProg);
    glProg = gl = null;
    ledger.account(-bufferBytes);
    bufferBytes = 0;
    setContext("failed", error.message);
  }
}

function reportReady(type) {
  self.postMessage({ type, renderer: relay ? "relay" : gl ? "webgl2" : "2d", capabilities,
    tier: capabilities.tier, gpuBudgetBytes: capabilities.gpuBudgetBytes, generation });
}

function relaySink(epoch, window) {
  const sink = {
    epoch, window, inflight: 0, ops: [], transfer: [], bytes: 0, queued: false,
    op(op, transfer = [], bytes = 0) {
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
      if (!this.ops.length) return;
      const ops = this.ops, transfer = this.transfer, bytes = this.bytes;
      this.ops = [];
      this.transfer = [];
      this.bytes = 0;
      self.postMessage({ type: "relay", epoch: this.epoch, ops, bytes }, transfer);
    },
  };
  return sink;
}

function initRelay(msg) {
  const caps = msg.capabilities ?? {};
  relay = relaySink(msg.epoch ?? 0, Math.max(1 << 20, msg.relayWindow ?? RELAY_WINDOW));
  canvas = { width: 1, height: 1 };
  gl = headlessGL();
  bufferBytes = 0;
  capabilities = {
    tested: true, reason: null, relay: true,
    maxTextureSize: Number(caps.maxTextureSize) || 4096,
    gpuBudgetBytes: Number(caps.gpuBudgetBytes) || 64 * 1024 * 1024,
    tier: caps.tier ?? "relay",
    df64Verified: caps.df64Verified ?? false,
  };
  byteCap = capabilities.gpuBudgetBytes;
}

self.onmessage = async (ev) => {
  // Every message handler starts a fresh event-loop turn.
  slice.newTurn();
  const msg = ev.data;
  if (msg.type === "init" && msg.relay) {
    testHooks = !!msg.testHooks;
    try {
      initRelay(msg);
      await ensureWasm();
    } catch (e) {
      self.postMessage({ type: "error", message: "Relay init failed: " + e.message });
      return;
    }
    reportReady("ready");
    return;
  }
  if (relay && msg.type === "relayAck") {
    if (msg.epoch !== relay.epoch) return;
    relay.inflight = Math.max(0, relay.inflight - (msg.bytes ?? 0));
    if (relay.inflight <= relay.window) currentRun?.onFrame?.();
    return;
  }
  if (relay && msg.type === "relayResync") {
    // The host lost its GPU cache (context loss, replay error). Start a new epoch from
    // an empty mirror so the engine re-emits every visible tile from its warm cache.
    relay.epoch = msg.epoch;
    relay.ops = [];
    relay.transfer = [];
    relay.bytes = relay.inflight = 0;
    if (native) {
      native.clear();
      // The host's new renderer starts with an all-zero LUT: forget the uploaded ramp so the
      // next updateStyle() relays the 1024-byte table again (custom palettes always resend).
      native.rampKind = undefined;
    }
    // `resubmit: false` when the host follows up with its own (new-source) query.
    if (msg.resubmit !== false && lastQuery && contextState === "active") await submit(lastQuery, { camera: replayCamera() });
    return;
  }
  // { type: "codecDecode", id, codec: "blosc", bytes: ArrayBuffer | TypedArray, maxBytes? }
  // -> { type: "codecDecoded", id, bytes } (transferred) | { type: "codecError", id, code, message }
  if (msg.type === "codecDecode") {
    try {
      const src = ArrayBuffer.isView(msg.bytes)
        ? new Uint8Array(msg.bytes.buffer, msg.bytes.byteOffset, msg.bytes.byteLength)
        : new Uint8Array(msg.bytes);
      const out = await codecs.decode(msg.codec, src, { maxBytes: msg.maxBytes ?? undefined });
      self.postMessage({ type: "codecDecoded", id: msg.id, bytes: out.buffer }, [out.buffer]);
    } catch (e) {
      self.postMessage({ type: "codecError", id: msg.id, codec: msg.codec, code: e.code ?? 0, message: e.message });
    }
    return;
  }
  if (msg.type === "init") {
    canvas = msg.canvas;
    testHooks = !!msg.testHooks;
    try {
      deviceProfile = msg.deviceProfile;
      openContext();
    } catch (e) {
      self.postMessage({ type: "error", message: "WebGL2 init failed: " + e.message });
      return;
    }
    if (!gl) {
      ctx2d = canvas.getContext("2d");
    }
    if (gl) {
      canvas.addEventListener("webglcontextlost", (event) => {
        event.preventDefault();
        if (contextState === "lost") return;
        generation++;
        restorePending = false;
        setContext("lost");
        resetFrames();
        abortActive();
        disposeNative(false);
        releasePatchTextures();
        gl?.useProgram(null);
        if (glProg) gl.deleteProgram(glProg);
        ledger.account(-bufferBytes);
        bufferBytes = 0;
        glProg = gl = null;
      });
      canvas.addEventListener("webglcontextrestored", () => {
        if (contextState !== "lost" && contextState !== "failed") return;
        restorePending = true;
        restoreContext();
      });
    }
    try {
      await ensureWasm();
    } catch (e) {
      self.postMessage({ type: "error", message: "Init failed: " + (e?.message || e) });
      return;
    }
    reportReady("ready");
    return;
  }
  if (msg.type === "visibility") {
    if (hidden === Boolean(msg.hidden)) return;
    hidden = Boolean(msg.hidden);
    if (!hidden && restorePending) return restoreContext();
    if (contextState !== "active") return;
    if (hidden) {
      generation++;
      resetFrames();
      abortActive();
      native?.trim(curBounds);
      releasePatchTextures();
    } else if (lastQuery) await submit(lastQuery, { camera: replayCamera() });
    return;
  }
  if (msg.type === "cancel") {
    lastQuery = null;
    abortActive();
    if (msg.clear) {
      // Blank the display and labels but keep resident tiles: the next
      // render of the same area is still warm (no refetch, no reupload).
      frameCleared = true;
      native?.releasePan("clear");
      labelsDue = 0;
      retractLabels();
      requestDraw();
    }
    self.postMessage({ type: "cancelled", cleared: Boolean(msg.clear) });
    return;
  }
  if (msg.type === "camera") {
    // Reversing while every request is still waiting for headers costs no body
    // progress. Once any response starts, let the replacement match its blocks.
    if (msg.reverseWheel && currentRun && activeControllers.size &&
        [...activeControllers.values()].every(ctrl => !ctrl.receivedHeaders)) {
      abortActive();
    }
    cancelSettle();
    if (curBounds && msg.bounds?.every((v, i) => v === curBounds[i])) repaintDue = true;
    // Merge only what this message applies: a pan without a (nonzero) size
    // keeps the last size, exactly as applyCamera() does.
    movedCamera = { ...movedCamera, bounds: msg.bounds };
    if (msg.width && msg.height) {
      Object.assign(movedCamera, { width: msg.width, height: msg.height });
      if (msg.dpr) movedCamera.dpr = msg.dpr;
    }
    applyCamera(msg);
    return;
  }
  if (msg.type === "nativeStyle") {
    if (NATIVE_TYPES.includes(lastQuery?.type)) {
      if (Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "paletteBytes")) {
        lastQuery.paletteBytes = null;
      }
      if (Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "discrete")) {
        lastQuery.discrete = null;
      }
      Object.assign(lastQuery, msg.style);
      if (native && contextState === "active" && !hidden && nativeMode) {
        const before = liveCounters(), {httpGets, stripUploads} = totals;
        const start = performance.now();
        updateStyle(waitingForFilterDonors ? { ...lastQuery, resample: 0 } : lastQuery);
        const bins = sketchReady ? sketchBins(lastQuery) : null;
        const styleMs = performance.now() - start;
        self.postMessage({ type: "nativeStyled", bins, rampColors, styleMs, viewportId: lastQuery.viewportId, rows: liveCounters().rows - before.rows,
          uploads: totals.stripUploads - stripUploads, gets: totals.httpGets - httpGets });
        refreshMosaicFilter();
      }
    }
    return;
  }
  if (msg.type === "mesh") {
    if (lastQuery) lastQuery.mesh = msg.enabled;
    meshOverlay = msg.enabled;
    requestDraw();
    return;
  }
  if (msg.type === "inspect") {
    self.postMessage({ type: "inspected", seq: msg.seq, x: msg.x, y: msg.y, ...inspectAt(msg.x, msg.y) });
    return;
  }
  if (msg.type === "probe") {
    await probe(msg);
    return;
  }
  if (msg.type === "netStep") {
    if (stepWaiters.length) stepWaiters.shift()();
    else stepCredit++;
    return;
  }
  if (testHooks && msg.type === "testContextLoss" && gl) {
    const loss = gl.getExtension("WEBGL_lose_context");
    canvas.addEventListener("webglcontextlost", () => {
      const epoch = generation;
      setTimeout(() => { if (contextState !== "active" && epoch === generation) loss.restoreContext(); }, 10);
    }, {once:true});
    loss.loseContext();
    return;
  }
  // Mid-install the draw list may reference evicted tiles and the plan's floor
  // is not yet promoted; frames are paused then, and so is readback.
  if (testHooks && msg.type === "readPixels" && (hidden || contextState !== "active" || !nativeMode || !native || native.installing)) {
    self.postMessage({ type: "pixelsUnavailable", reason: "Native framebuffer unavailable" });
    return;
  }
  if (testHooks && msg.type === "readPixels" && nativeMode && native && !hidden && contextState === "active") {
    sizeNative();
    // A coarse preview below the floor is not painted for inspection.
    const painted = !frameCleared && meetsFloor();
    const preview = !frameCleared && paintMode() === "coarse";
    if (frameCleared) drawFrame(generation, performance.now());
    else drawNative(true);
    // The next frame republishes labels if this readback crossed the floor.
    if (painted !== labelsPainted) requestDraw();
    lastPainted = painted;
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
      preview,
      needsDrawFloor: displayedPlan ? displayedPlan.needsDrawFloor : null,
      coarsePreview: displayedPlan ? displayedPlan.coarsePreview : null,
      coarseDropped: native.coarseDroppedViews.has(native.viewSerial),
      counters: liveCounters(), totals,
      activeControllers: activeControllers.size,
      tiles: native.visible.filter(Boolean).map((t) => ({ key: t.key, rows: t.readyRows, level: t.level })),
    }, [pixels.buffer]);
    return;
  }
  if (relay && msg.type === "nativeMosaic3857") {
    // A relayed host draws at its own resolution, so the worker cannot hold
    // a mosaic's coverage floor (rg_geo::MOSAIC_MIN_DRAW_FRACTION) there.
    self.postMessage({ type: "error", message: "Native mosaics are not supported in relay mode" });
    return;
  }
  if (["run", "viewport3857", "xyzTile", ...NATIVE_TYPES].includes(msg.type)) {
    await submit(msg);
  }
};

// Fail a fetch in the engine, carrying the host's cause when there is one.
function failFetch(fetchId, reason) {
  if (reason && wasm.rg_fetch_fail) {
    const bytes = new TextEncoder().encode(reason);
    withWasmArray(Uint8Array, bytes, (ptr) => wasm.rg_fetch_fail(handle, fetchId, ptr, bytes.length));
  } else {
    wasm.rg_fetch_end(handle, fetchId, 0);
  }
}

function parseContentRangeStart(header) {
  if (!header) return null;
  const m = /^bytes\s+(\d+)-/.exec(header);
  return m ? BigInt(m[1]) : null;
}

// Revisions and distinct source URLs can share a browser connection pool.
const originIds = new Map();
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
  if (!wasm || !handle) return;
  const origin = originOf(url);
  if (!originIds.has(origin)) originIds.set(origin, originIds.size + 1);
  const kind = guessProto(url);
  wasm.rg_set_transport(handle, sourceId, originIds.get(origin), kind === "h1" ? 6 : 0);
  if (fetchId !== undefined) wasm.rg_set_fetch_transport(handle, fetchId, kind === "h2");
}

// A replay (budget retry, filter refresh) plans the submitted view, but keeps
// the display state (`camera`) that camera messages have moved since.
function runQuery(msg, { camera = null, filterUpgrade = false } = {}) {
  waitingForFilterDonors = filterUpgrade;
  const slowMo = msg.slowMo ?? "off";
  const cold = Boolean(msg.coldReload);
  const shouldReplay = cold || msg.forceReplay || slowMo !== lastSlow;
  const replaceEngine = cold || (shouldReplay && ["net1", "net02", "step"].includes(slowMo));
  if (replaceEngine) {
    abortActive();
  } else {
    retireRun();
    // Submit atomically so the engine can match even newly started shared GETs.
    if (handle && wasm.rg_arena_used(handle) > msg.arenaBytes) wasm.rg_supersede_active(handle);
  }
  const runId = activeRunId, epoch = generation;
  frameCleared = false;
  // Per-query scheduler knobs (all optional): frame-slice budget, pace-gate
  // watchdog and network deadlines. Defaults live in scheduler.js.
  slice.budgetMs = msg.sliceMs > 0 ? msg.sliceMs : DEFAULT_SLICE_MS;
  fetchTimeouts = {
    headerMs: msg.fetchTimeouts?.headerMs ?? DEFAULT_HEADER_TIMEOUT_MS,
    idleMs: msg.fetchTimeouts?.idleMs ?? DEFAULT_IDLE_TIMEOUT_MS,
  };

  const mosaic = msg.type === "nativeMosaic3857" ? mosaicScenes(msg) : null;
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
    arenaBytes,
    bandRows = 16,
    throttleMbps = slowMo === "net02" ? 0.2 : slowMo === "net1" ? 1 : 0,
    vmin,
    vmax,
    rampKind,
  } = msg;

  if (!mosaic && sources.length > MAX_INPUTS) {
    throw Error(`Too many sources (${sources.length} > ${MAX_INPUTS})`);
  }

  const isRgb = Array.isArray(rgbIrBytes) && rgbIrBytes.length === 3;
  let { width, height } = msg;
  byteCap = Math.min(msg.gpuBytes ?? capabilities.gpuBudgetBytes, capabilities.gpuBudgetBytes);
  fullWidth = width;
  fullHeight = height;
  dpr = Math.max(1, msg.dpr ?? 1);
  const outH = type === "xyzTile" ? width : height;
  const isMap = type === "viewport3857";
  nativeMode = NATIVE_TYPES.includes(type);
  if (shouldReplay && (cold || slowMo === "paced")) replay++;
  if (replaceEngine) {
    // Deliberately start the network demonstration cold, including displayed rows.
    const replacement = wasm.rg_engine_new(arenaBytes, bandRows);
    if (!replacement) throw Error("Failed to recreate the streaming engine");
    wasm.rg_engine_free(handle);
    handle = replacement;
    if (!cold) replay++;
  }
  lastSlow = slowMo;
  wasm.rg_set_draining_enabled(handle, slowMo === "off");
  const srcIds = sources.map((url, i) => getOrAssignSourceId(url, inputs?.[i].revision ?? msg.sourceRevision));
  const bindings = srcIds.flatMap((id, i) => [id, inputs?.[i].band ?? 0]);
  if (nativeMode) {
    if (!gl) throw Error("Native Mesh requires WebGL2");
    releasePatchTextures();
    if (byteCap < 1032) {
      // Release what the previous, larger cap allowed before rejecting.
      disposeNative();
      sizeNative();
      return fallback(msg, "GPU budget cannot fit the native LUT and tile", camera);
    }
    // A lowered cap applies now, not only once this run plans: a cancel,
    // probe or hide could otherwise retire it with the old tiles resident.
    // The pan cache ring yields first: it is optional, the tiles are not.
    if (native?.panCacheBytes && ledger.bytes - bufferBytes + 8 > byteCap) {
      native.panStats.budgetEvictions++;
      native.releasePan("budget");
    }
    if (native && ledger.bytes - bufferBytes + 8 > byteCap) clearMosaic();
    // The engine plans mobile tiers in CSS pixels.
    const cssPlan = capabilities.tier !== "desktop";
    const planW = cssPlan ? Math.max(1, Math.round(width / dpr)) : width;
    const planH = cssPlan ? Math.max(1, Math.round(height / dpr)) : height;
    if (camera?.width && camera.height) ({ width: fullWidth, height: fullHeight } = camera);
    if (camera?.dpr) dpr = Math.max(1, camera.dpr);
    pendingPlan = mosaic ? mosaicPlan(bounds, planW, planH) : null;
    // A single view replaces the mosaic painters at once.
    if (!mosaic) displayedPlan = null;
    const maxSize = Number(capabilities.maxTextureSize) || Infinity;
    // Before its manifest, a mosaic is assumed to need the floor.
    const [floorW, floorH] = [planW, planH].map(v => Math.ceil(v / MOSAIC_MIN_DRAW_FRACTION));
    if (mosaic && (floorW > maxSize || floorH > maxSize)) {
      // The coverage floor at the planned camera exceeds the largest drawing buffer.
      disposeNative();
      sizeNative();
      return fallback(msg, "The mosaic's minimum drawable exceeds the GPU's maximum size", camera);
    }
    if (mosaic && floorW * floorH * 8 > byteCap - 1032) {
      // Release what the previous, larger cap allowed before rejecting.
      disposeNative();
      sizeNative();
      return fallback(msg, "GPU budget cannot fit the mosaic's minimum drawable", camera);
    }
    curBounds = camera?.bounds ?? bounds;
    sizeNative();
    try {
      // Relay hosts draw on their own context; only the standalone canvas caches pans.
      native ??= relay ? new RelayRenderer(gl, createTex, capabilities, ledger, relay)
        : new NativeRenderer(gl, createTex, capabilities, ledger, { panCache: true });
    } catch (error) {
      capabilities.reason = error.message;
      return fallback(msg, error.message, camera);
    }
    native.byteCap = byteCap;
    native.retainedRows = 0;
    native.maxTaps = tapLevels[level];
    meshOverlay = msg.mesh ?? true;
    width = planW;
    height = planH;
    const exprKey = isRgb
      ? `${replay}/rgb/${vmin}/${vmax}/${gamma}/${rgbIrBytes.map((b) => b.join(",")).join("|")}`
      : `${replay}/${irBytes.join(",")}`;
    if (mosaic) {
      // Mosaic tiles are keyed by their scene's bindings, so scene edits keep residency.
      native.layer("mosaic", exprKey, false);
      let at = 0;
      // As the planner does, a repeated scene paints at its last occurrence whose
      // catalog bounds reach the planned camera (Camera3857::intersects).
      const eligible = mosaic.counts.map((_, i) => {
        const b = mosaic.envelopes.slice(4 * i, 4 * i + 4);
        return b.some(Number.isNaN) || cameraIntersects(bounds, b);
      });
      native.setScenes(mosaic.counts.map((n) => bindings.slice(2 * at, 2 * (at += n)).join(",")), eligible);
    } else {
      native.layer(bindings.join(","), exprKey, isRgb);
      native.setScenes(null);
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
    // The wire planner charges each tile a private uint16 index array. A
    // regular grid's indices cost at most half its vertices. Let the exact
    // resident-set check try that shared-grid saving before lowering the IFD.
    const tileBudget = byteCap - 1024 - 8;
    wasm.rg_set_native_gpu_budget(handle, Math.max(1, msg.planBudget ?? Math.ceil(tileBudget * 1.5)));
  } else {
    disposeNative();
    resetFrames();
    ensureTextures(width, outH, isMap, isMap || type === "xyzTile");
    width = canvas.width;
    height = canvas.height;
    if (cold) {
      frontBounds = null;
      if (frontTex) clearTex(frontTex);
    }
    backBounds = isMap ? bounds : null;
    curBounds = backBounds;
    presentFrame(!isMap);
  }

  wasm.rg_set_budget(handle, arenaBytes, bandRows);
  sources.forEach((url, i) => configureTransport(url, srcIds[i]));

  if (!mosaic) new Uint32Array(memory.buffer, srcIdsPtr, srcIds.length).set(srcIds);

  const t0 = performance.now();
  wasmCpuMs = 0;
  // The engine stamps its timeline (first emit, coarse coverage, completion) on this clock.
  wasm.rg_set_clock_ms?.(handle, t0);

  let qid = 0;
  if (isRgb) {
    const irPtrs = [0, 0, 0];
    try {
      for (let c = 0; c < 3; c++) {
        irPtrs[c] = wasm.rg_alloc(rgbIrBytes[c].byteLength);
        if (!irPtrs[c]) {
          throw Error("WASM RGB IR allocation failed");
        }
        new Uint8Array(memory.buffer, irPtrs[c], rgbIrBytes[c].byteLength).set(rgbIrBytes[c]);
      }
      new Uint32Array(memory.buffer, srcIdsPtr, bindings.length).set(bindings);
      if (nativeMode) {
        const have = native.have();
        const size = have.length * 4;
        const ptr = wasm.rg_alloc(size);
        try {
          if (size && !ptr) throw Error("Failed to allocate native resident list");
          if (size) new Uint32Array(memory.buffer, ptr, have.length).set(have);
          qid = wasm.rg_submit_native_3857_rgb(
            handle,
            srcIdsPtr,
            srcIds.length,
            ...bounds,
            width,
            height,
            irPtrs[0],
            rgbIrBytes[0].byteLength,
            irPtrs[1],
            rgbIrBytes[1].byteLength,
            irPtrs[2],
            rgbIrBytes[2].byteLength,
            vmin,
            vmax,
            gamma,
            ptr,
            have.length / 3,
          );
        } finally {
          wasm.rg_free(ptr, size);
        }
      } else {
        qid = wasm.rg_submit_viewport_3857_rgb(
          handle,
          srcIdsPtr,
          srcIds.length,
          bounds[0],
          bounds[1],
          bounds[2],
          bounds[3],
          width,
          height,
          resample,
          irPtrs[0],
          rgbIrBytes[0].byteLength,
          irPtrs[1],
          rgbIrBytes[1].byteLength,
          irPtrs[2],
          rgbIrBytes[2].byteLength,
          vmin,
          vmax,
          gamma,
        );
      }
    } finally {
      for (let c = 0; c < 3; c++) {
        if (irPtrs[c]) wasm.rg_free(irPtrs[c], rgbIrBytes[c].byteLength);
      }
    }
  } else {
    const irPtr = wasm.rg_alloc(irBytes.byteLength);
    if (!irPtr) {
      throw Error("WASM IR allocation failed");
    }
    new Uint8Array(memory.buffer, irPtr, irBytes.byteLength).set(irBytes);

    let effectiveRampKind = rampKind;
    if (!nativeMode && msg.paletteBytes !== null && msg.paletteBytes !== undefined) {
      if (!(msg.paletteBytes instanceof Uint8Array) || msg.paletteBytes.byteLength !== 1024) {
        throw Error("Custom paletteBytes must be a 1024-byte Uint8Array");
      }
      const pPtr = wasm.rg_alloc(1024);
      if (!pPtr) throw Error("Failed to allocate custom palette buffer");
      try {
        new Uint8Array(memory.buffer, pPtr, 1024).set(msg.paletteBytes);
        if (wasm.rg_set_custom_palette(handle, pPtr, 1024) !== 1024) {
          throw Error("Failed to upload custom palette");
        }
      } finally {
        wasm.rg_free(pPtr, 1024);
      }
      effectiveRampKind = 6;
    }
    const effectiveResample = (msg.discrete || effectiveRampKind === 4 || effectiveRampKind === 5 || effectiveRampKind === 6)
      ? 0 : resample;

    try {
      if (mosaic) {
        const have = native.have(true);
        // have() encoded the requested filter for planning. Keep sampling with
        // nearest until every donor in the replacement manifest is ready.
        if (filterUpgrade) native.bilinear = false;
        wasm.rg_set_native_histogram(handle, vmin, vmax, 32);
        qid = withWasmArray(Uint32Array, bindings, (bindingPtr) =>
          withWasmArray(Uint32Array, mosaic.counts, (countPtr) =>
            withWasmArray(Float64Array, mosaic.envelopes, (envelopePtr) =>
              withWasmArray(Uint32Array, have, (havePtr) => wasm.rg_submit_native_mosaic_3857(
                handle, bindingPtr, srcIds.length, countPtr, mosaic.counts.length, envelopePtr,
                ...bounds, width, height, irPtr, irBytes.byteLength, havePtr, have.length / 4)))));
      } else if (nativeMode) {
        new Uint32Array(memory.buffer, srcIdsPtr, bindings.length).set(bindings);
        const have = native.have();
        const size = have.length * 4;
        const ptr = wasm.rg_alloc(size);
        try {
          if (size && !ptr) throw Error("Failed to allocate native resident list");
          if (size) new Uint32Array(memory.buffer, ptr, have.length).set(have);
          wasm.rg_set_native_histogram(handle, vmin, vmax, 32);
          qid = wasm.rg_submit_native_3857(handle, srcIdsPtr, srcIds.length, ...bounds, width, height,
            irPtr, irBytes.byteLength, ptr, have.length / 3);
        } finally {
          wasm.rg_free(ptr, size);
        }
      } else if (isMap) {
        const bandsPtr = msg.inputs ? srcIdsPtr + 4 * srcIds.length : 0;
        if (bandsPtr) new Uint32Array(memory.buffer, bandsPtr, srcIds.length).set(msg.inputs.map(i => i.band ?? 0));
        qid = wasm.rg_submit_viewport_3857_with_bands(
          handle,
          srcIdsPtr,
          srcIds.length,
          bounds[0],
          bounds[1],
          bounds[2],
          bounds[3],
          width,
          height,
          effectiveResample,
          vmin,
          vmax,
          effectiveRampKind,
          irPtr,
          irBytes.byteLength,
          bandsPtr,
        );
      } else if (type === "xyzTile") {
        qid = wasm.rg_submit_xyz_tile(
          handle,
          srcIdsPtr,
          srcIds.length,
          z,
          tx,
          ty,
          tmsFlip,
          width,
          effectiveResample,
          vmin,
          vmax,
          effectiveRampKind,
          irPtr,
          irBytes.byteLength,
        );
      } else {
        qid = wasm.rg_submit_ir(
          handle,
          srcIdsPtr,
          srcIds.length,
          ifd,
          x0,
          y0,
          x0 + width,
          y0 + height,
          vmin,
          vmax,
          rampKind,
          irPtr,
          irBytes.byteLength,
        );
      }
    } finally {
      wasm.rg_free(irPtr, irBytes.byteLength);
    }
  }

  if (qid === 0) {
    const ep = wasm.rg_last_error_ptr(handle);
    const el = wasm.rg_last_error_len(handle);
    const message = new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el));
    throw Error(message);
  }

  let firstEmitMs = null;
  let totalBytesIn = 0;
  let httpGets = 0;
  let fragsEmitted = 0;
  const fetchedUrls = new Set();
  let lastProgressPost = 0;
  let done = false;

  let viewSeen = false, stripBytes = 0, pumpQueued = false;
  // This run's mosaic plan: its manifest's draw flags land here (readDrawFlags).
  const runPlan = pendingPlan;
  // Upload backpressure: closed when a frame's upload budget is spent, opened
  // by the next display frame or, if frames stall, by the watchdog.
  const gate = new PaceGate({
    watchdogMs: msg.paceWatchdogMs ?? DEFAULT_WATCHDOG_MS,
    onWatchdog() {
      if (runId !== activeRunId) return;
      // A throttled frame clock must not hold this frame's upload budget forever.
      uploadMs = frameUploads = 0;
      if (testHooks) self.postMessage({ type: "paceWatchdog" });
      pump();
    },
  });
  function releaseGate() {
    gate.open("retire");
  }
  function gateUploads() {
    gate.close();
    requestDraw();
  }
  // Resume pumping on the next macrotask (deduplicated).
  function queuePump() {
    if (pumpQueued) return;
    pumpQueued = true;
    slice.turn().then(() => {
      pumpQueued = false;
      if (testHooks) self.postMessage({ type: "sliceYield", maxTurnMs: slice.maxTurnMs });
      pump();
    });
  }
  const waitForSlice = async () => {
    // Re-check both after every wake: a sibling reader resumed first may have
    // closed the gate or spent the slice again.
    while (runId === activeRunId) {
      if (gate.closed) await gate.wait();
      else if (slice.exhausted) await slice.turn();
      else break;
    }
    if (slowMo === "step" && viewSeen && runId === activeRunId) {
      if (stepCredit) stepCredit--;
      else await new Promise((resolve) => stepWaiters.push(resolve));
    }
  };

  // Advance the incremental manifest installation within the slice. Manifest
  // geometry is GL buffer work: charged to the slice and to this frame's
  // upload budget, like strips. Returns true once installed.
  // The renderer skipped these coarse tiles of the mosaic manifest it is
  // installing (MAX_TEXTURE_SIZE or GPU budget). It reports them before its
  // first yield, so the engine hears of them before it is polled again and
  // before the manifest's overlap DAG can let an undrawn tile witness
  // coverage: lower coarse tiles waiting on one are fetched, not cancelled.
  // An empty report is the acknowledgment that enables coarse witnesses at
  // all (ptr 0, count 0); an engine without the export never gets one.
  function reportDroppedTiles(ids) {
    if (!wasm.rg_mosaic_drop_coarse_tiles) return;
    const accepted = withWasmArray(Uint32Array, ids,
      ptr => wasm.rg_mosaic_drop_coarse_tiles?.(handle, qid, ptr, ids.length));
    if (!accepted) throw Error("The engine rejected the manifest's dropped coarse tiles");
  }

  function installManifest() {
    while (manifestJob) {
      const start = performance.now();
      let step;
      try {
        step = manifestJob.next();
      } catch (error) {
        manifestJob = null; // a failed generator is closed; the pump reports the error
        throw error;
      } finally {
        const ms = performance.now() - start;
        uploadMs += ms;
        slice.charge(ms);
      }
      if (step.done) {
        manifestJob = null;
        const frontiers = [];
        for (let id = 0; id < native.visible.length; id++) {
          const t = native.visible[id];
          if (!t?.genRows || (t.complete && !t.values)) continue;
          frontiers.push(id, t.genRows);
          // The final row of an unvalidated block retains its decoder dependency.
          if (!t.complete) native.retainedRows += Math.min(t.genRows, t.h - 1);
        }
        if (frontiers.length && !withWasmArray(Uint32Array, frontiers,
          ptr => wasm.rg_native_row_frontiers(handle, qid, ptr, frontiers.length / 2))) {
          throw Error("Invalid native manifest row frontiers");
        }
        // A manifest that leaves no room for its coverage floor replans smaller.
        if (pendingPlan && floorBytes() > drawableBudget()) {
          throw new NativeBudgetError("Mosaic tiles leave no room for the minimum drawable");
        }
        displayedPlan = pendingPlan;
        recordViewPlan();
        sizeNative();
        // The browser may allocate a smaller drawing buffer than requested;
        // then no resize can reach the floor these tiles need right now.
        const short = (v, n) => typeof v === "number" && v < n;
        if (displayedPlan && !meetsFloor() &&
            (short(gl.drawingBufferWidth, canvas.width) || short(gl.drawingBufferHeight, canvas.height))) {
          throw Error("The drawing buffer is smaller than the mosaic's minimum drawable");
        }
        // A restyle may have arrived before this nearest plan published its
        // footprint. Only now can the planner tell us whether it omitted a donor.
        // The installed tiles hold their floor (displayedPlan) before the
        // refresh replaces this run.
        if (mosaic && refreshMosaicFilter()) return false;
        labelsDue = 0;
        requestDraw();
        self.postMessage({ type: "nativeView", viewportId: msg.viewportId, rowStreaming: native.rowStreaming, proof: liveCounters() });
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
    if (gate.closed) return;
    if (epoch !== generation || runId !== activeRunId || done) return;
    // No poll may run (and no strip may upload) until the manifest is installed.
    if (manifestJob && !installManifest()) {
      dispatchOnly();
      return;
    }
    if (nativeMode && uploadBudgetSpent(slowMo === "paced")) {
      gateUploads();
      return;
    }
    let dirty = false;
    while (true) {
      // Frame-slice scheduler: engine decoding plus GL uploads in this turn
      // are charged to `slice`. Once it is spent, poll with a zero CPU budget:
      // the engine still hands out queued Fetch/Cancel actions (so requests
      // are never delayed) but defers decoding, which resumes on the next
      // macrotask. Camera messages and rAF run in between.
      const spent = slice.exhausted;
      const pollStart = performance.now();
      wasm.rg_set_clock_ms?.(handle, performance.now());
      const code = wasm.rg_poll(handle, spent ? 0n : 1_000_000n);
      const pollMs = performance.now() - pollStart;
      wasmCpuMs += pollMs;
      slice.charge(pollMs);
      // A finished overlap DAG with only exact edges releases the floor the
      // published manifest conservatively held while it was being built.
      if (viewSeen && runPlan?.needsDrawFloor && readDrawFlags(runPlan)) requestDraw();
      if (code === 0) {
        // A zero-budget Idle may hide ready work or completion.
        if (spent) {
          if (dirty) presentFrame(!isMap);
          dirty = false;
          queuePump();
        }
        break;
      } else if (code === 1) {
        issueFetch();
      } else if (code === 2) {
        const token = wasm.rg_last_emit_rect(handle, rectPtr);
        const r = new Uint32Array(memory.buffer, rectPtr, 4);
        const [x, y, w, h] = [r[0], r[1], r[2], r[3]];
        const ptr = wasm.rg_last_emit_ptr(handle);
        const len = wasm.rg_last_emit_len(handle);
        try { slice.measure(() => uploadFragment(x, y, w, h, ptr, len)); }
        finally { wasm.rg_release_frag(handle, token); }
        dirty = true;

        fragsEmitted++;
        const now = performance.now();
        if (firstEmitMs === null) {
          firstEmitMs = now - t0;
        }
        if (now - lastProgressPost > 30) {
          lastProgressPost = now;
          presentFrame(!isMap);
          dirty = false;
          self.postMessage({
            proof:liveCounters(),
            type: "progress",
            viewportId: msg.viewportId,
            elapsedMs: now - t0,
            firstEmitMs,
            bytesIn: totalBytesIn,
            httpGets,
            fragsEmitted,
            arenaUsed: wasm.rg_arena_used(handle),
            arenaPeak: wasm.rg_arena_peak(handle),
          });
        }
      } else if (code === 6) {
        viewSeen = true;
        const ptr = wasm.rg_native_view_ptr(handle), len = wasm.rg_native_view_len(handle);
        // Own the bytes: installation may span turns while readers ingest
        // (which can grow and detach WASM memory).
        const bytes = new Uint8Array(memory.buffer, ptr, len).slice();
        // The published manifest says whether it relies on padded proofs.
        // Read it before charging the replacement's floor below.
        if (runPlan) readDrawFlags(runPlan);
        // The replacement takes over from the outgoing tiles here: only its
        // own floor is charged. If installing fails, the pump clears the
        // outgoing tiles too, so they are never drawn without their floor.
        // The outgoing tiles may stay on screen as fallback until the
        // replacement settles; they keep their own floor (viewPlans).
        if (pendingPlan) displayedPlan = null;
        // Charge the growth to the coverage floor, so the manifest evicts
        // offscreen tiles for it rather than shrinking the drawable below it.
        const reserve = pendingPlan ? Math.max(0, floorBytes() - bufferBytes) : 0;
        manifestJob = native.manifestSteps(bytes, deficit => {
          const before = bufferBytes;
          sizeNative(before - deficit);
          return before - bufferBytes;
        }, reserve, reportDroppedTiles);
        if (!installManifest()) {
          dispatchOnly();
          break;
        }
      } else if (code === 8) {
        slice.measure(() => {
          if (!wasm.rg_resident_analytics_request(handle, rectPtr)) throw Error("Missing resident analytics request");
          const [id, y, rows, w] = new Uint32Array(memory.buffer, rectPtr, 4);
          const tile = native.visible[id];
          if (!tile?.complete || !tile.values || tile.w !== w || y + rows > tile.h) {
            throw Error("Resident analytics differ from committed texture");
          }
          const words = tile.values.subarray(y * w, (y + rows) * w);
          const supply = ptr => wasm.rg_supply_resident_analytics(handle, qid, id, y, ptr, words.length);
          // Network ingest and polling run synchronously between event loop turns.
          // Use the existing slab, with a temporary buffer only for a very wide row.
          let accepted;
          if (words.byteLength <= INGEST_SLAB_BYTES) {
            new Uint32Array(memory.buffer, ingestPtr, words.length).set(words);
            accepted = supply(ingestPtr);
          } else {
            accepted = withWasmArray(Uint32Array, words, supply);
          }
          if (!accepted) throw Error("Stale resident analytics strip");
        });
      } else if (code === 7) {
        const token = wasm.rg_last_native_strip(handle, rectPtr);
        try {
          const desc = new Uint32Array(memory.buffer, rectPtr, 10);
          if (desc[0] !== qid) throw Error("Strip belongs to a different query");
          const len = wasm.rg_last_emit_len(handle);
          const format = desc[9];
          const ptr = wasm.rg_last_emit_ptr(handle);
          const pixels = format === 0
            ? new Uint8Array(memory.buffer, ptr, len)
            : new Uint32Array(memory.buffer, ptr, len / 4);
          const start = performance.now();
          const frontier = native.visible[desc[1]]?.genRows ?? 0;
          const uploaded = native.upload(desc, pixels);
          const work = performance.now() - start;
          slice.charge(work);
          if (!uploaded) continue;
          stripMs += 0.25 * (work - stripMs);
          uploadMs += work;
          frameUploads++;
          if (testHooks) {
            const error = gl.getError();
            if (error !== gl.NO_ERROR) throw Error(`Native strip upload GL error 0x${error.toString(16)}`);
          }
          totals.stripUploads++;
          const rows = native.visible[desc[1]].genRows - frontier;
          totals.rows += rows;
          stripBytes += rows * desc[7] * 4;
        } finally {
          wasm.rg_release_frag(handle, token);
        }
        fragsEmitted++;
        const now = performance.now();
        firstEmitMs ??= now - t0;
        requestDraw();
        if (now - lastProgressPost > 50 || fragsEmitted === 1) {
          lastProgressPost = now;
          self.postMessage({
            type: "progress",
            viewportId: msg.viewportId,
            firstEmitMs,
            elapsedMs: now - t0,
            bytesIn: totalBytesIn,
            fragsEmitted,
            httpGets,
            arenaPeak: wasm.rg_arena_peak(handle),
            proof: liveCounters(),
            stripBytes,
          });
        }
        if (uploadBudgetSpent(slowMo === "paced")) {
          gateUploads();
          break;
        }
      } else if (code === 3) {
        done = true;
        currentRun = null;
        for (const wake of stepWaiters.splice(0)) wake();
        if (nativeMode) {
          // Settled: commit and reserve the pan cache ring once at the actual drawable size.
          native.commit(canvas.width, canvas.height);
          if (waitingForFilterDonors) {
            waitingForFilterDonors = false;
            updateStyle(lastQuery);
          }
          requestDraw();
        } else if (isMap && gl && backBounds) {
          // Swap first, clear mask, then present with active curBounds so nothing ever snaps back!
          const tmp = frontTex;
          frontTex = backTex;
          backTex = tmp;
          frontBounds = backBounds;
          backBounds = null;
          clearTex(backMaskTex);
          presentFrame(false);
        } else {
          presentFrame(true);
        }
        const elapsedMs = performance.now() - t0;
        wasm.rg_last_stats(handle, statsPtr);
        const sv = new DataView(memory.buffer, statsPtr, 64);
        const stats = {
          bytesMeta: Number(sv.getBigUint64(0, true)),
          bytesBlocks: Number(sv.getBigUint64(8, true)),
          totalPlannedBytes: Number(sv.getBigUint64(16, true)),
          firstEmitBlockBytes: Number(sv.getBigUint64(24, true)),
          unitsEmitted: Number(sv.getBigUint64(32, true)),
          blocksFetched: Number(sv.getBigUint64(40, true)),
          httpBlockFetches: Number(sv.getBigUint64(48, true)),
          peakArenaBytes: Number(sv.getBigUint64(56, true)),
          resolvedIfd: wasm.rg_last_resolved_ifd(handle),
          residentCoveredTilesSkipped: wasm.rg_resident_tiles_skipped(handle),
          residentHiddenTiles: wasm.rg_resident_hidden_tiles(handle),
        };
        // Row-horizon early stop: blocks settled short of their height, rows never
        // inflated, and HTTP ranges cancelled once every block they carried was done.
        if (wasm.rg_last_early_stop?.(handle, statsPtr)) {
          const es = new BigUint64Array(memory.buffer, statsPtr, 6);
          stats.earlyStopBlocks = Number(es[0]);
          stats.rowsSaved = Number(es[1]);
          stats.rowsDecoded = Number(es[2]);
          stats.fetchesCancelled = Number(es[3]);
          stats.bytesCancelled = Number(es[4]);
          stats.partialRefetches = Number(es[5]);
        }
        if (wasm.rg_last_timeline?.(handle, statsPtr)) {
          const [first, coarse, complete] = new Float64Array(memory.buffer, statsPtr, 3);
          const ms = (v) => (Number.isNaN(v) ? null : v);
          stats.timeline = { firstEmitMs: ms(first), coarseCoverageMs: ms(coarse), completeMs: ms(complete) };
        }
        const nbins = wasm.rg_last_histogram(handle, histPtr, 64);
        const histogram = Array.from(new Uint32Array(memory.buffer, histPtr, nbins));
        const sketch = nativeMode ? readSketch(msg) : null;
        sketchReady = !!sketch;
        self.postMessage({
          type: "done", sketch, rampColors, viewportId: msg.viewportId, proof:liveCounters(),stripBytes,
          elapsedMs,
          firstEmitMs,
          totalBytesIn,
          httpGets,
          fetchedUrls: [...fetchedUrls],
          fragsEmitted,
          stats,
          histogram,
        });
        break;
      } else if (code === 4) {
        // More CPU work (a planning step or decoding) is ready. Keep going
        // while this turn's slice has room; otherwise resume next turn.
        if (!slice.exhausted) continue;
        if (dirty) presentFrame(!isMap);
        dirty = false;
        queuePump();
        break;
      } else if (code === 5) {
        cancelFetch();
      } else {
        failRun(code);
        break;
      }
    }
    if (dirty && !done) {
      presentFrame(!isMap);
    }
  };

  function issueFetch() {
    wasm.rg_last_fetch_info(handle, fetchInfoPtr);
    const dv = new DataView(memory.buffer, fetchInfoPtr, 32);
    const fetchId = dv.getBigUint64(0, true);
    const sourceId = Number(dv.getBigUint64(8, true));
    const offset = dv.getBigUint64(16, true);
    const len = dv.getBigUint64(24, true);
    httpGets++;
    totals.httpGets++;
    fetchedUrls.add(sourceIdToUrl.get(sourceId));
    void startFetch(fetchId, sourceId, offset, len, cold, slowMo === "off" && !(throttleMbps > 0));
  }

  function cancelFetch() {
    wasm.rg_last_fetch_info(handle, fetchInfoPtr);
    const fid = new DataView(memory.buffer, fetchInfoPtr, 8).getBigUint64(0, true);
    const ctrl = activeControllers.get(fid);
    if (ctrl) {
      ctrl.abort();
      activeControllers.delete(fid);
    }
  }

  function failRun(code) {
    done = true;
    abortActive();
    const ep = wasm.rg_last_error_ptr(handle);
    const el = wasm.rg_last_error_len(handle);
    const message = el > 0
      ? new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el))
      : "Engine returned failure state";
    if (nativeMode && (code === -2 || message.includes("no common IFD fits the native GPU budget"))) {
      fallback(msg, message, liveCamera());
      return;
    }
    if (viewSeen) { clearMosaic(); requestDraw(); }
    self.postMessage({ type: "error", message });
  }

  // While a manifest installs across turns, keep the network busy: zero-budget
  // polls only hand out Fetch/Cancel (and failures), never strips or decoding.
  function dispatchOnly() {
    while (runId === activeRunId && !done) {
      const start = performance.now();
      const code = wasm.rg_poll(handle, 0n);
      slice.charge(performance.now() - start);
      if (code === 1) issueFetch();
      else if (code === 5) cancelFetch();
      else if (code < 0) failRun(code);
      else break;
    }
  }

  const pump = () => {
    try {
      pumpOnce();
    } catch (err) {
      done = true;
      const plan = pendingPlan;
      abortActive();
      if (err instanceof NativeBudgetError) {
        // Whatever the failed install left resident is not drawn below the
        // floor: neither the outgoing manifest nor a partial replacement.
        if (viewSeen && plan) clearMosaic();
        if (!msg.planBudget) {
          // A mosaic retry is charged only its own floor: installing shrinks
          // the drawable to it (displayedPlan is null by then), and never the
          // outgoing manifest's floor. The retry's manifest may rely on padded
          // proofs even if this one did not: reserve the floor regardless.
          pendingPlan = plan && { ...plan, needsDrawFloor: true };
          const drawable = plan ? floorBytes() : bufferBytes;
          pendingPlan = null;
          return runQuery({ ...msg, planBudget: Math.max(1, byteCap - 1024 - drawable) },
            { camera: liveCamera(), filterUpgrade });
        }
        return fallback(msg, err.message, liveCamera());
      }
      if (viewSeen) {
        clearMosaic();
        requestDraw();
      }
      self.postMessage({ type: "error", message: err.message });
    }
  };


  const bytesPerMs = throttleMbps > 0 ? throttleMbps * 125 : 0;
  currentRun = {
    pump,
    measureNetwork: slowMo === "off" && !(throttleMbps > 0),
    waitForSlice, releaseGate, gate,
    onFrame() {
      if (gate.open("frame")) pump();
    },
    onBytes(n) { totalBytesIn += n; },
    get bytesPerMs() { return viewSeen ? bytesPerMs : 0; },
    get maxSlice() {
      if (slowMo === "step" && viewSeen) return 1024;
      if (!this.bytesPerMs) return INGEST_SLAB_BYTES;
      const minSlice = throttleMbps <= 0.25 ? 1024 : 4096;
      return Math.min(INGEST_SLAB_BYTES, Math.max(minSlice, Math.floor(bytesPerMs * 16)));
    },
  };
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
// deadline aborts the request and fails it through rg_fetch_fail with the cause.
async function startFetch(fetchId, sourceId, offset, len, noStore, measureNetwork) {
  const url = sourceIdToUrl.get(sourceId);
  const epoch = generation, ctrl = new AbortController();
  const { headerMs, idleMs } = fetchTimeouts;
  let timedOut = null;
  const expire = (error) => { timedOut = error; ctrl.abort(error); };
  const stale = () => epoch !== generation || (ctrl.signal.aborted && !timedOut);
  // Transport-level cause of this fetch's failure, handed to the engine with it
  // (per fetch, so concurrent failures on different scenes never clobber each other).
  let cause = "";
  activeControllers.get(fetchId)?.abort();
  activeControllers.set(fetchId, ctrl);
  let ticket;
  let measure = measureNetwork;
  try {
    const href = new URL(url, self.location.href);
    href.hash = "";
    const started = performance.now();
    const pending = fetch(href, {
      headers: { Range: `bytes=${offset}-${offset + len - 1n}` },
      cache: noStore ? "no-store" : "default",
      signal: ctrl.signal,
    });
    ticket = timings.track(href.href, started, performance.now());
    const resp = await deadline(pending, headerMs, "headers", href.href, expire);
    if (ctrl.signal.aborted) return;
    const headersAt = performance.now();
    ctrl.receivedHeaders = true;
    observeProto(url, latestEntry(href.href));
    configureTransport(url, sourceId, fetchId);
    const crStart = parseContentRangeStart(resp.headers.get("Content-Range"));
    if (wasm.rg_response_begin(handle, fetchId, resp.status, crStart !== null ? 1 : 0, crStart ?? 0n) !== 0) {
      cause = resp.status === 200
        ? "HTTP 200: the server ignored the Range header"
        : resp.status !== 206 ? `HTTP ${resp.status} ${resp.statusText}`.trim() : lastErrorText() || "Range response rejected";
      throw Error("Range response rejected");
    }

    currentRun?.pump(); // Headers can release sibling ranges while the first body streams.
    const reader = resp.body.getReader();
    while (!stale()) {
      // The idle deadline covers only this network wait.
      const { value, done } = await deadline(reader.read(), idleMs, "body", href.href, expire);
      if (stale()) return;
      if (done) break;

      let pos = 0;
      while (pos < value.byteLength) {
        if (stale()) return;
        const available = Math.min(INGEST_SLAB_BYTES, value.byteLength - pos);
        const owned = wasm.rg_foreground_bytes(handle, fetchId, available);
        const run = owned ? currentRun : null;
        if (run && !run.measureNetwork) measure = false;
        if (run) {
          await run.waitForSlice();
          if (stale()) return;
          if (currentRun !== run) continue;
        } else {
          // Background (retained) bytes decode too: keep them inside frame slices.
          while (slice.exhausted) await slice.turn();
          if (stale()) return;
        }
        const n = run ? Math.min(owned, run.maxSlice) : available;
        new Uint8Array(memory.buffer, ingestPtr, n).set(value.subarray(pos, pos + n));
        const ingestStart = performance.now();
        wasm.rg_set_clock_ms?.(handle, ingestStart);
        const ok = wasm.rg_ingest_bytes(handle, fetchId, ingestPtr, n);
        const ingestMs = performance.now() - ingestStart;
        wasmCpuMs += ingestMs;
        slice.charge(ingestMs);
        if (ok !== 0) { cause = "range decode failed: " + (lastErrorText() || "invalid block data"); throw Error(cause); }
        pos += n;
        run?.onBytes(n);
        currentRun?.pump();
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
    if (observeProto(url, entry ?? latestEntry(href.href))) configureTransport(url, sourceId);
    const sample = measure && networkSample(entry, href.origin === self.location.origin,
      started, headersAt, performance.now(), noStore);
    if (sample && sample.rtt > 0 && sample.end > sample.start) {
      wasm.rg_observe_fetch(handle, fetchId, sample.rtt, BigInt(sample.start), BigInt(sample.end));
    }
    wasm.rg_fetch_end(handle, fetchId, 1);
    currentRun?.pump();
  } catch (err) {
    if (stale()) return;
    // fetch() rejects with a bare TypeError on DNS, TLS and CORS failures.
    const timeout = timedOut ?? (err instanceof FetchTimeoutError ? err : null);
    if (timeout) cause = timeout.message;
    // fetch() rejects with a bare TypeError on DNS, TLS and CORS failures.
    else if (err?.name === "TypeError") cause = `network or CORS error: ${err.message}`;
    else cause ||= err?.message ?? String(err);
    ctrl.abort();
    failFetch(fetchId, `${url}: ${cause}`);
    currentRun?.pump();
  } finally {
    if (ticket) timings.release(ticket);
    // A replacement engine may already have issued this numeric ID again.
    if (activeControllers.get(fetchId) === ctrl) activeControllers.delete(fetchId);
  }
}
