// Rastergeist raw-WASM Web Worker host (zero wasm-bindgen, zero frameworks).
// Supports both aligned queries (`run`) and continuous Web Mercator EPSG:3857 slippy-map
// queries (`viewport3857` / `xyzTile`) with dual-texture WebGL2 compositing (no blank flashes
// on pan/zoom, instant 60fps camera transforms while new patches stream in!).

import { NativeRenderer } from "./gl_native.js";
import { networkSample, timingTracker } from "./fetch_timing.mjs";
import { createTexture, GpuAllocationError, linkProgram, GpuLedger, PAN_TELEMETRY_IDLE, RENDERER_BYTES } from "./gl_native.js";
import { RelayForwarder } from "./relay.js";
import {
  DEFAULT_HEADER_TIMEOUT_MS, DEFAULT_IDLE_TIMEOUT_MS, DEFAULT_SLICE_MS, DEFAULT_WATCHDOG_MS,
  FetchTimeoutError, FrameSlice, PaceGate, deadline,
} from "./scheduler.js";
import { SCALES, TAP_LEVELS, initialQuality, reduceQuality } from "./quality.js";
import { FrameClock } from "./frame_clock.js";
import { Patches } from "./patches.js";
import { Abi, AbiError, MOSAIC_COARSE_PREVIEW, MOSAIC_NEEDS_DRAW_FLOOR } from "./abi.js";
import { cameraIntersects } from "../geo/mercator.js";


const timings = timingTracker(performance);
const INGEST_SLAB_BYTES = 65536;
// Input-count limits come from the engine (`Cmd::Limits`, rg-session `limits`): the worker
// keeps no copy, so it can never disagree with what the engine accepts.
let limits = null;
const NATIVE_TYPES = ["nativeTiles3857", "nativeMosaic3857"];

// Normalize `scenes` (bottom first): each is { url, band?, revision?, bounds3857? } or
// { inputs: [{ url, band?, revision? }], bounds3857? }. Scalar expressions only.
function mosaicScenes(msg) {
  const scenes = msg.scenes;
  if (!Array.isArray(scenes) || !scenes.length || scenes.length > limits.maxScenes) {
    throw Error(`nativeMosaic3857 needs 1..${limits.maxScenes} scenes`);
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
  if (inputs.length > limits.maxMosaicInputs) throw Error(`Too many mosaic inputs (${inputs.length} > ${limits.maxMosaicInputs})`);
  if (counts.some((n) => n > limits.maxInputsPerScene)) throw Error(`A mosaic scene has more than ${limits.maxInputsPerScene} inputs`);
  return { inputs, counts, envelopes };
}

let wasm = null;
let memory = null;
let abi = null; // typed rg_command / rg_poll wrapper; `abi.handle` is the live engine
let ingestPtr = 0;

// Source ids come from the engine's registry (URL + revision -> SourceId).
const resolveSource = (url, revision) => abi.resolveSource(url, revision);

// Dual-texture WebGL2 compositor (patches.js holds its layers and textures).
let canvas = null;
let gl = null;
let glProg = null;
let uFrontXfLoc = null;
let uBackXfLoc = null;
let uHasFrontLoc = null;
let uBackOnlyLoc = null;

let curBounds = null;   // active camera [minX, minY, maxX, maxY]
let ctx2d = null;

// Run lifecycle. Exactly one `Run` is current; its terminal states are entered only on the
// session's terminal events: Done / Failed from `PollRecord`s, Superseded / Cancelled from the
// `Event::Terminal` a command returns (`abi.onTerminal`). Nothing else decides a run has ended.
//   Idle | Planning | Installing { job } | Streaming | Done { sketch } | Failed
//   | Superseded | Cancelled, with kind "render" | "probe" and the engine's qid.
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
    this.manifests = manifests; // false: no Manifest v3 precedes streaming
    this.retiring = false; // host side already ended it; the engine's terminal event is pending
    this.job = null;       // Installing: incremental manifest installation
    this.gate = null;      // PaceGate once attached (render runs)
    this.sketch = null;    // Done: the query's sketch summary, if any
    this.view = null;      // qid of the NativeView once seen
    this.message = "";     // Failed: the engine's message
    this.steps = { credit: 0, waiters: [] }; // slowMo "step" pacing credits
    this.turn = null;      // a pending next-turn pump
    this.onEnd = null;     // called once with the terminal state
    this.plan = null;      // a mosaic run's MosaicPlan; floors the drawable while live
  }
  get live() { return this.state === "planning" || this.state === "installing" || this.state === "streaming"; }
  /** Live and not being retired: the only state in which a pump or slice wait may proceed. */
  get active() { return this.live && !this.retiring; }
  get gated() { return Boolean(this.gate?.closed); }
  get viewed() { return this.view !== null; }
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
      this.gate?.open("retire");
      this.steps.credit = 0;
      for (const wake of this.steps.waiters.splice(0)) wake();
      this.onEnd?.(state);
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
// What a replay (visibility, context restore, relay resync, filter refresh, planner fallback)
// re-submits: an immutable `{ msg, epoch }`. `epoch` numbers the host's submit (a replay or a
// restyle keeps it); every change of `msg` (a restyle, a fallback's patch query) makes a new
// token, so a stale async continuation compares epochs and can never act on a newer submit.
let replayToken = null;
let submitEpoch = 0;
function amendReplay(patch) {
  if (replayToken) replayToken = Object.freeze({ msg: { ...replayToken.msg, ...patch }, epoch: replayToken.epoch });
}
// Run `fn` on a later macrotask: never start a run (and its synchronous first pump) inside the
// pump of the run it replaces.
const macrotask = (fn) => setTimeout(fn, 0);
let submittedQid = 0; // engine QueryId of the latest accepted render submission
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
  if (surface.name === "active" && next.name !== "active") generation++;
  surface = next;
}
function hiddenOver(under) {
  // `replay` stays the single record of what to replay: a submit or cancel while hidden updates it.
  return { name: "hidden", under, get resumeQuery() { return replayToken?.msg ?? null; } };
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
let testHooks = false;
// ---- Paged native (Manifest v4) ---------------------------------------------------------
// The `pagedNative` init option asks for single views on the GPU page pool. It takes effect
// only where the capability probe verified the pool (`capabilities.pagedNative`); elsewhere
// the per-tile path keeps running. `true`, or `{ pageSize, maxArrayTextureLayers,
// maxTextureSize }` to force the page side (a power of two, 8..256) or to lower the device
// limits the ledger shapes the pool's atlas for (tests and diagnostics).
let pagedOption = null;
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

// ---- Mosaic coverage floor --------------------------------------------------------------
// Mosaic coverage proofs pad by one planned camera pixel. With the >= 4 subpixel bits
// OpenGL ES 3.0 guarantees, vertex snapping stays within half a planned pixel only while
// each drawable pixel spans at most MOSAIC_MIN_DRAW_FRACTION planned pixels. Neither the
// budget nor the quality governor may shrink the drawable below that while a manifest that
// relies on such a proof is displayed, or is about to be (the live run's plan). Exact-only
// proofs (identical registration, bit-identical meshes) need no floor: the engine says which
// through `Abi.mosaicDrawFlags()` once the manifest is published.
// The fraction is the engine's (`limits.mosaicMinDrawFraction`, rg_mosaic::MOSAIC_MIN_DRAW_FRACTION).
// What one mosaic run submitted to the engine. Until its manifest says otherwise, a plan is
// assumed to rely on padded proofs, and its coarse level is not trusted to preview it.
class MosaicPlan {
  constructor(bounds, width, height, filter = "exact") {
    this.bounds = bounds;
    this.width = width;
    this.height = height;
    this.needsDrawFloor = true;
    this.coarsePreview = false;
    this.filter = filter;           // "exact" | "nearestPending" | "upgrading" (refreshMosaicFilter)
    this.filterRefresh = undefined; // the engine's verdict for this plan's manifest, once published
  }
  // Apply the engine's flags for this run's published manifest. Returns whether the floor changed.
  readFlags(qid) {
    const flags = abi.mosaicDrawFlags(qid);
    if (flags === null) return false; // not the latest query: another query's flags are never applied
    const needs = Boolean(flags & MOSAIC_NEEDS_DRAW_FLOOR);
    this.coarsePreview = Boolean(flags & MOSAIC_COARSE_PREVIEW);
    if (this.needsDrawFloor === needs) return false;
    this.needsDrawFloor = needs;
    return true;
  }
  // The drawable [width, height] this plan needs at the current camera: each drawable pixel may
  // span at most MOSAIC_MIN_DRAW_FRACTION planned pixels, so zooming out raises the floor and
  // zooming in lowers it.
  floor() {
    if (!this.needsDrawFloor || !curBounds) return [1, 1];
    return [0, 1].map(axis => {
      const span = (curBounds[axis + 2] - curBounds[axis]) / (this.bounds[axis + 2] - this.bounds[axis]);
      return Math.max(1, Math.ceil((axis ? this.height : this.width) * span / limits.mosaicMinDrawFraction));
    });
  }
}
// The mosaic the renderer paints, behind one controller. `plan` is the plan of the drawable
// mosaic tiles (null when none are). The renderer keeps a manifest's tiles resident after it
// settles or is replaced and may paint them again as fallback below a newer manifest, so `views`
// keeps each installed manifest's plan by renderer view serial (NativeRenderer.viewSerial, each
// tile's `view`) for as long as any tile of it stays resident.
//
// Two revisions tell what GPU inspection may answer from. `installedRevision` advances whenever
// the renderer's tile contents change (a manifest step, a strip, a commit, a drop). A frame
// publishes `presented(...)` after drawing: the installed revision it drew, with its camera and
// whether it painted at or above the coverage floor. The tiles' values are mutated in place, so
// no snapshot is retained: while the installed revision is ahead of the presented one, the
// screen shows older values than the tiles hold and GPU inspection has no answer (the engine's
// exact readout still does). `labelsPainted`: the last published labels were for painted tiles.
class Display {
  constructor() {
    this.plan = null;
    this.views = new Map();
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
  /** A manifest is about to replace the displayed plan (its tiles stay as fallback until it settles). */
  beginInstall() { this.plan = null; }
  /** A manifest finished installing and now paints: it brings its plan's floor. */
  installed(plan, view) {
    this.plan = plan;
    if (plan && view !== undefined) this.views.set(view, plan);
    this.touch();
  }
  /** Keep only the plans of views that are still resident. */
  prune(resident) {
    for (const view of this.views.keys()) if (!resident(view)) this.views.delete(view);
  }
  /** A frame was drawn at the installed revision. */
  presented({ painted, camera }) {
    this.shown = { revision: this.installedRevision, painted: Boolean(painted), camera: camera ? [...camera] : null };
  }
  /** The drawing buffer no longer shows a frame (cleared, resized). */
  unpaint() { this.shown = null; }
  /** Every tile is gone, and with it every plan's floor. */
  dropAll(reason) {
    this.plan = null;
    this.views.clear();
    this.shown = null;
    this.dropReason = reason;
    this.touch();
  }
}
const display = new Display();
// The live run's plan until it ends: its manifest is about to be displayed.
const pendingPlan = () => (current.live ? current.plan ?? null : null);
const ownsTiles = isLocal;
// The drawable to aim for: the displayed and pending plans' floors, within the viewport and
// the hardware's maximum drawing-buffer size.
function drawFloor() {
  const [a, b] = [display.plan?.floor() ?? [1, 1], pendingPlan()?.floor() ?? [1, 1]];
  const max = Number(capabilities?.maxTextureSize) || Infinity;
  return [Math.min(fullWidth, max, Math.max(a[0], b[0])), Math.min(fullHeight, max, Math.max(a[1], b[1]))];
}
// ---- Live fixed GPU bytes ---------------------------------------------------------------
// Rust's residency ledger charges every non-tile byte (LUT, drawable, pan ring, a mosaic's
// reserved coverage floor) against the cap, so it must hear of each change, not just a submit's.
// `nativeFloorBytes` is the coverage floor the current mosaic submit reserved at its planned
// camera (0 for a single view).
let nativeFloorBytes = 0, nativeConfigured = false;
let fixedHold = 0, reportedFixed = null;
function fixedGpuBytes() {
  const reserve = nativeFloorBytes ? Math.max(nativeFloorBytes, floorBytes()) : 0;
  return native.fixedGpuBytes() + Math.max(0, reserve - bufferBytes);
}
function syncFixedGpuBytes() {
  if (!nativeConfigured || !native || !abi?.handle || fixedHold) return;
  const bytes = fixedGpuBytes();
  if (bytes === reportedFixed) return;
  reportedFixed = bytes;
  abi.setNativeFixedGpuBytes(bytes);
}
// The engine's ledger commits Manifest v3 optimistically on delivery and keeps a rollback
// snapshot for `seq`; only an install failure notifies it so it undoes that delta.
function* installJob(job, seq) {
  let step;
  try {
    step = job.next();
  } catch (error) {
    // A Manifest v4 that failed part-way left the renderer empty: empty the ledger with it.
    // Otherwise the renderer still holds what the ledger's snapshot describes: roll back.
    if (native.takeResidencyLost?.() || !abi.manifestFailed(seq)) abi.clearNativeResidency();
    throw error;
  }
  while (!step.done) {
    yield;
    step = job.next();
  }
}
function floorBytes() {
  const [w, h] = drawFloor();
  return w * h * 8;
}
// Whether `plan`'s tiles may be painted at the current drawable. Neither the viewport nor the
// GPU budget can always reach a zoomed-out floor; below it no frame shows fine tiles whose
// proof may not hold (paintMode).
function meetsFloor(plan = display.plan) {
  const [w, h] = plan?.floor() ?? [1, 1];
  // The browser may allocate a smaller drawing buffer than requested.
  const buffer = (v) => (typeof v === "number" ? v : Infinity);
  const width = Math.min(canvas.width, buffer(gl?.drawingBufferWidth));
  const height = Math.min(canvas.height, buffer(gl?.drawingBufferHeight));
  return width >= w && height >= h;
}
function retractLabels() {
  display.labelsPainted = false;
  self.postMessage({ type: "manifestLabels", labels: [] });
}
// The manifest just installed now paints: it brings its plan's floor.
function displayPlan(plan) {
  display.installed(plan, ownsTiles() ? native.viewSerial : undefined);
}
// Fallback tiles were each certified at their own plan's floor. They are only a preview, so
// they never raise the drawable: below any of those floors (or without a known plan) the
// renderer stops painting them (they stay resident until Rust's ledger evicts them).
function holdFallbackFloor() {
  if (!ownsTiles()) return display.prune(() => false);
  const live = native.liveViews();
  display.prune((view) => view === native.viewSerial || live.has(view));
  if (native.showsFallback && !native.fallbackTiles.every(t => display.views.has(t.view) &&
      meetsFloor(display.views.get(t.view)))) {
    native.releaseFallback();
    display.touch();
  }
}
// Whether the coarse level of `plan`'s manifest (renderer view `view`) may preview it: the
// engine certified no coarse tile was omitted on fine evidence or cancelled through the padded
// screen grid, and the renderer dropped none of its coarse tiles.
function coarsePreviewable(plan, view) {
  return Boolean(plan?.coarsePreview) && !native?.coarseDroppedViews?.has(view);
}
// Fallback underlays may join a preview only if their own view could preview.
function previewView(view) {
  return coarsePreviewable(display.views.get(view), view);
}
// What the renderer may paint at the current drawable: everything (true) at or above the
// floor; below it only the coarse tiles ("coarse"), a preview, when coarsePreviewable() holds
// for the displayed manifest; otherwise only background (false).
function paintMode() {
  if (meetsFloor()) return true;
  return ownsTiles() && coarsePreviewable(display.plan, native.viewSerial) ? "coarse" : false;
}
// `options` as for NativeRenderer.draw (`true` = exact). Below the floor the renderer paints
// at most the coarse preview, bypassing its pan cache. Such a frame is not painted for
// inspection or labels (meetsFloor() is false).
function drawNative(options = {}) {
  const opts = options === true ? { exact: true } : options;
  if (!ownsTiles()) return native.draw(curBounds, canvas.width, canvas.height, meshOverlay, opts);
  holdFallbackFloor();
  return native.draw(curBounds, canvas.width, canvas.height, meshOverlay, { ...opts, paint: paintMode(), previewView });
}
// The one place every resident tile is dropped, on both sides of the ledger: the renderer's
// tiles (if this worker owns any), the engine's residency ledger (so they stream again), and the
// display's plans with their floors. `reason` names the caller for diagnostics.
// `renderer: false`: the renderer is brand new, so only the ledger and the display need dropping.
function dropAllTiles(reason, { renderer = true } = {}) {
  if (renderer && native) native.clear();
  if (abi?.handle) abi.clearNativeResidency();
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

function sizeNative(maxDrawable = Infinity) {
  // Keep room for a tile working set. Apply the quality multiplier *after*
  // fitting the base size, so it still saves work on a budget-limited display.
  const base = fitScale(fullWidth, fullHeight, byteCap / 16);
  const budget = drawableBudget();
  const free = Math.min(maxDrawable, budget);
  const scale = Math.min(base * SCALES[governor.level], fitScale(fullWidth, fullHeight, free / 8));
  let w = snap(Math.max(1, Math.floor(fullWidth * scale)), fullWidth);
  let h = snap(Math.max(1, Math.floor(fullHeight * scale)), fullHeight);
  // The mosaic coverage floor overrides quality, never the GPU budget. A zoomed-out
  // preview of a displayed manifest can exceed the viewport or budget; paintMode() then
  // paints at most its coarse tiles. A manifest without padded proofs has no floor at all.
  const [fw, fh] = drawFloor();
  if (w < fw || h < fh) {
    w = Math.max(w, fw);
    h = Math.max(h, fh);
    // Give back the axis the floor did not raise, down to what the caller allows
    // (`free`), unless the floor itself needs more.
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
  if (!shrink && !full && !belowFloor && w * h < canvas.width * canvas.height * GROW_MARGIN ** 2) {
    syncFixedGpuBytes(); // the coverage floor may have moved without the drawable
    return;
  }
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
function govern(event) {
  const { level } = governor;
  governor = reduceQuality(governor, event);
  if (governor.level === level) return;
  native.maxTaps = TAP_LEVELS[governor.level];
  requestDraw();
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
    govern({ type: "gpuSample", level: qualityLevel, ms, upload, cpu, cheap });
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
  clock.reset(); // also cancels a pending pan-cache settle
  repaintDue = false;
  governor = initialQuality();
  frameUploads = uploadMs = stripMs = 0;
  discardQueries();
}

function resize(width, height) {
  if (relay) return; // The host's drawable is not part of this worker's budget.
  if (canvas.width === width && canvas.height === height) return;
  // Reallocating the drawing buffer clears it.
  display.unpaint();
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

function requestDraw() {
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
      // Report and keep the frame loop and ingestion alive; the next frame retries.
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
  if (frameCleared) {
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
    return;
  }
  if (!nativeMode || !native || !curBounds) {
    if (gl && (patches.front || patches.back)) presentFrame(false);
    return;
  }
  // Mid-install the previous draw list may reference evicted tiles. The
  // drawing buffer is preserved, so the last frame stays on screen; the
  // installer requests a frame when it completes.
  if (native.installing) return;
  pollGpuTime();
  sizeNative();
  if (governor.changed) {
    govern({ type: "reported" });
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
    painted = meetsFloor();
    // Crossing the floor either way republishes labels at once.
    if (painted !== display.labelsPainted) clock.expireLabels();
    display.unpaint();
    frame = drawNative({ exact, repaint });
    display.presented({ painted, camera: curBounds });
  } finally {
    if (query) {
      gl.endQuery(timerExt.TIME_ELAPSED_EXT);
      queries.push({ query, qualityLevel: governor.level, upload: uploadWork, cpu: performance.now() - start,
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
  if (clock.takeLabels(start)) {
    display.labelsPainted = painted;
    self.postMessage({ type: "manifestLabels", labels: painted ? frame.labels : [] });
  } else if (!flashing && meshOverlay) {
    clock.deferLabels(start, () => { if (generation === epoch) requestDraw(); });
  }
  if (flashing) requestDraw();
  // Idle: restore full quality (see the "idle" quality event).
  clock.armIdle(governor.level && !flashing ? () => {
    if (generation === epoch && nativeMode && native && !clock.pending) govern({ type: "idle" });
  } : null);
}


const NO_RESIDENT = { tilesSkipped: 0, hiddenTiles: 0, filterRefresh: false, retainedRows: 0 };
// Counters are scoped to the latest accepted render (`submittedQid`): after a probe or a
// replacement they read zero rather than another query's numbers.
function liveCounters() {
  const s = abi.nativeStats(submittedQid) ?? new Array(12).fill(0);
  // Incremental pan (Rust-owned): tiles satisfied by resident textures, the subset hidden
  // under valid resident pixels of higher scenes, and partial rows retained across views.
  const resident = abi.residentStats(submittedQid) ?? NO_RESIDENT;
  return {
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
    resident: isLocal() ? native.tiles.size : 0,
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
    // GPU pan cache: ring-shifted frames, full redraws, saved shading area, ring bytes. Only a
    // renderer this worker owns has one; a relayed host's cache is the host's to report.
    ...(isLocal() ? native.panTelemetry() : PAN_TELEMETRY_IDLE),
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

let wasmPromise = null;
function ensureWasm() {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const wasmUrl = new URL("../wasm/rg_wasm.wasm", import.meta.url);
      const resp = await fetch(wasmUrl);
      const { instance } = await WebAssembly.instantiateStreaming(resp, {});
      const ex = instance.exports;
      if (typeof ex.rg_abi_version === "function" && ex.rg_abi_version() !== 3) {
        throw new Error(`WASM ABI mismatch: expected 3, got ${ex.rg_abi_version()}`);
      }
      const iPtr = ex.rg_alloc(INGEST_SLAB_BYTES);
      const eng = ex.rg_engine_new(16 * 1024 * 1024, 16);
      if (!iPtr || !eng) throw new Error("WASM scratch allocation failed");
      wasm = ex;
      memory = ex.memory;
      ingestPtr = iPtr;
      abi = new Abi(ex, eng);
      abi.onTerminal = ({ query, kind, outcome }) => {
        if (current.live && current.qid === query && current.kind === kind) current.to(outcome);
      };
      limits = abi.limits();
    })();
  }
  return wasmPromise;
}

// End the current run's host side, and the engine's side as `kind` says:
//   "settle"    host only: a submission follows and supersedes the run (its terminal event).
//   "supersede" the engine replaces the run, keeping its in-flight GETs for the next
//               submission to adopt.
//   "abort"     abort every in-flight GET and cancel the run.
// The run first becomes `retiring`, so its pump and slice waits exit at once. The host side
// finishes an interrupted manifest installation so the renderer's tile set and draw list stay
// consistent for the next query (rare: a retire mid-install), settles streaming tiles and opens
// the pace gate. The run itself ends only on the session's terminal event.
function retire(kind) {
  const run = current;
  if (run.live) run.retiring = true;
  const job = run.job;
  run.job = null;
  if (job) {
    try {
      for (const _ of job) display.touch();
      display.touch();
      // The finished tiles are drawable: they bring their plan's floor.
      if (run.plan) displayPlan(run.plan);
    } catch {
      dropAllTiles("retire: interrupted install failed");
    }
  }
  // Which streamed tiles count as complete is Rust's call: it reads the engine's completed set.
  if (native?.streaming) native.streaming = false;
  run.gate?.open("retire");
  for (const wake of run.steps.waiters.splice(0)) wake();
  if (!run.live) current = idleRun();
  if (kind === "abort") {
    for (const ctrl of activeControllers.values()) ctrl.abort();
    activeControllers.clear();
  }
  if (abi?.handle) {
    if (kind === "abort") abi.cancelActive();
    else if (kind === "supersede") abi.supersedeActive();
  }
}

function updateStyle({ vmin, vmax, resample = 1, rampKind, paletteBytes = null, discrete = null, rgbIrBytes = null }) {
  {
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
      lut = abi.rampLut(rampKind);
      if (!lut) throw Error("Invalid native color ramp");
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
  }
}

// The completed query whose sketch re-binning/summary can be read (set by `done`).
let sketchQid = 0;

function sketchBins({ vmin, vmax }) {
  return abi.sketchRebin(sketchQid, vmin, vmax, 64);
}

function readSketch(style, query) {
  sketchQid = query;
  const r = abi.sketchSummary(query);
  if (!r) return null;
  const [valid, invalid, min, max, mean, stddev, p2, p50, p98] = r;
  return { valid, invalid, min, max, mean, stddev, p2, p50, p98, bins: sketchBins(style) };
}

// Exact engine readout from the warm block cache (never fetches, never renders).
// Scalar layers report `value`; True-Color layers report the `rgb` channel values before the
// stretch plus the displayed `rgba` texel.
function exactAt(x, y) {
  if (!abi?.handle) return null;
  const hit = abi.inspect(x, y);
  if (!hit) return null;
  const r = hit.values;
  const rgb = hit.rgb;
  const packed = r[9];
  const mosaic = replayToken?.msg.type === "nativeMosaic3857";
  return {
    // Painter index of the mosaic scene that answered (topmost valid, else topmost covering).
    ...(mosaic ? { scene: hit.scene } : {}),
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
  // Inspection answers for the frame on screen: none after a clear, a resize or a below-floor
  // frame (background or coarse preview), none mid-install (nothing is drawn then), and none
  // while the renderer holds tiles newer than the last frame (`display.inspectable`): the
  // screen would show older values than the lookup reads. The engine's exact readout answers.
  const gpu = nativeMode && isLocal() && contextOf().name === "active" && !frameCleared && !native.installing &&
    display.inspectable ? native.lookup(x, y) : null;
  // A provisional tile retained from the previous view has no exact engine readout.
  return { gpu, exact: gpu?.fallback ? null : exactAt(x, y) };
}

// Header-only probe: parse each source's TIFF header (no pixel blocks) and report its
// EPSG:3857 footprint. Like any submission this supersedes the active render.
async function probe(msg) {
  const fail = (message) => self.postMessage({ type: "probeError", seq: msg.seq, message });
  try {
    if (!wasm) await ensureWasm();
    if (contextOf().name !== "active") throw Error("WebGL context lost");
    const sources = msg.sources;
    if (!Array.isArray(sources) || !sources.length || sources.length > limits.maxProbeSources) {
      throw Error(`probe needs 1..${limits.maxProbeSources} source URLs`);
    }
    retire("settle");
    const srcIds = sources.map((url) => resolveSource(url, msg.sourceRevision));
    sources.forEach((url, i) => configureTransport(url, srcIds[i]));
    // The probe replaces the engine's render: no render qid is accurate until the next submit.
    submittedQid = 0;
    const run = current = new Run("probe", abi.submit("probe", { sources: srcIds }), "planning", { manifests: false });
    let httpGets = 0, bytesMeta = 0;
    run.onEnd = (state) => {
      if (state === "done") {
        // [min_x, min_y, max_x, max_y, width, height] per source, or null without usable georeferencing.
        const bounds = srcIds.map((id) => abi.sourceBounds(id));
        self.postMessage({ type: "probed", seq: msg.seq, sources, bounds, bytesMeta, httpGets });
      } else if (state === "failed" || run.error) {
        fail(run.error ?? run.message);
      } else {
        const message = "Probe superseded by a newer request";
        self.postMessage({ type: "probeError", seq: msg.seq, superseded: true, message, error: message });
      }
    };
    const pump = () => {
      if (!run.active) return;
      try {
        while (true) {
          const rec = abi.poll(1_000_000);
          const code = rec.code;
          if (code === 0) break;
          if (code === 1) {
            httpGets++;
            totals.httpGets++;
            void startFetch(rec.fetchId, rec.source, rec.offset, rec.len, false, true);
          } else if (code === 3) {
            run.to("done");
            break;
          } else if (code === 4) {
            setTimeout(pump, 0);
            break;
          } else if (code === 5) {
            activeControllers.get(rec.fetchId)?.abort();
            activeControllers.delete(rec.fetchId);
          } else if (code < 0) {
            run.to("failed", { message: rec.message || "Engine returned failure state" });
            retire("abort");
            break;
          } else {
            throw Error(`unexpected probe poll code ${code}`);
          }
        }
      } catch (err) {
        if (run.live) {
          run.error = err.message; // reported by the Cancelled terminal
          retire("abort");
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
  } catch (err) {
    fail(err.message);
  }
}

// A mosaic plan's bilinear filter state (`MosaicPlan.filter`):
//   "exact"          planned under the filter in effect: nothing to repair.
//   "nearestPending" planned while the renderer sampled nearest, which lets Rust omit the lower
//                    tiles only a bilinear filter reads (gutter donors under resident pixels).
//                    Once the manifest says it did (`filterRefresh`) and the renderer samples
//                    bilinear, the same view is replanned once.
//   "upgrading"      that replacement: it draws nearest until its donors have arrived (Done).
// The state lives on the plan, so a superseded, cancelled or failed run takes it along.
//
// Whether the live run is a filter replacement still waiting for its donors.
const upgradingFilter = () => current.live && current.plan?.filter === "upgrading";

// A nearest-sampled plan that omitted donors is replanned after a restyle to bilinear. Reuses the
// render id, textures and engine cache. Scheduled on a macrotask: the replacement's first pump
// must not run inside the pump of the run it replaces, which stops here.
function refreshMosaicFilter() {
  const token = replayToken;
  if (token?.msg.type !== "nativeMosaic3857" || !isLocal() || !native.bilinear || !abi?.handle) return false;
  // The newest plan whose manifest has published.
  const plan = [current.plan, display.plan].find((p) => p?.filterRefresh !== undefined);
  if (plan?.filter !== "nearestPending" || !plan.filterRefresh) return false;
  plan.filterRefresh = false; // asked for once
  if (current.live) retire("settle"); // the replacement supersedes it; until then it must not pump
  macrotask(() => {
    if (replayToken?.epoch !== token.epoch || surface.name !== "active" || relay?.suspended) return;
    // Like any replay it plans the submitted view, but must not rewind the camera that camera
    // messages have moved since.
    void submit({ ...replayToken.msg, coldReload: false, forceReplay: false },
      { camera: replayCamera(), filterUpgrade: true, resubmit: true });
  });
  return true;
}

// `camera`: the display state a replay keeps (see replayCamera()).
// `filterUpgrade`: sample nearest until the replacement's filter donors are ready.
// `resubmit`: `msg` re-sends the host's last submit, so the camera moved since it survives.
async function submit(msg, { camera = null, filterUpgrade = false, resubmit = false } = {}) {
  if (resubmit && replayToken) {
    // A replay of the current submit keeps its epoch (and its token, if nothing changed).
    if (replayToken.msg !== msg) replayToken = Object.freeze({ msg, epoch: replayToken.epoch });
  } else {
    movedCamera = null;
    replayToken = Object.freeze({ msg, epoch: ++submitEpoch });
  }
  const { epoch: submitted } = replayToken;
  const stale = (gen) => replayToken?.epoch !== submitted || gen !== generation || relay?.suspended;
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
    const query = replayToken.msg;
    if (NATIVE_TYPES.includes(query.type) && capabilities.reason) {
      fallback(query, capabilities.reason, { camera });
    } else {
      runQuery(query, { camera, filterUpgrade });
      // Screen Patches render the submitted view; show the replay's camera.
      if (camera && !nativeMode) applyCamera(camera);
    }
  } catch (err) {
    if (stale(epoch)) return;
    retire("abort");
    self.postMessage({ type: "error", message: err.message, qid: 0, viewportId: msg.viewportId });
  }
}

// `qid` is the engine query the report concerns, or 0 if none was submitted. `camera` is the
// display state a replay keeps (see replayCamera()).
function fallback(msg, reason, { qid = 0, camera = null } = {}) {
  const stamp = { qid, viewportId: msg.viewportId };
  if (relay) {
    // Screen patches need a worker-owned canvas; a relayed host has none. End the run the
    // rejected submission replaced: left live it would keep streaming into a view the host
    // was told failed.
    retire("abort");
    self.postMessage({ type: "error", message: reason, fallback: true, ...stamp });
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
    if (native && display.plan && !capabilities?.reason && ledger.bytes - bufferBytes + 8 <= byteCap) {
      patches.release();
      if (gl && surface.name === "active") {
        sizeNative();
        requestDraw();
      }
      self.postMessage({ type: "error", message, ...stamp });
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
    self.postMessage({ type: "error", message, ...stamp });
    return;
  }
  // The replay is patches from here on: a later restyle or resubmission must not treat it as
  // native. It may carry a newer style than `msg`.
  const patchQuery = { type: "viewport3857", slowMo: "off" };
  const next = { ...(replayToken?.msg ?? msg), ...patchQuery };
  amendReplay(patchQuery);
  self.postMessage({ type: "mode", mode: "patches", viewportId: msg.viewportId });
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
    if (replayToken) void submit(replayToken.msg, { camera: replayCamera(), resubmit: true });
  } catch (error) {
    if (glProg) gl?.deleteProgram(glProg);
    glProg = gl = null;
    ledger.account(-bufferBytes);
    bufferBytes = 0;
    setContext({ name: "failed", retryOnSubmit: restoring.retryOnSubmit, reason: error.message });
  }
}

function reportReady(type) {
  self.postMessage({ type, renderer: relay ? "relay" : gl ? "webgl2" : "2d", capabilities,
    tier: capabilities.tier, gpuBudgetBytes: capabilities.gpuBudgetBytes, generation });
}

function relaySink(epoch, window) {
  const sink = {
    epoch, window, inflight: 0, ops: [], transfer: [], bytes: 0, queued: false, suspended: false,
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
  gl = null; // The host owns the context; the worker holds no GL objects.
  bufferBytes = 0;
  capabilities = {
    tested: true, reason: null, relay: true,
    maxTextureSize: Number(caps.maxTextureSize) || 4096,
    gpuBudgetBytes: Number(caps.gpuBudgetBytes) || 64 * 1024 * 1024,
    tier: caps.tier ?? "relay",
    df64Verified: caps.df64Verified ?? false,
    // The host's probe decides whether its context can hold the page pool.
    pagedNative: caps.pagedNative === true,
    maxArrayTextureLayers: Number(caps.maxArrayTextureLayers) || 0,
  };
  byteCap = capabilities.gpuBudgetBytes;
}

self.onmessage = async (ev) => {
  // Every message handler starts a fresh event-loop turn.
  slice.newTurn();
  const msg = ev.data;
  if (msg.type === "init" && msg.relay) {
    testHooks = !!msg.testHooks;
    setPagedOption(msg.pagedNative);
    try {
      initRelay(msg);
      await ensureWasm();
    } catch (e) {
      self.postMessage({ type: "error", message: "Relay init failed: " + e.message, fatal: true, startup: true });
      return;
    }
    reportReady("ready");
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
    // `relayResync`. Only a render run has a pace gate; a header probe may finish.
    relay.suspended = true;
    if (current.live && current.kind === "render") retire("abort");
    return;
  }
  if (relay && msg.type === "relayResync") {
    // The host lost its GPU cache (context loss, replay error). Start a new epoch from
    // an empty mirror so the engine re-emits every visible tile from its warm cache.
    // End the run before clearing: its pump must not upload into the emptied mirror, and
    // settling finishes a half-installed manifest. `resubmit: false` also aborts its fetches.
    if (msg.resubmit === false) retire("abort");
    else retire("supersede");
    relay.suspended = false;
    relay.epoch = msg.epoch;
    // A restored context can come back on another adapter: the host re-probes its limits.
    if (msg.capabilities) {
      const caps = msg.capabilities;
      capabilities.maxTextureSize = Number(caps.maxTextureSize) || capabilities.maxTextureSize;
      capabilities.maxArrayTextureLayers = Number(caps.maxArrayTextureLayers) || 0;
      capabilities.pagedNative = caps.pagedNative === true;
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
    // `resubmit: false` when the host follows up with its own (new-source) query.
    if (msg.resubmit !== false && replayToken && surface.name === "active") {
      await submit(replayToken.msg, { camera: replayCamera(), resubmit: true });
    }
    return;
  }
  if (msg.type === "init") {
    canvas = msg.canvas;
    testHooks = !!msg.testHooks;
    setPagedOption(msg.pagedNative);
    try {
      deviceProfile = msg.deviceProfile;
      openContext();
    } catch (e) {
      self.postMessage({ type: "error", message: "WebGL2 init failed: " + e.message, fatal: true, startup: true });
      return;
    }
    if (!gl) {
      ctx2d = canvas.getContext("2d");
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
      self.postMessage({ type: "error", message: "WASM init failed: " + e.message, fatal: true, startup: true });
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
      // The ledger tracks only whole-cache drops, so a hidden page releases every tile.
      dropAllTiles("hidden");
      patches.release();
    } else {
      const { under, resumeQuery } = surface;
      transition(under);
      if (under.name === "restoring") return restoreContext(under);
      if (under.name === "active" && resumeQuery) await submit(resumeQuery, { camera: replayCamera(), resubmit: true });
    }
    return;
  }
  if (msg.type === "cancel") {
    // Retire first: an unfinished filter upgrade restores the host's latest style as it ends.
    retire("abort");
    replayToken = null;
    if (msg.clear) {
      // Blank the display and labels but keep resident tiles: the next
      // render of the same area is still warm (no refetch, no reupload).
      frameCleared = true;
      if (isLocal()) native.releasePan("clear");
      clock.expireLabels();
      retractLabels();
      requestDraw();
    }
    self.postMessage({ type: "cancelled", cleared: Boolean(msg.clear) });
    return;
  }
  if (msg.type === "cancelProbe") {
    // A timed-out probe may already have been superseded; never abort anything else.
    if (current.live && current.kind === "probe" && current.seq === msg.seq) retire("abort");
    return;
  }
  if (msg.type === "camera") {
    // Reversing while every request is still waiting for headers costs no body
    // progress. Once any response starts, let the replacement match its blocks.
    if (msg.reverseWheel && current.live && current.kind === "render" && activeControllers.size &&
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
    return;
  }
  if (msg.type === "nativeStyle") {
    // Always answered. `applied` means the retained query now carries this style (drawn now, or
    // on its next resubmission); false means there is no native query to restyle.
    const reply = (applied, extra) => self.postMessage({ type: "nativeStyled", applied, seq: msg.seq,
      qid: submittedQid, viewportId: replayToken?.msg.viewportId, ...extra });
    if (!NATIVE_TYPES.includes(replayToken?.msg.type)) return reply(false);
    amendReplay({
      ...(Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "paletteBytes") ? { paletteBytes: null } : null),
      ...(Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "discrete") ? { discrete: null } : null),
      ...msg.style,
    });
    const previousFilter = native?.bilinear;
    let drawn = { bins: null, rampColors, styleMs: 0, rows: 0, uploads: 0, gets: 0 };
    if (native && surface.name === "active" && nativeMode) {
      try {
        const before = liveCounters(), {httpGets, stripUploads} = totals;
        const start = performance.now();
        // An upgrading replacement keeps sampling nearest until its donors have arrived.
        updateStyle(upgradingFilter() ? { ...replayToken.msg, resample: 0 } : replayToken.msg);
        const bins = current.state === "done" && current.sketch ? sketchBins(replayToken.msg) : null;
        const styleMs = performance.now() - start;
        drawn = { bins, rampColors, styleMs, rows: liveCounters().rows - before.rows,
          uploads: totals.stripUploads - stripUploads, gets: totals.httpGets - httpGets };
      } catch (error) {
        reply(false);
        throw error;
      }
    }
    reply(true, drawn);
    // Nearest and continuous select different mip intervals. Keep the current
    // pages while Rust plans any newly needed pages for the same viewport.
    if (previousFilter !== native?.bilinear && pagedActive() && replayToken.msg.type !== "nativeMosaic3857") {
      await submit({ ...replayToken.msg, coldReload: false, forceReplay: false },
        { camera: replayCamera(), resubmit: true });
    } else {
      refreshMosaicFilter();
    }
    return;
  }
  if (msg.type === "mesh") {
    amendReplay({ mesh: msg.enabled });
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
    current.step();
    return;
  }
  if (testHooks && msg.type === "runLog") {
    self.postMessage({ type: "runLog", log: runLog.slice(), current: { kind: current.kind, qid: current.qid, state: current.state } });
    return;
  }
  if (testHooks && msg.type === "rendererState") {
    self.postMessage({ type: "rendererState", mode: rendererMode, bilinear: native?.bilinear ?? null,
      filter: current.plan?.filter ?? null, live: current.live, retiring: current.retiring,
      installedRevision: display.installedRevision, presentedRevision: display.presentedRevision,
      inspectable: display.inspectable });
    return;
  }
  if (testHooks && msg.type === "testContextLoss" && gl) {
    const loss = gl.getExtension("WEBGL_lose_context");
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
    // A coarse preview below the floor is not painted for inspection.
    const painted = !frameCleared && meetsFloor();
    const preview = !frameCleared && paintMode() === "coarse";
    if (frameCleared) drawFrame(generation, performance.now());
    else drawNative(true);
    // The next frame republishes labels if this readback crossed the floor.
    if (painted !== display.labelsPainted) requestDraw();
    display.presented({ painted, camera: curBounds });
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
      needsDrawFloor: display.plan ? display.plan.needsDrawFloor : null,
      coarsePreview: display.plan ? display.plan.coarsePreview : null,
      coarseDropped: Boolean(native.coarseDroppedViews?.has(native.viewSerial)),
      counters: liveCounters(), totals,
      activeControllers: activeControllers.size,
      tiles: native.visible.filter(Boolean).map((t) => ({ key: t.key, rows: t.readyRows, level: t.level })),
    }, [pixels.buffer]);
    return;
  }
  if (relay && msg.type === "nativeMosaic3857") {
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
  if (reason) abi.fetchFail(fetchId, reason);
  else abi.fetchEnd(fetchId, false);
}

function parseContentRangeStart(header) {
  if (!header) return null;
  const m = /^bytes\s+(\d+)-/.exec(header);
  return m ? BigInt(m[1]) : null;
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
  // The host's current style for this submit: restyles replace `replay`, not `msg`.
  const style = () => replayToken?.msg ?? msg;
  const slowMo = msg.slowMo ?? "off";
  const cold = Boolean(msg.coldReload);
  const shouldReplay = cold || msg.forceReplay || slowMo !== lastSlow;
  const replaceEngine = cold || (shouldReplay && ["net1", "net02", "step"].includes(slowMo));
  if (replaceEngine) {
    retire("abort");
  } else {
    // The submission below supersedes the run (its terminal event); settle the host side now.
    retire("settle");
    // Submit atomically so the engine can match even newly started shared GETs.
    if (abi.handle && abi.arena().used > msg.arenaBytes) abi.supersedeActive();
  }
  submittedQid = 0;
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
  nativeMode = NATIVE_TYPES.includes(type);
  if (replaceEngine) {
    // Deliberately start the network demonstration cold, including displayed rows.
    const replacement = wasm.rg_engine_new(arenaBytes, bandRows);
    if (!replacement) throw Error("Failed to recreate the streaming engine");
    wasm.rg_engine_free(abi.handle);
    abi.handle = replacement;
    // The replacement engine's residency ledger and Manifest v3 sequence start empty.
    dropAllTiles("engine replaced");
    native?.resetSequence();
  }
  lastSlow = slowMo;
  abi.setDrainingEnabled(slowMo === "off");
  const srcIds = sources.map((url, i) => resolveSource(url, inputs?.[i].revision ?? msg.sourceRevision));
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
    // A single view replaces the mosaic painters at once.
    if (!mosaic) display.beginInstall();
    // Before its manifest, a mosaic is assumed to need the floor at the planned camera.
    const [floorW, floorH] = [planW, planH].map(v => Math.ceil(v / limits.mosaicMinDrawFraction));
    const maxSize = Number(capabilities.maxTextureSize) || Infinity;
    if (mosaic && (floorW > maxSize || floorH > maxSize)) {
      // The coverage floor at the planned camera exceeds the largest drawing buffer.
      disposeNative();
      sizeNative();
      return fallback(msg, "The mosaic's minimum drawable exceeds the GPU's maximum size", { camera });
    }
    if (mosaic && floorW * floorH * 8 > byteCap - RENDERER_BYTES - 8) {
      // Release what the previous, larger cap allowed before rejecting.
      disposeNative();
      sizeNative();
      return fallback(msg, "GPU budget cannot fit the mosaic's minimum drawable", { camera });
    }
    curBounds = camera?.bounds ?? bounds;
    sizeNative();
    try {
      if (!native) {
        setRenderer(relay ? new RelayForwarder(relay)
          : new NativeRenderer(gl, createTex, capabilities, ledger, { panCache: true, pagedNative: pagedActive() }));
        // A new renderer holds no tiles, whatever the engine's ledger still remembers.
        dropAllTiles("new renderer", { renderer: false });
      }
    } catch (error) {
      capabilities.reason = error.message;
      return fallback(msg, error.message, { camera });
    }
    native.byteCap = byteCap;
    native.maxTaps = TAP_LEVELS[governor.level];
    meshOverlay = msg.mesh ?? true;
    width = planW;
    height = planH;
    const exprKey = isRgb
      ? `rgb/${vmin}/${vmax}/${gamma}/${rgbIrBytes.map((b) => b.join(",")).join("|")}`
      : irBytes.join(",");
    if (mosaic) {
      // Mosaic tiles are keyed by their scene's bindings, so scene edits keep residency.
      display.touch();
      native.layer("mosaic", exprKey, false);
      let at = 0;
      // As the planner does, a repeated scene paints at its last occurrence whose catalog
      // bounds reach the planned camera (Camera3857::intersects).
      const eligible = mosaic.counts.map((_, i) => {
        const b = mosaic.envelopes.slice(4 * i, 4 * i + 4);
        return b.some(Number.isNaN) || cameraIntersects(bounds, b);
      });
      native.setScenes(mosaic.counts.map((n) => bindings.slice(2 * at, 2 * (at += n)).join(",")), eligible);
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
    const floor = mosaic ? Math.max(8, floorW * floorH * 8) : 8;
    abi.setNativeGpuBudget(Math.max(1, byteCap - RENDERER_BYTES - floor));
    abi.setNativeResidencyCap(native.byteCap);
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
    nativeFloorBytes = mosaic ? floor : 0;
    nativeConfigured = true;
    reportedFixed = null; // a replacement engine's ledger starts at zero: always report here
    syncFixedGpuBytes();
  } else {
    disposeNative();
    resetFrames();
    ensureTextures(width, outH, isMap, isMap || type === "xyzTile");
    width = canvas.width;
    height = canvas.height;
    if (cold) patches.dropFront();
    curBounds = isMap ? bounds : null;
    patches.stream(curBounds);
    presentFrame(!isMap);
  }

  abi.setBudget(arenaBytes, bandRows);
  sources.forEach((url, i) => configureTransport(url, srcIds[i]));


  const t0 = performance.now();
  wasmCpuMs = 0;

  const ownsTextures = isLocal();
  const projection = pagedActive() && !mosaic ? msg.projection : null;
  let qid = 0;
  if (isRgb) {
    qid = nativeMode
      ? abi.submit("nativeCameraRgb", {
        bindings, bounds, width, height, ir: rgbIrBytes, vmin, vmax, gamma,
      }, { projection, nearestFilter: !native.bilinear })
      : abi.submit("viewportRgb", {
        bindings, bounds, width, height, resample, ir: rgbIrBytes, vmin, vmax, gamma,
      });
  } else {
    let effectiveRampKind = rampKind;
    let palette = null;
    if (!nativeMode && msg.paletteBytes !== null && msg.paletteBytes !== undefined) {
      if (!(msg.paletteBytes instanceof Uint8Array) || msg.paletteBytes.byteLength !== 1024) {
        throw Error("Custom paletteBytes must be a 1024-byte Uint8Array");
      }
      palette = msg.paletteBytes;
      effectiveRampKind = 6;
    }
    const effectiveResample = (msg.discrete || effectiveRampKind === 4 || effectiveRampKind === 5 || effectiveRampKind === 6)
      ? 0 : resample;
    // Viewport analytics and the custom palette are per-query submit options. A renderer
    // with its own textures mirrors their R32UI words: Rust asks for them instead of decoding
    // resident tiles again for analytics, and plans without bilinear gutter donors while the
    // mosaic samples nearest.
    const histogram = { min: vmin, max: vmax, bins: 32 };
    if (mosaic) {
      qid = abi.submit("nativeMosaic", {
        bindings, counts: mosaic.counts, nScenes: mosaic.counts.length, envelopes: mosaic.envelopes,
        bounds, width, height, ir: irBytes,
      }, { histogram, residentAnalytics: ownsTextures, nearestFilter: ownsTextures && !native.bilinear });
      // The plan keeps the donors bilinear sampling needs. Sample nearest until they arrive.
      if (filterUpgrade) updateStyle({ ...style(), resample: 0 });
    } else if (nativeMode) {
      qid = abi.submit("nativeCamera", {
        bindings, bounds, width, height, ir: irBytes,
        // A paged renderer keeps no CPU copy of its texels: the engine reduces what it decodes.
      }, { histogram, projection, nearestFilter: !native.bilinear, residentAnalytics: ownsTextures && !native.pagedEnabled });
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

  submittedQid = qid;
  const run = current = new Run("render", qid, "planning", { manifests: nativeMode });
  // A mosaic run's plan floors the drawable while it lives; its manifest's draw flags land here.
  if (mosaic) {
    // Planned while the renderer samples nearest: Rust may omit bilinear's gutter donors.
    const filter = filterUpgrade ? "upgrading" : ownsTextures && !native.bilinear ? "nearestPending" : "exact";
    run.plan = new MosaicPlan(bounds, width, height, filter);
    sizeNative();
    // An upgrade that ends without its donors (cancelled, failed) must not leave nearest sampling
    // behind; a superseding run styles itself, and Done restores bilinear below.
    run.onEnd = (state) => {
      if (filter !== "upgrading" || state === "done" || state === "superseded") return;
      if (isLocal() && nativeMode && surface.name === "active") updateStyle(style());
    };
  }

  let firstEmitMs = null;
  let totalBytesIn = 0;
  let httpGets = 0;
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
        if (run.plan) {
          displayPlan(run.plan);
          sizeNative();
          // The browser may allocate a smaller drawing buffer than requested; then no resize
          // can reach the floor these tiles need right now.
          const short = (v, n) => typeof v === "number" && v < n;
          if (!meetsFloor() && gl &&
              (short(gl.drawingBufferWidth, canvas.width) || short(gl.drawingBufferHeight, canvas.height))) {
            throw Error("The drawing buffer is smaller than the mosaic's minimum drawable");
          }
        }
        clock.expireLabels();
        requestDraw();
        self.postMessage({ type: "nativeView", qid: run.view, viewportId: msg.viewportId, rowStreaming: native.rowStreaming, proof: liveCounters() });
        // A restyle may have arrived before this nearest plan published its footprint.
        // Only now can the planner tell whether it omitted a bilinear donor.
        if (mosaic && refreshMosaicFilter()) return false;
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
      // A finished overlap DAG with only exact edges releases the floor the published
      // manifest conservatively held while it was being built.
      if (run.viewed && run.plan?.needsDrawFloor && run.plan.readFlags(run.qid)) requestDraw();
      if (code === 0) {
        // A zero-budget Idle may hide ready work or completion.
        if (spent) {
          if (dirty) presentFrame(!isMap);
          dirty = false;
          queuePump();
        }
        break;
      } else if (code === 1) {
        issueFetch(rec);
      } else if (code === 2) {
        // Screen Patches publish no manifest: their first fragment starts streaming.
        if (run.state === "planning" && !run.manifests) run.to("streaming");
        const [x, y, w, h] = rec.rect;
        const ptr = abi.fragmentPtr(rec.token), len = rec.len;
        try { slice.measure(() => uploadFragment(x, y, w, h, ptr, len)); }
        finally { abi.releaseFrag(rec.token); }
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
            qid: rec.query,
            viewportId: msg.viewportId,
            elapsedMs: now - t0,
            firstEmitMs,
            bytesIn: totalBytesIn,
            httpGets,
            fragsEmitted,
            arenaUsed: abi.arena().used,
            arenaPeak: abi.arena().peak,
          });
        }
      } else if (code === 6) {
        // Own the bytes: installation may span turns while readers ingest
        // (which can grow and detach WASM memory).
        const bytes = abi.view(rec.query);
        const plan = run.plan;
        if (plan) {
          // The published manifest says whether it relies on padded proofs, and whether
          // sampling nearest omitted bilinear donors (kept on the plan: a later probe or
          // replacement cannot erase it).
          plan.readFlags(run.qid);
          plan.filterRefresh = abi.residentStats(run.qid)?.filterRefresh;
          // The replacement takes over from the outgoing tiles here. If installing fails, the
          // pump clears the outgoing tiles too, so they are never drawn without their floor.
          // The outgoing tiles may stay on screen as fallback until the replacement settles;
          // they keep their own floor (display.views).
          display.beginInstall();
        }
        // The renderer reports the coarse tiles of this mosaic manifest it skips (a Manifest
        // v3 SKIP or over MAX_TEXTURE_SIZE) before its first yield, which runs right here,
        // synchronously, before this run polls again: the engine hears of them before the
        // manifest's overlap DAG can let an undrawn tile witness coverage, so lower coarse
        // tiles waiting on one are fetched, not cancelled. The report is sent even when
        // nothing was dropped: that acknowledgment is what enables coarse witnesses at all.
        const reportDropped = plan && ((ids) => {
          if (!abi.dropMosaicTiles(rec.query, ids)) {
            throw Error("The engine rejected the manifest's dropped coarse tiles");
          }
        });
        // Manifest v3 header word 1: the sequence number for rollback if installation throws.
        const seq = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(4, true);
        run.to("installing", { view: rec.query, job: installJob(native.manifestSteps(bytes, reportDropped), seq) });
        if (!installManifest()) {
          dispatchOnly();
          break;
        }
      } else if (code === 7) {
        const token = rec.token;
        try {
          const desc = rec.desc;
          if (desc[0] !== qid) throw Error("Strip belongs to a different query");
          const len = rec.len;
          const format = desc[9];
          const ptr = abi.fragmentPtr(token);
          const pixels = format === 0
            ? new Uint8Array(memory.buffer, ptr, len)
            : new Uint32Array(memory.buffer, ptr, len / 4);
          const start = performance.now();
          // Renderers that own textures track each tile's row frontier (relays forward strips).
          const tile = native.visible?.[desc[1]], frontier = tile?.genRows ?? 0;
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
          // A resumed tile may replay its last retained row: count only newly written rows.
          const rows = tile ? tile.genRows - frontier : desc[6];
          totals.rows += rows;
          stripBytes += tile ? rows * desc[7] * 4 : len;
        } finally {
          abi.releaseFrag(token);
        }
        fragsEmitted++;
        const now = performance.now();
        firstEmitMs ??= now - t0;
        requestDraw();
        if (now - lastProgressPost > 50 || fragsEmitted === 1) {
          lastProgressPost = now;
          self.postMessage({
            type: "progress",
            qid: rec.query,
            viewportId: msg.viewportId,
            firstEmitMs,
            elapsedMs: now - t0,
            bytesIn: totalBytesIn,
            fragsEmitted,
            httpGets,
            arenaPeak: abi.arena().peak,
            proof: liveCounters(),
            stripBytes,
          });
        }
        if (uploadBudgetSpent(slowMo === "paced")) {
          gateUploads();
          break;
        }
      } else if (code === 8) {
        // Rust reduces a committed texture for viewport analytics from the renderer's own
        // R32UI words instead of decoding its blocks again.
        slice.measure(() => {
          const [id, y, rows, w] = rec.request;
          const tile = native.visible?.[id];
          if (!tile?.values || tile.w !== w || y + rows > tile.h || tile.readyRows < y + rows) {
            throw Error("Resident analytics differ from the committed texture");
          }
          abi.supplyResidentAnalytics(rec.query, id, y, tile.values.subarray(y * w, (y + rows) * w));
        });
      } else if (code === 3) {
        // Done is atomic: everything that can fail (a GL allocation in the commit, the sketch
        // read) runs while the run is still live, so a failure ends it Failed through the
        // pump's handler and the host hears an error, never a Done run with no `done` message.
        if (nativeMode) {
          // Settled: commit and reserve the pan cache ring once at the actual drawable size.
          native.commit(canvas.width, canvas.height);
          display.touch();
          // This replacement has its donors: sample bilinear again.
          if (run.plan?.filter === "upgrading") {
            run.plan.filter = "exact";
            updateStyle(style());
          }
          requestDraw();
        }
        else if (isMap && gl && patches.back) {
          // Swap first, then present with the active curBounds so nothing ever snaps back!
          patches.swap();
          presentFrame(false);
        } else {
          presentFrame(true);
        }
        const elapsedMs = performance.now() - t0;
        const { histogram } = rec;
        const resident = abi.residentStats(run.qid) ?? NO_RESIDENT;
        if (run.plan) run.plan.filterRefresh = resident.filterRefresh;
        const stats = { ...rec.stats, residentCoveredTilesSkipped: resident.tilesSkipped,
          residentHiddenTiles: resident.hiddenTiles };
        const sketch = nativeMode ? readSketch(style(), rec.query) : null;
        run.to("done", { sketch }); // terminal poll record
        self.postMessage({
          type: "done", sketch, rampColors, qid: rec.query, viewportId: msg.viewportId, proof:liveCounters(),stripBytes,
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
        cancelFetch(rec);
      } else {
        failRun(code, rec);
        break;
      }
    }
    if (dirty && run.live) {
      presentFrame(!isMap);
    }
  };

  function issueFetch(rec) {
    httpGets++;
    totals.httpGets++;
    fetchedUrls.add(abi.sourceUrl(rec.source));
    void startFetch(rec.fetchId, rec.source, rec.offset, rec.len, cold, slowMo === "off" && !(throttleMbps > 0));
  }

  function cancelFetch(rec) {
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
    if (nativeMode && (code === -2 || message.includes("no common IFD fits the native GPU budget"))) {
      // The replacement run's first pump must not start inside this one: re-plan on a macrotask,
      // unless the host has submitted (or cancelled) since.
      const token = replayToken;
      macrotask(() => {
        if (!token || replayToken?.epoch !== token.epoch || surface.name !== "active") return;
        try {
          fallback(msg, message, { qid: failedQid, camera: liveCamera() });
        } catch (err) {
          retire("abort");
          self.postMessage({ type: "error", message: err.message, qid: failedQid, viewportId: msg.viewportId });
        }
      });
      return;
    }
    if (run.viewed) { dropAllTiles("run failed"); requestDraw(); }
    self.postMessage({ type: "error", message, qid: failedQid, viewportId: msg.viewportId });
  }

  // While a manifest installs across turns, keep the network busy: zero-budget
  // polls only hand out Fetch/Cancel (and failures), never strips or decoding.
  function dispatchOnly() {
    while (run.active) {
      const start = performance.now();
      const rec = abi.poll(0);
      const code = rec.code;
      slice.charge(performance.now() - start);
      if (code === 1) issueFetch(rec);
      else if (code === 5) cancelFetch(rec);
      else if (code < 0) failRun(code, rec);
      else break;
    }
  }

  // A real GL allocation failure (out of memory, tile beyond MAX_TEXTURE_SIZE) is terminal for
  // the run: Failed, then the tiles of the half-installed view are dropped on both sides of the
  // ledger and the error is reported with the failed query. Nothing retries or re-plans.
  function failAllocation(err) {
    if (run.live) run.to("failed", { message: err.message });
    retire("abort");
    dropAllTiles("allocation failed");
    requestDraw();
    self.postMessage({ type: "error", message: err.message, qid, viewportId: msg.viewportId, gpu: true });
  }

  const pump = () => {
    try {
      pumpOnce();
    } catch (err) {
      if (gl?.isContextLost?.() === true) return;
      if (err instanceof GpuAllocationError) return failAllocation(err);
      retire("abort"); // the engine's Cancelled terminal ends the run
      if (run.viewed) {
        dropAllTiles("run error");
        requestDraw();
      }
      self.postMessage({ type: "error", message: err.message, qid, viewportId: msg.viewportId });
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
async function startFetch(fetchId, sourceId, offset, len, noStore, measureNetwork) {
  const url = abi.sourceUrl(sourceId);
  const ctrl = new AbortController();
  const { headerMs, idleMs } = fetchTimeouts;
  let timedOut = null;
  const expire = (error) => { timedOut = error; ctrl.abort(error); };
  const stale = () => ctrl.signal.aborted && !timedOut;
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
    try {
      abi.responseBegin(fetchId, resp.status, crStart);
    } catch (err) {
      if (!(err instanceof AbiError)) throw err;
      cause = resp.status === 200
        ? "HTTP 200: the server ignored the Range header"
        : resp.status !== 206 ? `HTTP ${resp.status} ${resp.statusText}`.trim() : err.message || "Range response rejected";
      throw Error("Range response rejected");
    }

    current.pump?.(); // Headers can release sibling ranges while the first body streams.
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
        const owned = abi.foregroundBytes(fetchId, available);
        const run = owned ? current : null;
        if (run && !run.measureNetwork) measure = false;
        if (run) {
          await run.waitForSlice();
          if (stale()) return;
          if (current !== run) continue;
        } else {
          // Background (retained) bytes decode too: keep them inside frame slices.
          while (slice.exhausted) await slice.turn();
          if (stale()) return;
        }
        const n = run ? Math.min(owned, run.maxSlice) : available;
        new Uint8Array(memory.buffer, ingestPtr, n).set(value.subarray(pos, pos + n));
        const ingestStart = performance.now();
        const ok = wasm.rg_ingest_bytes(abi.handle, fetchId, ingestPtr, n);
        const ingestMs = performance.now() - ingestStart;
        wasmCpuMs += ingestMs;
        slice.charge(ingestMs);
        if (ok !== 0) { cause = "range decode failed: " + (abi.ingestError() || "invalid block data"); throw Error(cause); }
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
    if (observeProto(url, entry ?? latestEntry(href.href))) configureTransport(url, sourceId);
    const sample = measure && networkSample(entry, href.origin === self.location.origin,
      started, headersAt, performance.now(), noStore);
    if (sample && sample.rtt > 0 && sample.end > sample.start) {
      abi.observeFetch(fetchId, sample.rtt, sample.start, sample.end);
    }
    abi.fetchEnd(fetchId, true);
    current.pump?.();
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
    current.pump?.();
  } finally {
    if (ticket) timings.release(ticket);
    // A replacement engine may already have issued this numeric ID again.
    if (activeControllers.get(fetchId) === ctrl) activeControllers.delete(fetchId);
  }
}
