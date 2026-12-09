// Rastergeist raw-WASM Web Worker host (zero wasm-bindgen, zero frameworks).
// Supports both aligned queries (`run`) and continuous Web Mercator EPSG:3857 slippy-map
// queries (`viewport3857` / `xyzTile`) with dual-texture WebGL2 compositing (no blank flashes
// on pan/zoom, instant 60fps camera transforms while new patches stream in!).

import { NativeRenderer } from "./gl_native.js";
import { networkSample, timingTracker } from "./fetch_timing.mjs";
import { createTexture, GpuAllocationError, linkProgram, GpuLedger, PAN_TELEMETRY_IDLE } from "./gl_native.js";
import { RelayForwarder } from "./relay.js";
import {
  DEFAULT_HEADER_TIMEOUT_MS, DEFAULT_IDLE_TIMEOUT_MS, DEFAULT_SLICE_MS, DEFAULT_WATCHDOG_MS,
  FetchTimeoutError, FrameSlice, PaceGate, deadline,
} from "./scheduler.js";
import { SCALES, TAP_LEVELS, initialQuality, reduceQuality } from "./quality.js";
import { FrameClock } from "./frame_clock.js";
import { Patches } from "./patches.js";
import { Abi, AbiError } from "./abi.js";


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
//   Idle | Planning | Installing { job } | Streaming { gated } | Done { sketch } | Failed
//   | Superseded | Cancelled, with kind "render" | "probe" and the engine's qid.
const TERMINAL = new Set(["done", "failed", "superseded", "cancelled"]);
class Run {
  constructor(kind = "render", qid = 0, state = "planning") {
    this.kind = kind;
    this.qid = qid;
    this.state = state;
    this.job = null;       // Installing: incremental manifest installation
    this.gated = false;    // Streaming: upload backpressure is closed
    this.sketch = null;    // Done: the query's sketch summary, if any
    this.view = null;      // qid of the NativeView once seen
    this.message = "";     // Failed: the engine's message
    this.steps = { credit: 0, waiters: [] }; // slowMo "step" pacing credits
    this.turn = null;      // a pending next-turn pump
    this.onEnd = null;     // called once with the terminal state
  }
  get live() { return this.state === "planning" || this.state === "installing" || this.state === "streaming"; }
  get viewed() { return this.view !== null; }
  // Move to `state`, merging `data`. A terminal state is final; re-entering the same state
  // only updates its data (e.g. Done's sketch, read after the terminal poll record).
  to(state, data) {
    if (state !== this.state && !this.live) throw Error(`illegal Run transition ${this.state} -> ${state}`);
    const ending = TERMINAL.has(state) && state !== this.state;
    this.state = state;
    if (testHooks) runLog.push({ kind: this.kind, qid: this.qid, state });
    if (data) Object.assign(this, data);
    if (ending) {
      this.gated = false;
      this.steps.credit = 0;
      for (const wake of this.steps.waiters.splice(0)) wake();
      this.onEnd?.(state);
    }
    return this;
  }
  ungate() { if (this.live && this.gated) this.to("streaming", { gated: false }); }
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

let native = null;
let nativeMode = false;
let lastQuery = null;
let submittedQid = 0; // engine QueryId of the latest accepted render submission
// During a nearest -> bilinear repair, keep drawing the last seamless nearest frame
// until the gutter donors Rust omitted under nearest sampling have been uploaded.
let waitingForFilterDonors = false;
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
  // `lastQuery` stays the single record of what to replay: a submit or cancel while hidden updates it.
  return { name: "hidden", under, get resumeQuery() { return lastQuery; } };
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
  // The pan cache ring is optional and yields to the drawable and the tiles: leave it
  // out of the free budget (the renderer re-fits or drops it at the new size).
  const free = Math.min(maxDrawable, byteCap - (ledger.bytes - bufferBytes - (native?.panCacheBytes ?? 0)));
  const scale = Math.min(base * SCALES[governor.level], fitScale(fullWidth, fullHeight, free / 8));
  const width = snap(Math.max(1, Math.floor(fullWidth * scale)), fullWidth);
  const height = snap(Math.max(1, Math.floor(fullHeight * scale)), fullHeight);
  // Hysteresis: streaming tiles move the free budget by a few bytes per strip.
  // Shrink as soon as the budget or quality level requires it; grow only for a
  // real gain or back to the exact full size, so a load does not reallocate
  // the drawing buffer on every frame.
  const shrink = width < canvas.width || height < canvas.height;
  const full = width === fullWidth && height === fullHeight;
  if (!shrink && !full && width * height < canvas.width * canvas.height * GROW_MARGIN ** 2) return;
  resize(width, height);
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
  let frame;
  // Once panning stops, the next frame draws the exact camera (see clock.armSettle).
  const exact = clock.takeSettle(), repaint = repaintDue;
  repaintDue = false;
  try {
    frame = native.draw(curBounds, canvas.width, canvas.height, meshOverlay, { exact, repaint });
  } finally {
    if (query) {
      gl.endQuery(timerExt.TIME_ELAPSED_EXT);
      queries.push({ query, qualityLevel: governor.level, upload: uploadWork, cpu: performance.now() - start,
        cheap: frame?.kind === "pan" });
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
    cheap: frame.kind === "pan",
  });
  clock.lastStart = start;
  if (clock.takePan()) previewMs = lastDrawMs;
  if (clock.takeLabels(start)) {
    self.postMessage({ type: "manifestLabels", labels: frame.labels });
  } else if (!flashing && meshOverlay) {
    clock.deferLabels(start, () => { if (generation === epoch) requestDraw(); });
  }
  if (flashing) requestDraw();
  // Idle: restore full quality (see the "idle" quality event).
  clock.armIdle(governor.level && !flashing ? () => {
    if (generation === epoch && nativeMode && native && !clock.pending) govern({ type: "idle" });
  } : null);
}


function liveCounters() {
  const s = abi.nativeStats();
  // Incremental pan (Rust-owned): tiles satisfied by resident textures, the subset hidden
  // under valid resident pixels of higher scenes, and partial rows retained across views.
  const resident = abi.residentStats();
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
    resident: native?.tiles.size ?? 0,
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
      if (typeof ex.rg_abi_version === "function" && ex.rg_abi_version() !== 2) {
        throw new Error(`WASM ABI mismatch: expected 2, got ${ex.rg_abi_version()}`);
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

// Quiesce the current run's host side before the engine ends or replaces it: finish an
// interrupted manifest installation so the renderer's tile set and draw list stay consistent
// for the next query (rare: a retire mid-install), settle streaming tiles, open the pace gate.
// The run itself ends only on the session's terminal event.
function settleRun() {
  const run = current;
  const job = run.job;
  run.job = null;
  if (job) {
    try {
      for (const _ of job);
    } catch {
      native?.clear();
    }
  }
  // Which streamed tiles count as complete is Rust's call: it reads the engine's completed set.
  if (native?.streaming) native.streaming = false;
  run.releaseGate?.();
  if (!run.live) current = idleRun();
}

// Replace the active run, keeping its in-flight GETs for the next submission to adopt.
function supersedeActive() {
  settleRun();
  if (abi?.handle) abi.supersedeActive();
}

function abortActive() {
  settleRun();
  for (const ctrl of activeControllers.values()) ctrl.abort();
  activeControllers.clear();
  if (abi?.handle) abi.cancelActive();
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
  const mosaic = lastQuery?.type === "nativeMosaic3857";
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
  const gpu = nativeMode && native && contextOf().name === "active" ? native.lookup(x, y) : null;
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
    settleRun();
    const srcIds = sources.map((url) => resolveSource(url, msg.sourceRevision));
    sources.forEach((url, i) => configureTransport(url, srcIds[i]));
    const run = current = new Run("probe", abi.submit("probe", { sources: srcIds }));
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
      if (!run.live) return;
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
            abortActive();
            break;
          } else {
            throw Error(`unexpected probe poll code ${code}`);
          }
        }
      } catch (err) {
        if (run.live) {
          run.error = err.message; // reported by the Cancelled terminal
          abortActive();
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

// A nearest-sampled mosaic plan may omit lower tiles that only a bilinear filter would read
// (gutter donors under resident pixels). After a restyle to bilinear, replan the same view
// once Rust reports such an omission. Reuses the render id, textures and engine cache.
function refreshMosaicFilter() {
  if (lastQuery?.type !== "nativeMosaic3857" || !(native instanceof NativeRenderer) || !native.bilinear ||
      !abi?.handle || !abi.residentStats().filterRefresh) {
    return false;
  }
  void submit({ ...lastQuery, coldReload: false, forceReplay: false }, true);
  return true;
}

async function submit(msg, filterUpgrade = false) {
  lastQuery = msg;
  const context = contextOf();
  if (context.name === "failed") {
    // A successful restore replays `lastQuery`, so nothing else is left to do here.
    if (context.retryOnSubmit) requestRestore(false);
    else reportContext("failed", context.reason);
    return;
  }
  // A suspended relay only records the query: `relayResync` restarts it.
  if (surface.name !== "active" || relay?.suspended) return;
  const epoch = generation;
  try {
    if (!wasm) await ensureWasm();
    if (msg !== lastQuery || epoch !== generation || relay?.suspended) return;
    if (NATIVE_TYPES.includes(msg.type) && capabilities.reason) {
      fallback(msg, capabilities.reason);
    } else runQuery(msg, filterUpgrade);
  } catch (err) {
    if (msg !== lastQuery || epoch !== generation) return;
    abortActive();
    self.postMessage({ type: "error", message: err.message, qid: 0, viewportId: msg.viewportId });
  }
}

// `qid` is the engine query the report concerns, or 0 if none was submitted.
function fallback(msg, reason, qid = 0) {
  const stamp = { qid, viewportId: msg.viewportId };
  if (relay) {
    // Screen patches need a worker-owned canvas; a relayed host has none.
    self.postMessage({ type: "error", message: reason, fallback: true, ...stamp });
    return;
  }
  // Screen Patches composite one source set; a mosaic has no patch fallback.
  if (msg.type === "nativeMosaic3857") {
    abortActive();
    self.postMessage({ type: "error", message: "Native mosaic unavailable: " + reason, ...stamp });
    return;
  }
  // The retained query is patches from here on: a later restyle or resubmission must not treat it
  // as native. It is mutated in place because submit() compares it by identity. It may carry a
  // newer style than `msg`.
  const patches = { type: "viewport3857", slowMo: "off" };
  const next = { ...(lastQuery ?? msg), ...patches };
  if (lastQuery) Object.assign(lastQuery, patches);
  self.postMessage({ type: "mode", mode: "patches", viewportId: msg.viewportId });
  self.postMessage({ type: "fallback", reason, ...stamp });
  runQuery(next);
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
    if (lastQuery) void submit(lastQuery);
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
    if (relay.inflight <= relay.window) current.onFrame?.();
    return;
  }
  if (relay && msg.type === "relaySuspend") {
    // The host has no context to replay into (and will send no acks). Stop streaming until
    // `relayResync`. Only a render run has a pace gate; a header probe may finish.
    relay.suspended = true;
    if (current.live && current.kind === "render") abortActive();
    return;
  }
  if (relay && msg.type === "relayResync") {
    // The host lost its GPU cache (context loss, replay error). Start a new epoch from
    // an empty mirror so the engine re-emits every visible tile from its warm cache.
    // End the run before clearing: its pump must not upload into the emptied mirror, and
    // settling finishes a half-installed manifest. `resubmit: false` also aborts its fetches.
    if (msg.resubmit === false) abortActive();
    else supersedeActive();
    relay.suspended = false;
    relay.epoch = msg.epoch;
    relay.ops = [];
    relay.transfer = [];
    relay.bytes = relay.inflight = 0;
    if (native) {
      native.clear();
      abi.clearNativeResidency();
      // The host's new renderer starts with an all-zero LUT: forget the uploaded ramp so the
      // next updateStyle() relays the 1024-byte table again (custom palettes always resend).
      native.rampKind = undefined;
    }
    // `resubmit: false` when the host follows up with its own (new-source) query.
    if (msg.resubmit !== false && lastQuery && surface.name === "active") await submit(lastQuery);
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
        if (contextOf().name === "lost") return;
        setContext({ name: "lost" });
        resetFrames();
        abortActive();
        native?.dispose();
        native = null;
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
      self.postMessage({ type: "error", message: "WASM init failed: " + e.message });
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
      abortActive();
      // The ledger tracks only whole-cache drops, so a hidden page releases every tile.
      native?.clear();
      abi.clearNativeResidency();
      patches.release();
    } else {
      const { under, resumeQuery } = surface;
      transition(under);
      if (under.name === "restoring") return restoreContext(under);
      if (under.name === "active" && resumeQuery) await submit(resumeQuery);
    }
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
      clock.expireLabels();
      self.postMessage({ type: "manifestLabels", labels: [] });
      requestDraw();
    }
    self.postMessage({ type: "cancelled", cleared: Boolean(msg.clear) });
    return;
  }
  if (msg.type === "cancelProbe") {
    // A timed-out probe may already have been superseded; never abort anything else.
    if (current.live && current.kind === "probe" && current.seq === msg.seq) abortActive();
    return;
  }
  if (msg.type === "camera") {
    // Reversing while every request is still waiting for headers costs no body
    // progress. Once any response starts, let the replacement match its blocks.
    if (msg.reverseWheel && current.live && current.kind === "render" && activeControllers.size &&
        [...activeControllers.values()].every(ctrl => !ctrl.receivedHeaders)) {
      abortActive();
    }
    clock.markPan(nativeMode);
    clock.cancelSettle();
    if (curBounds && msg.bounds?.every((v, i) => v === curBounds[i])) repaintDue = true;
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
    return;
  }
  if (msg.type === "nativeStyle") {
    // Always answered. `applied` means the retained query now carries this style (drawn now, or
    // on its next resubmission); false means there is no native query to restyle.
    const reply = (applied, extra) => self.postMessage({ type: "nativeStyled", applied, seq: msg.seq,
      qid: submittedQid, viewportId: lastQuery?.viewportId, ...extra });
    if (!NATIVE_TYPES.includes(lastQuery?.type)) return reply(false);
    if (Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "paletteBytes")) {
      lastQuery.paletteBytes = null;
    }
    if (Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "discrete")) {
      lastQuery.discrete = null;
    }
    Object.assign(lastQuery, msg.style);
    let drawn = { bins: null, rampColors, styleMs: 0, rows: 0, uploads: 0, gets: 0 };
    if (native && surface.name === "active" && nativeMode) {
      try {
        const before = liveCounters(), {httpGets, stripUploads} = totals;
        const start = performance.now();
        updateStyle(waitingForFilterDonors ? { ...lastQuery, resample: 0 } : lastQuery);
        const bins = current.state === "done" && current.sketch ? sketchBins(lastQuery) : null;
        const styleMs = performance.now() - start;
        drawn = { bins, rampColors, styleMs, rows: liveCounters().rows - before.rows,
          uploads: totals.stripUploads - stripUploads, gets: totals.httpGets - httpGets };
      } catch (error) {
        reply(false);
        throw error;
      }
    }
    reply(true, drawn);
    refreshMosaicFilter();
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
    current.step();
    return;
  }
  if (testHooks && msg.type === "runLog") {
    self.postMessage({ type: "runLog", log: runLog.slice(), current: { kind: current.kind, qid: current.qid, state: current.state } });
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
  if (testHooks && msg.type === "readPixels" && (surface.name !== "active" || !nativeMode || !native)) {
    self.postMessage({ type: "pixelsUnavailable", reason: "Native framebuffer unavailable" });
    return;
  }
  if (testHooks && msg.type === "readPixels" && nativeMode && native && surface.name === "active") {
    if (frameCleared) drawFrame(generation, performance.now());
    else native.draw(curBounds, canvas.width, canvas.height, meshOverlay, true);
    const pixels = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    self.postMessage({
      type: "pixels",
      glError: gl.getError(),
      pixels,
      width: canvas.width,
      height: canvas.height,
      bounds: curBounds,
      counters: liveCounters(), totals,
      activeControllers: activeControllers.size,
      tiles: native.visible.filter(Boolean).map((t) => ({ key: t.key, rows: t.readyRows })),
    }, [pixels.buffer]);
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

function runQuery(msg, filterUpgrade = false) {
  waitingForFilterDonors = filterUpgrade;
  const slowMo = msg.slowMo ?? "off";
  const cold = Boolean(msg.coldReload);
  const shouldReplay = cold || msg.forceReplay || slowMo !== lastSlow;
  const replaceEngine = cold || (shouldReplay && ["net1", "net02", "step"].includes(slowMo));
  if (replaceEngine) {
    abortActive();
  } else {
    // The submission below supersedes the run (its terminal event); settle the host side now.
    settleRun();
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
    arenaBytes,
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
    native?.clear();
    native?.resetSequence();
  }
  lastSlow = slowMo;
  abi.setDrainingEnabled(slowMo === "off");
  const srcIds = sources.map((url, i) => resolveSource(url, inputs?.[i].revision ?? msg.sourceRevision));
  const bindings = srcIds.flatMap((id, i) => [id, inputs?.[i].band ?? 0]);
  if (nativeMode) {
    if (!gl && !relay) throw Error("Native Mesh requires WebGL2");
    patches.release();
    if (byteCap < 1032) return fallback(msg, "GPU budget cannot fit the native LUT and tile");
    sizeNative();
    try {
      if (!native) {
        native = relay ? new RelayForwarder(relay)
          : new NativeRenderer(gl, createTex, capabilities, ledger, { panCache: true });
        // A new renderer holds no tiles, whatever the engine's ledger still remembers.
        abi.clearNativeResidency();
      }
    } catch (error) {
      capabilities.reason = error.message;
      return fallback(msg, error.message);
    }
    native.byteCap = byteCap;
    native.maxTaps = TAP_LEVELS[governor.level];
    meshOverlay = msg.mesh ?? true;
    if (capabilities.tier !== "desktop") {
      width = Math.max(1, Math.round(width / dpr));
      height = Math.max(1, Math.round(height / dpr));
    }
    curBounds = bounds;
    const exprKey = isRgb
      ? `rgb/${vmin}/${vmax}/${gamma}/${rgbIrBytes.map((b) => b.join(",")).join("|")}`
      : irBytes.join(",");
    if (mosaic) {
      // Mosaic tiles are keyed by their scene's bindings, so scene edits keep residency.
      native.layer("mosaic", exprKey, false);
      let at = 0;
      native.setScenes(mosaic.counts.map((n) => bindings.slice(2 * at, 2 * (at += n)).join(",")));
    } else {
      native.layer(bindings.join(","), exprKey, isRgb);
      native.setScenes(null);
    }
    if (shouldReplay && (cold || slowMo === "paced")) {
      // A forced replay re-renders from scratch: the renderer and the ledger both start empty.
      native.clear();
      abi.clearNativeResidency();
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
    // and its exact non-tile bytes (LUT, drawable); the renderer only executes. The planner's
    // budget is that same cap less the fixed bytes: no safety factor, no retry.
    abi.setNativeGpuBudget(Math.max(1, byteCap - 1024 - 8));
    abi.setNativeResidencyCap(native.byteCap);
    abi.setNativeFixedGpuBytes(native.fixedGpuBytes());
  } else {
    native?.dispose();
    native = null;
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

  let qid = 0;
  if (isRgb) {
    qid = nativeMode
      ? abi.submit("nativeCameraRgb", {
        bindings, bounds, width, height, ir: rgbIrBytes, vmin, vmax, gamma,
      })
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
    const ownsTextures = native instanceof NativeRenderer;
    if (mosaic) {
      qid = abi.submit("nativeMosaic", {
        bindings, counts: mosaic.counts, nScenes: mosaic.counts.length, envelopes: mosaic.envelopes,
        bounds, width, height, ir: irBytes,
      }, { histogram, residentAnalytics: ownsTextures, nearestFilter: ownsTextures && !native.bilinear });
      // The plan keeps the donors bilinear sampling needs. Sample nearest until they arrive.
      if (filterUpgrade) updateStyle({ ...msg, resample: 0 });
    } else if (nativeMode) {
      qid = abi.submit("nativeCamera", {
        bindings, bounds, width, height, ir: irBytes,
      }, { histogram, residentAnalytics: ownsTextures });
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
  const run = current = new Run("render", qid);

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
      if (!run.live) return;
      // A throttled frame clock must not hold this frame's upload budget forever.
      run.ungate();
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
    run.to("streaming", { gated: true });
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
    // Re-check both after every wake: a sibling reader resumed first may have
    // closed the gate or spent the slice again.
    while (run.live) {
      if (run.gated) await gate.wait();
      else if (slice.exhausted) await slice.turn();
      else break;
    }
    if (slowMo === "step" && run.viewed && run.live) {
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
      }
      if (step.done) {
        if (run.live) run.to("streaming", { job: null }); else run.job = null;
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
    if (!run.live || run.gated) return;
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
    while (true) {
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
        const bytes = abi.view();
        run.to("installing", { view: rec.query, job: native.manifestSteps(bytes) });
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
          const work = performance.now() - start;
          slice.charge(work);
          if (!uploaded) continue;
          stripMs += 0.25 * (work - stripMs);
          uploadMs += work;
          frameUploads++;
          if (testHooks && gl) {
            const error = gl.getError();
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
        run.to("done"); // terminal poll record
        if (nativeMode) {
          // Settled: commit and reserve the pan cache ring once at the actual drawable size.
          native.commit(canvas.width, canvas.height);
          if (waitingForFilterDonors) {
            waitingForFilterDonors = false;
            updateStyle(lastQuery);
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
        const resident = abi.residentStats();
        const stats = { ...rec.stats, residentCoveredTilesSkipped: resident.tilesSkipped,
          residentHiddenTiles: resident.hiddenTiles };
        const sketch = nativeMode ? readSketch(msg, rec.query) : null;
        run.to("done", { sketch });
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
    abortActive();
    const message = rec.message || "Engine returned failure state";
    if (nativeMode && (code === -2 || message.includes("no common IFD fits the native GPU budget"))) {
      fallback(msg, message, failedQid);
      return;
    }
    if (run.viewed) { native.clear(); requestDraw(); }
    self.postMessage({ type: "error", message, qid: failedQid, viewportId: msg.viewportId });
  }

  // While a manifest installs across turns, keep the network busy: zero-budget
  // polls only hand out Fetch/Cancel (and failures), never strips or decoding.
  function dispatchOnly() {
    while (run.live) {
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
    abortActive();
    native.clear();
    abi.clearNativeResidency();
    requestDraw();
    self.postMessage({ type: "error", message: err.message, qid, viewportId: msg.viewportId, gpu: true });
  }

  const pump = () => {
    try {
      pumpOnce();
    } catch (err) {
      if (err instanceof GpuAllocationError) return failAllocation(err);
      abortActive(); // the engine's Cancelled terminal ends the run
      if (run.viewed) {
        native.clear();
        requestDraw();
      }
      self.postMessage({ type: "error", message: err.message, qid, viewportId: msg.viewportId });
    }
  };


  const bytesPerMs = throttleMbps > 0 ? throttleMbps * 125 : 0;
  attach(run, {
    pump,
    measureNetwork: slowMo === "off" && !(throttleMbps > 0),
    waitForSlice, releaseGate, gate,
    onFrame() {
      if (gate.open("frame")) {
        run.ungate();
        pump();
      }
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
