// Rastergeist raw-WASM Web Worker host (zero wasm-bindgen, zero frameworks).
// Supports both aligned queries (`run`) and continuous Web Mercator EPSG:3857 slippy-map
// queries (`viewport3857` / `xyzTile`) with dual-texture WebGL2 compositing (no blank flashes
// on pan/zoom, instant 60fps camera transforms while new patches stream in!).
//
// This module is the composition root: it creates one runtime object `rt` per worker
// instance, lets each ./worker/*.js module install its state and functions on it, and
// dispatches worker messages. Modules reach each other's state and functions only via `rt`:
//   worker/engine.js          rg_wasm load + ABI handshake, engine handle, scratch, source IDs
//   worker/context.js         WebGL2 context open / loss / restore, relay mode
//   worker/quality.js         drawable sizing, quality governor, GPU timers, draw floor
//   worker/frame.js           native frame loop, camera, labels, styling, renderer lifecycle
//   worker/patch_renderer.js  legacy Screen Patches (dual-texture / 2D) fallback renderer
//   worker/submit.js          query validation, rg_submit_* selection, fallbacks
//   worker/pump.js            run pump (rg_poll loop), probe, retire / abort
//   worker/fetcher.js         HTTP range fetches, transport hints, deadlines
//   worker/slowmo.js          demo-only slow-mo replay, step credit, throttle
//   worker/test_hooks.js      test-only messages (readPixels, testContextLoss)

import { NativeRenderer } from "./gl_native.js";
import { relayRendererClass } from "./relay.js";
import { createCodecRegistry, fetchModule } from "./codecs.js";
import { createContext } from "./worker/context.js";
import { createEngine } from "./worker/engine.js";
import { createFetcher } from "./worker/fetcher.js";
import { createFrame } from "./worker/frame.js";
import { createPatchRenderer } from "./worker/patch_renderer.js";
import { createPump } from "./worker/pump.js";
import { createQuality } from "./worker/quality.js";
import { createSlowMo } from "./worker/slowmo.js";
import { createSubmit, NATIVE_TYPES } from "./worker/submit.js";
import { createTestHooks } from "./worker/test_hooks.js";

// Per-instance worker runtime: every module's shared state and functions.
// Renderer classes are injected here so every module uses this module's
// gl_native.js instance (the Pages build versions its import).
const rt = {
  NativeRenderer,
  RelayRenderer: relayRendererClass(NativeRenderer),
};

// Optional codec modules (blosc.wasm, ...) are fetched on first use, never with rg_wasm.wasm.
const codecs = createCodecRegistry({ load: fetchModule });

createEngine(rt);
createContext(rt);
createPatchRenderer(rt);
createFrame(rt);
createQuality(rt);
createPump(rt);
createFetcher(rt);
createSlowMo(rt);
createTestHooks(rt);
createSubmit(rt);

self.onmessage = async (ev) => {
  // Every message handler starts a fresh event-loop turn.
  rt.slice.newTurn();
  const msg = ev.data;
  if (msg.type === "init" && msg.relay) {
    rt.testHooks = !!msg.testHooks;
    try {
      rt.initRelay(msg);
      await rt.ensureWasm();
    } catch (e) {
      self.postMessage({ type: "error", message: "Relay init failed: " + e.message });
      return;
    }
    rt.reportReady("ready");
    return;
  }
  if (rt.relay && msg.type === "relayAck") {
    if (msg.epoch !== rt.relay.epoch) return;
    rt.relay.inflight = Math.max(0, rt.relay.inflight - (msg.bytes ?? 0));
    if (rt.relay.inflight <= rt.relay.window) rt.currentRun?.onFrame?.();
    return;
  }
  if (rt.relay && msg.type === "relayResync") {
    // The host lost its GPU cache (context loss, replay error). Start a new epoch from
    // an empty mirror so the engine re-emits every visible tile from its warm cache.
    rt.relay.epoch = msg.epoch;
    rt.relay.ops = [];
    rt.relay.transfer = [];
    rt.relay.bytes = rt.relay.inflight = 0;
    if (rt.native) {
      rt.native.clear();
      // The host's new renderer starts with an all-zero LUT: forget the uploaded ramp so the
      // next updateStyle() relays the 1024-byte table again (custom palettes always resend).
      rt.native.rampKind = undefined;
    }
    // `resubmit: false` when the host follows up with its own (new-source) query.
    if (msg.resubmit !== false && rt.lastQuery && rt.contextState === "active") await rt.submit(rt.lastQuery, { camera: rt.replayCamera() });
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
    rt.canvas = msg.canvas;
    rt.testHooks = !!msg.testHooks;
    try {
      rt.deviceProfile = msg.deviceProfile;
      rt.openContext();
    } catch (e) {
      self.postMessage({ type: "error", message: "WebGL2 init failed: " + e.message });
      return;
    }
    if (!rt.gl) {
      rt.ctx2d = rt.canvas.getContext("2d");
    }
    if (rt.gl) {
      rt.canvas.addEventListener("webglcontextlost", (event) => rt.onContextLost(event));
      rt.canvas.addEventListener("webglcontextrestored", () => rt.onContextRestored());
    }
    try {
      await rt.ensureWasm();
    } catch (e) {
      self.postMessage({ type: "error", message: "Init failed: " + (e?.message || e) });
      return;
    }
    rt.reportReady("ready");
    return;
  }
  if (msg.type === "visibility") {
    if (rt.hidden === Boolean(msg.hidden)) return;
    rt.hidden = Boolean(msg.hidden);
    if (!rt.hidden && rt.restorePending) return rt.restoreContext();
    if (rt.contextState !== "active") return;
    if (rt.hidden) {
      rt.generation++;
      rt.resetFrames();
      rt.abortActive();
      rt.native?.trim(rt.curBounds);
      rt.releasePatchTextures();
    } else if (rt.lastQuery) await rt.submit(rt.lastQuery, { camera: rt.replayCamera() });
    return;
  }
  if (msg.type === "cancel") {
    rt.lastQuery = null;
    rt.abortActive();
    if (msg.clear) {
      // Blank the display and labels but keep resident tiles: the next
      // render of the same area is still warm (no refetch, no reupload).
      rt.frameCleared = true;
      rt.native?.releasePan("clear");
      rt.labelsDue = 0;
      rt.retractLabels();
      rt.requestDraw();
    }
    self.postMessage({ type: "cancelled", cleared: Boolean(msg.clear) });
    return;
  }
  if (msg.type === "camera") {
    // Reversing while every request is still waiting for headers costs no body
    // progress. Once any response starts, let the replacement match its blocks.
    if (msg.reverseWheel && rt.currentRun && rt.activeControllers.size &&
        [...rt.activeControllers.values()].every(ctrl => !ctrl.receivedHeaders)) {
      rt.abortActive();
    }
    rt.cancelSettle();
    if (rt.curBounds && msg.bounds?.every((v, i) => v === rt.curBounds[i])) rt.repaintDue = true;
    // Merge only what this message applies: a pan without a (nonzero) size
    // keeps the last size, exactly as applyCamera() does.
    rt.movedCamera = { ...rt.movedCamera, bounds: msg.bounds };
    if (msg.width && msg.height) {
      Object.assign(rt.movedCamera, { width: msg.width, height: msg.height });
      if (msg.dpr) rt.movedCamera.dpr = msg.dpr;
    }
    rt.applyCamera(msg);
    return;
  }
  if (msg.type === "nativeStyle") {
    if (NATIVE_TYPES.includes(rt.lastQuery?.type)) {
      if (Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "paletteBytes")) {
        rt.lastQuery.paletteBytes = null;
      }
      if (Object.hasOwn(msg.style, "rampKind") && !Object.hasOwn(msg.style, "discrete")) {
        rt.lastQuery.discrete = null;
      }
      Object.assign(rt.lastQuery, msg.style);
      if (rt.native && rt.contextState === "active" && !rt.hidden && rt.nativeMode) {
        const before = rt.liveCounters(), {httpGets, stripUploads} = rt.totals;
        const start = performance.now();
        rt.updateStyle(rt.waitingForFilterDonors ? { ...rt.lastQuery, resample: 0 } : rt.lastQuery);
        const bins = rt.sketchReady ? rt.sketchBins(rt.lastQuery) : null;
        const styleMs = performance.now() - start;
        self.postMessage({ type: "nativeStyled", bins, rampColors: rt.rampColors, styleMs, viewportId: rt.lastQuery.viewportId, rows: rt.liveCounters().rows - before.rows,
          uploads: rt.totals.stripUploads - stripUploads, gets: rt.totals.httpGets - httpGets });
        rt.refreshMosaicFilter();
      }
    }
    return;
  }
  if (msg.type === "mesh") {
    if (rt.lastQuery) rt.lastQuery.mesh = msg.enabled;
    rt.meshOverlay = msg.enabled;
    rt.requestDraw();
    return;
  }
  if (msg.type === "inspect") {
    self.postMessage({ type: "inspected", seq: msg.seq, x: msg.x, y: msg.y, ...rt.inspectAt(msg.x, msg.y) });
    return;
  }
  if (msg.type === "probe") {
    await rt.probe(msg);
    return;
  }
  if (msg.type === "netStep") {
    rt.netStep();
    return;
  }
  if (rt.testHooks && rt.handleTestHook(msg)) return;
  if (rt.relay && msg.type === "nativeMosaic3857") {
    // A relayed host draws at its own resolution, so the worker cannot hold
    // a mosaic's coverage floor (rg_geo::MOSAIC_MIN_DRAW_FRACTION) there.
    self.postMessage({ type: "error", message: "Native mosaics are not supported in relay mode" });
    return;
  }
  if (["run", "viewport3857", "xyzTile", ...NATIVE_TYPES].includes(msg.type)) {
    await rt.submit(msg);
  }
};
