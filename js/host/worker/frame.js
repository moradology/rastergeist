// Worker host: the native frame loop. Schedules and draws frames of the native
// renderer, settles pan-cache frames, publishes labels, applies camera moves
// and styles, and owns the native renderer's lifecycle (clear, dispose).

import { readNativeStats } from "../wasm_abi.js";
import { PAN_TELEMETRY_IDLE } from "../gl_native.js";

// Pan-cache settle: a pan frame snapped to whole pixels shows the camera up to half a
// pixel off. SETTLE_MS after the last camera move, one exact frame re-anchors it.
const SETTLE_MS = 100;

// Install the frame loop on the worker runtime `rt`.
export function createFrame(rt) {
  rt.curBounds = null;   // active camera [minX, minY, maxX, maxY]

  rt.native = null;
  rt.rampColors = [];
  // Whether the last frame painted mosaic tiles. GPU inspection answers only
  // for what is on screen.
  rt.lastPainted = false;
  // Whether the last published labels were for painted tiles.
  rt.labelsPainted = false;
  function retractLabels() {
    rt.labelsPainted = false;
    self.postMessage({ type: "manifestLabels", labels: [] });
  }
  // `options` as for NativeRenderer.draw (`true` = exact). Below the floor the
  // renderer paints at most the coarse preview, bypassing its pan cache. Such a
  // frame is not painted for inspection or labels (meetsFloor() is false).
  function drawNative(options = {}) {
    const opts = options === true ? { exact: true } : options;
    rt.holdFallbackFloor();
    return rt.native.draw(rt.curBounds, rt.canvas.width, rt.canvas.height, rt.meshOverlay, { ...opts, paint: rt.paintMode(), previewView: rt.previewView });
  }
  // Drop the displayed mosaic tiles, and with them their floor.
  function clearMosaic() {
    rt.native?.clear();
    rt.displayedPlan = null;
    rt.viewPlans.clear();
    rt.lastPainted = false;
  }
  // Release the native renderer and everything it holds. A frame without a
  // renderer posts no labels, so retract the last published ones here (a lost
  // context reports itself instead, and its restore republishes them).
  function disposeNative(retract = true) {
    rt.lastPainted = false;
    if (rt.native) {
      rt.native.dispose();
      rt.native = null;
      if (retract) retractLabels();
    }
    rt.displayedPlan = rt.pendingPlan = null;
    rt.viewPlans.clear();
  }
  // The camera that camera messages have moved to since the last submit. A
  // replay (budget retry, visibility, context restore) plans the submitted view
  // but must not rewind what is displayed.
  function liveCamera() {
    return rt.nativeMode && rt.curBounds ? { bounds: rt.curBounds, width: rt.fullWidth, height: rt.fullHeight, dpr: rt.dpr } : null;
  }
  // Camera messages received since the host's last submit, merged. A replay
  // (visibility, context restore) of that submit shows this view; a newer
  // submit brings its own and resets it.
  rt.movedCamera = null;
  function replayCamera() {
    return rt.movedCamera;
  }
  // Clear what a preserved drawing buffer still shows once nothing is drawn.
  function clearDrawable() {
    if (!rt.gl || rt.contextState !== "active") return;
    rt.gl.bindFramebuffer(rt.gl.FRAMEBUFFER, null);
    rt.gl.disable(rt.gl.SCISSOR_TEST);
    rt.gl.viewport(0, 0, rt.canvas.width, rt.canvas.height);
    rt.gl.clearColor(0.043, 0.059, 0.090, 1);
    rt.gl.clear(rt.gl.COLOR_BUFFER_BIT);
  }
  let frameId, labelTimer;

  rt.meshOverlay = true;
  let framePending = false;
  rt.labelsDue = 0;
  let lastDrawMs = 0;
  let panDrawPending = false;
  let settleTimer = 0, settleDue = false;
  // A camera message that re-sends the current camera asks for a full repaint (other
  // redraws of an unchanged camera re-present the pan cache).
  rt.repaintDue = false;
  let previewMs = 0;
  // Set by `cancel({ clear: true })`: frames draw only the background until the next render.
  rt.frameCleared = false;
  function scheduleSettle(epoch) {
    if (settleTimer) return;
    settleTimer = setTimeout(() => {
      settleTimer = 0;
      // An exact frame since (e.g. a readback) may already have settled the view.
      if (rt.generation !== epoch || !rt.nativeMode || !rt.native?.frame.snapped) return;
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
    rt.repaintDue = false;
    if (framePending) globalThis.cancelAnimationFrame?.(frameId);
    framePending = false;
    clearTimeout(labelTimer);
    clearTimeout(rt.idleTimer);
    rt.frameUploads = rt.uploadMs = rt.stripMs = rt.labelsDue = 0;
    rt.fastFrames = rt.slowFrames = rt.level = 0;
    rt.frameMs = 16;
    rt.qualityChanged = false;
    rt.intervals.length = 0;
    rt.vsync = 1000 / 60;
    rt.discardQueries();
    rt.lastFrameStart = rt.lastFrameEnd = -Infinity;
    panDrawPending = false;
  }

  function requestDraw() {
    if (rt.relay) return; // The host schedules its own frames when relayed ops arrive.
    if (framePending || rt.contextState !== "active" || rt.hidden) return;
    framePending = true;
    const epoch = rt.generation, requested = performance.now();
    frameId = requestAnimationFrame(() => {
      // A stale-generation callback belongs to a retired frame clock:
      // resetFrames() already cleared `framePending`, and the new generation may
      // have requested its own frame since. Touch neither that flag nor the
      // new run's PaceGate.
      if (epoch !== rt.generation) return;
      rt.slice.newTurn();
      // Clear before drawing: an early return or a throwing draw must not leave
      // the frame clock parked, or every later requestDraw() becomes a no-op.
      framePending = false;
      try {
        if (rt.contextState !== "active" || rt.hidden) return;
        drawFrame(epoch, requested);
      } catch (error) {
        // Report and keep the frame loop and ingestion alive; the next frame retries.
        self.postMessage({ type: "renderError", message: error?.message ?? String(error), generation: rt.generation });
      } finally {
        // A frame opportunity always releases upload backpressure (PaceGate).
        rt.currentRun?.onFrame?.();
        rt.lastFrameEnd = performance.now();
      }
    });
  }

  function drawFrame(epoch, requested) {
    const uploadWork = rt.uploadMs;
    rt.uploadMs = rt.frameUploads = 0;
    if (rt.frameCleared) {
      rt.lastPainted = false;
      if (rt.gl) {
        rt.gl.bindFramebuffer(rt.gl.FRAMEBUFFER, null);
        rt.gl.viewport(0, 0, rt.canvas.width, rt.canvas.height);
        rt.gl.clearColor(0.043, 0.059, 0.090, 1);
        rt.gl.clear(rt.gl.COLOR_BUFFER_BIT);
      } else if (rt.ctx2d) {
        rt.ctx2d.fillStyle = "#0b0f17";
        rt.ctx2d.fillRect(0, 0, rt.canvas.width, rt.canvas.height);
      }
      return;
    }
    if (!rt.nativeMode || !rt.native || !rt.curBounds) {
      if (rt.gl && (rt.frontBounds || rt.backBounds)) rt.presentFrame(false);
      return;
    }
    // Mid-install the previous draw list may reference evicted tiles. The
    // drawing buffer is preserved, so the last frame stays on screen; the
    // installer requests a frame when it completes.
    if (rt.native.installing) return;
    rt.pollGpuTime();
    rt.sizeNative();
    if (rt.qualityChanged) {
      rt.qualityChanged = false;
      self.postMessage({ type: "quality", gpuBudgetBytes: rt.byteCap, ...rt.quality() });
    }
    const start = performance.now();
    const query = rt.timerExt && rt.queries.length < 4 ? rt.gl.createQuery() : null;
    if (query) rt.gl.beginQuery(rt.timerExt.TIME_ELAPSED_EXT, query);
    let frame, painted;
    // Once panning stops, the next frame draws the exact camera (see scheduleSettle).
    const exact = settleDue, repaint = rt.repaintDue;
    settleDue = rt.repaintDue = false;
    try {
      painted = rt.meetsFloor();
      // Crossing the floor either way republishes labels at once.
      if (painted !== rt.labelsPainted) rt.labelsDue = 0;
      rt.lastPainted = false;
      frame = drawNative({ exact, repaint });
      rt.lastPainted = painted;
    } finally {
      if (query) {
        rt.gl.endQuery(rt.timerExt.TIME_ELAPSED_EXT);
        rt.queries.push({ query, qualityLevel: rt.level, upload: uploadWork, cpu: performance.now() - start,
          cheap: frame?.kind === "pan" || frame?.kind === "floor" });
      }
    }
    const { flashing } = frame;
    if (frame.snapped) scheduleSettle(epoch);
    lastDrawMs = performance.now() - start;
    const work = lastDrawMs + uploadWork, interval = start - rt.lastFrameStart;
    const backlogged = requested <= rt.lastFrameEnd + rt.vsync && interval < 250;
    if (rt.level === 0 && backlogged && interval >= 5 && interval <= 35 && work < 0.9 * interval) {
      if (rt.intervals.length === 9) rt.intervals.shift();
      rt.intervals.push(interval);
      rt.vsync = rt.intervals.toSorted((a, b) => a - b)[rt.intervals.length >> 1];
    }
    if (!rt.timerExt) {
      // A queued redraw can reveal asynchronous GPU backpressure. Exclude
      // the time before the request and require a missed display interval.
      const wait = Math.min(interval, start - requested);
      const delayed = backlogged && wait > 1.25 * rt.vsync && (rt.intervals.length >= 3 || wait > 42);
      rt.observeFrame(Math.max(work, delayed ? wait : 0), rt.vsync, frame.kind === "pan" || frame.kind === "floor");
    }
    rt.lastFrameStart = start;
    if (panDrawPending) {
      previewMs = lastDrawMs;
      panDrawPending = false;
    }
    if (start >= rt.labelsDue) {
      rt.labelsDue = start + 100;
      rt.labelsPainted = painted;
      self.postMessage({ type: "manifestLabels", labels: painted ? frame.labels : [] });
    } else if (!flashing && rt.meshOverlay) {
      clearTimeout(labelTimer);
      labelTimer = setTimeout(() => { if (rt.generation === epoch) requestDraw(); }, rt.labelsDue - start + 1);
    }
    if (flashing) requestDraw();
    clearTimeout(rt.idleTimer);
    if (rt.level && !flashing) {
      // Idle: restore full quality in one step, so the drawing buffer is
      // reallocated once instead of once per level every 500 ms.
      rt.idleTimer = setTimeout(() => {
        if (rt.generation === epoch && rt.nativeMode && rt.native && !rt.hidden && !framePending) rt.setLevel(0);
      }, 500);
    }
  }

  function liveCounters() {
    rt.wasm.rg_native_stats(rt.handle, rt.statsPtr);
    const s = readNativeStats(rt.memory, rt.statsPtr);
    return {
      warpCalls: s[0],
      warpPx: s[1],
      visible: s[3],
      strips: s[5],
      rows: s[6] + (rt.native?.retainedRows ?? 0),
      retainedRows: rt.native?.retainedRows ?? 0,
      verts: s[7],
      error: s[9] / 1e6,
      firstBytes: s[10],
      blockLen: s[11],
      resident: rt.native?.tiles.size ?? 0,
      residentCoveredTilesSkipped: rt.wasm.rg_resident_tiles_skipped(rt.handle),
      residentHiddenTiles: rt.wasm.rg_resident_hidden_tiles(rt.handle),
      gpuBytes: rt.ledger.bytes, peakGpuBytes: rt.ledger.peak, gpuBudgetBytes: rt.byteCap,
      generation: rt.generation, ...rt.quality(),
      lookupBytes: rt.native?.cpuBytes ?? 0,
      cells: rt.native?.cells,
      drawMs: previewMs,
      wasmCpuMs: rt.wasmCpuMs,
      sliceYields: rt.slice.yields, maxTurnMs: rt.slice.maxTurnMs, resizes: rt.resizes,
      // GPU pan cache: ring-shifted frames, full redraws, saved shading area, ring bytes.
      ...(rt.native ? rt.native.panTelemetry() : PAN_TELEMETRY_IDLE),
    };
  }

  function updateStyle({ vmin, vmax, resample = 1, rampKind, paletteBytes = null, discrete = null, rgbIrBytes = null }) {
    let ptr = 0;
    try {
      if (rgbIrBytes) {
        rt.native.style(vmin, vmax, resample === 1, null, false);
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
        rt.native.rampKind = -1;
      } else if (rampKind !== rt.native.rampKind) {
        ptr = rt.wasm.rg_alloc(1024);
        if (!ptr || rt.wasm.rg_ramp_lut(rampKind, ptr) !== 1024) throw Error("Invalid native color ramp");
        lut = new Uint8Array(rt.memory.buffer, ptr, 1024);
        rt.native.rampKind = rampKind;
      }
      if (lut) {
        // Sample 64 LUT entries for the HUD sparkline, one per 1/64 of the stretch.
        rt.rampColors = Array.from({ length: 64 }, (_, i) => {
          const offset = 4 * (4 * i + 2);
          return `rgb(${lut[offset]} ${lut[offset + 1]} ${lut[offset + 2]})`;
        });
      }
      rt.native.style(vmin, vmax, resample === 1 && !isDiscrete, lut, isDiscrete);
      requestDraw();
    } finally {
      if (ptr) rt.wasm.rg_free(ptr, 1024);
    }
  }
  // Value @ cursor: the exact drawn R32UI texel (native GPU mode, scalar layers) plus the engine
  // readout. Pure reads: no draw is requested and no query is touched.
  function inspectAt(x, y) {
    // Inspection answers for the frame on screen: none after a clear, a resize or
    // a below-floor frame (background or coarse preview), and none mid-install
    // (nothing is drawn then).
    const gpu = rt.nativeMode && rt.native && rt.contextState === "active" && !rt.frameCleared && !rt.native.installing &&
      rt.lastPainted ? rt.native.lookup(x, y) : null;
    // A fallback texel belongs to an earlier plan; the engine answers for the current one.
    return { gpu, exact: gpu?.fallback ? null : rt.exactAt(x, y) };
  }

  function applyCamera(msg) {
    panDrawPending = rt.nativeMode;
    rt.curBounds = msg.bounds;
    if (msg.width && msg.height) {
      if (rt.nativeMode) {
        rt.fullWidth = msg.width;
        rt.fullHeight = msg.height;
        rt.dpr = Math.max(1, msg.dpr ?? rt.dpr);
      } else if (rt.gl && rt.contextState === "active" && !rt.hidden) {
        const scale = rt.fitScale(msg.width, msg.height, (rt.byteCap - rt.glTexW * rt.glTexH * 9) / 8);
        rt.resize(Math.max(1, Math.floor(msg.width * scale)), Math.max(1, Math.floor(msg.height * scale)));
      }
    }
    requestDraw();
  }

  Object.assign(rt, { requestDraw, clearMosaic, replayCamera, applyCamera, disposeNative, retractLabels, clearDrawable, resetFrames, cancelSettle, liveCounters, updateStyle, inspectAt, drawFrame, drawNative, liveCamera });
}
