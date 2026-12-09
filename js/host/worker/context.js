// Worker host: the rendering context. Opens the worker-owned WebGL2 context
// and probes its capabilities, handles context loss and restore, and sets up
// relay mode, where the host owns the context and the worker batches cache ops.

import { GpuLedger } from "../gl_native.js";
import { headlessGL } from "../relay.js";

const RELAY_WINDOW = 8 * 1024 * 1024;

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

// Install the context state and lifecycle on the worker runtime `rt`.
export function createContext(rt) {
  // Dual-texture WebGL2 compositor state (front = last completed frame, back = streaming frame).
  rt.canvas = null;
  rt.gl = null;
  rt.contextState = "active";
  rt.hidden = false;
  rt.generation = 0;
  rt.restorePending = false;
  rt.ledger = new GpuLedger();
  rt.capabilities = undefined;
  rt.deviceProfile = undefined;
  // Relay mode: the host owns the WebGL2 context (e.g. a MapLibre custom layer).
  // Cache ops are batched per task, tagged with the host's epoch and flow-controlled
  // by acknowledged bytes so decoding never outruns the host's upload budget.
  rt.relay = null;

  function openContext() {
    // The transferred canvas may arrive at an arbitrarily large device DPR.
    // Defer allocating its drawable until limits and the query size are known.
    rt.canvas.width = rt.canvas.height = 1;
    rt.gl = rt.initWebGL2(rt.canvas);
    rt.bufferBytes = rt.gl ? 8 : 0;
    rt.ledger.account(rt.bufferBytes);
    rt.timerExt = rt.gl?.getExtension?.("EXT_disjoint_timer_query_webgl2");
    if (!rt.timerExt?.TIME_ELAPSED_EXT) rt.timerExt = null;
    rt.capabilities = rt.NativeRenderer.capabilities(rt.gl, rt.deviceProfile, rt.ledger);
    rt.byteCap = rt.capabilities.gpuBudgetBytes;
  }
  function setContext(state, reason) {
    rt.contextState = state;
    self.postMessage({ type: "context", state, generation: rt.generation, reason });
  }

  function restoreContext() {
    if (!rt.restorePending || rt.hidden) return;
    rt.restorePending = false;
    setContext("restoring");
    try {
      openContext();
      if (!rt.gl) throw Error("Restored WebGL2 context unavailable");
      setContext("active");
      reportReady("restored");
      if (rt.lastQuery) void rt.submit(rt.lastQuery, { camera: rt.replayCamera() });
    } catch (error) {
      if (rt.glProg) rt.gl?.deleteProgram(rt.glProg);
      rt.glProg = rt.gl = null;
      rt.ledger.account(-rt.bufferBytes);
      rt.bufferBytes = 0;
      setContext("failed", error.message);
    }
  }
  // The worker-owned canvas lost its context: retire everything that lives on it.
  function onContextLost(event) {
    event.preventDefault();
    if (rt.contextState === "lost") return;
    rt.generation++;
    rt.restorePending = false;
    setContext("lost");
    rt.resetFrames();
    rt.abortActive();
    rt.disposeNative(false);
    rt.releasePatchTextures();
    rt.gl?.useProgram(null);
    if (rt.glProg) rt.gl.deleteProgram(rt.glProg);
    rt.ledger.account(-rt.bufferBytes);
    rt.bufferBytes = 0;
    rt.glProg = rt.gl = null;
  }
  function onContextRestored() {
    if (rt.contextState !== "lost" && rt.contextState !== "failed") return;
    rt.restorePending = true;
    restoreContext();
  }

  function reportReady(type) {
    self.postMessage({ type, renderer: rt.relay ? "relay" : rt.gl ? "webgl2" : "2d", capabilities: rt.capabilities,
      tier: rt.capabilities.tier, gpuBudgetBytes: rt.capabilities.gpuBudgetBytes, generation: rt.generation });
  }

  function initRelay(msg) {
    const caps = msg.capabilities ?? {};
    rt.relay = relaySink(msg.epoch ?? 0, Math.max(1 << 20, msg.relayWindow ?? RELAY_WINDOW));
    rt.canvas = { width: 1, height: 1 };
    rt.gl = headlessGL();
    rt.bufferBytes = 0;
    rt.capabilities = {
      tested: true, reason: null, relay: true,
      maxTextureSize: Number(caps.maxTextureSize) || 4096,
      gpuBudgetBytes: Number(caps.gpuBudgetBytes) || 64 * 1024 * 1024,
      tier: caps.tier ?? "relay",
      df64Verified: caps.df64Verified ?? false,
    };
    rt.byteCap = rt.capabilities.gpuBudgetBytes;
  }

  Object.assign(rt, { restoreContext, initRelay, reportReady, openContext, onContextLost, onContextRestored });
}
