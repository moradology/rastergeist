// Cross-engine smoke cases against the shipped bundle: a module worker drawing into a
// transferred OffscreenCanvas with the dist/ WASM, checked pixel by pixel against CPU oracles.
// window.rgSmoke.run(name, options) returns one record (see caseRecord in playwright_launcher.mjs;
// the runner adds browser and os).
//
// seam_3857.tif: 64x64 uint16, 32x32 tiles, sample (x, y) = 1 + x + 2y except nodata at
// (31, 31); top left (1000, 2000) in EPSG:3857 metres, 1 m pixels.
import { compileFormula } from "/host/expr.js";
import { CASE_EXPECTATIONS as EXPECT, LINK_FAULT } from "./cases.js";

const base = location.origin;
const params = new URLSearchParams(location.search);
const BACKGROUND = [11, 15, 23];
const SEAM = base + "/fixtures/seam_3857.tif";

class CaseFailure extends Error {
  constructor(message, mismatch = null) {
    super(message);
    this.mismatch = mismatch;
  }
}

// A worker with typed waits. Every `error` message fails the pending wait unless it is awaited.
function workerClient(url, label) {
  const worker = new Worker(url, { type: "module" });
  const state = { fallbacks: [], errors: [], ready: null, fatal: null, label };
  let waiter = null;
  const settle = (fn, value) => { const w = waiter; waiter = null; if (w) { clearTimeout(w.timer); fn(w, value); } };
  worker.onmessage = ({ data }) => {
    if (data?.type === "fallback" || (data?.type === "error" && data.fallback)) state.fallbacks.push(data);
    if (data?.type === "error") state.errors.push(data);
    if (!waiter) return;
    if (waiter.types.includes(data?.type)) settle((w) => w.resolve(data));
    else if (data?.type === "error") settle((w) => w.reject(Error(`${label}: worker error: ${data.message}`)));
  };
  worker.onerror = (event) => {
    event.preventDefault?.();
    state.fatal = Error(`${label}: worker script error: ${event.message || "module failed to load"}`);
    settle((w) => w.reject(state.fatal));
  };
  return {
    state,
    worker,
    post: (message, transfer = []) => worker.postMessage(message, transfer),
    wait(types, action, timeoutMs = 60_000) {
      if (state.fatal) return Promise.reject(state.fatal);
      types = [types].flat();
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          waiter = null;
          reject(Error(`${label}: timed out after ${timeoutMs} ms waiting for ${types.join("|")}`));
        }, timeoutMs);
        waiter = { types, resolve, reject, timer };
        action?.();
      });
    },
    close: () => worker.terminate(),
  };
}

function stageCanvas(width, height, label) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.title = label;
  document.getElementById("stage")?.append(canvas);
  return canvas;
}

function glLimits(caps = {}) {
  const keys = ["tier", "gpuBudgetBytes", "maxTextureSize", "maxArrayTextureLayers", "stackLimit", "floatPrecision",
    "intRange", "gpuExpr", "pagedReason", "reason"];
  return Object.fromEntries(keys.filter((k) => caps[k] !== undefined).map((k) => [k, caps[k]]));
}

// Start a native worker: init with a transferred OffscreenCanvas and the paged page pool.
async function startWorker(label, { width, height, url = base + "/host/worker.js", init = {} } = {}) {
  if (typeof OffscreenCanvas === "undefined" || !HTMLCanvasElement.prototype.transferControlToOffscreen) {
    throw new CaseFailure("OffscreenCanvas transfer is unavailable");
  }
  const client = workerClient(url, label);
  const canvas = stageCanvas(width, height, label).transferControlToOffscreen();
  const ready = await client.wait("ready", () => client.post({
    type: "init", canvas, pagedNative: { pageSize: 32 }, testHooks: true, settledFramesOnly: true, ...init,
  }, [canvas]));
  client.state.ready = ready;
  return client;
}

// Settled full-quality framebuffer readback (the governor may shed taps or resolution under load).
async function settledPixels(client, width) {
  for (let i = 0; ; i++) {
    const frame = await client.wait(["pixels", "pixelsUnavailable"], () => client.post({ type: "readPixels" }), 120_000);
    if (frame.type === "pixels") {
      if (frame.glError) throw new CaseFailure(`readPixels GL error ${frame.glError}`);
      const taps = frame.counters?.maxTaps;
      if ((taps === undefined || taps === 24) && frame.width === width) return frame;
    }
    if (i >= 100) throw new CaseFailure(`no settled full-quality frame (${frame.type}: ${frame.reason ?? frame.width})`);
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}

const stretch = (value, vmin, vmax) => Math.trunc(Math.max(0, Math.min(255, (value - vmin) * 255 / (vmax - vmin))));

// Compare `pixels` (GL bottom-up rows) with `expected(px, py)` -> [r, g, b]; alpha must be 255.
function comparePixels(pixels, width, height, expected, { tolerance = 1, corrupt = false } = {}) {
  let assertions = 0, nonBackground = 0;
  for (let py = 0; py < height; py++) {
    for (let px = 0; px < width; px++) {
      let want = expected(px, py);
      // ?corrupt=1 / { corrupt: true } plants one deliberately wrong expectation: the gate must fail.
      if (corrupt && px === width >> 1 && py === height >> 1) want = want.map((c) => (c + 128) % 256);
      const at = 4 * (py * width + px);
      const got = [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]];
      const tol = want === BACKGROUND ? 0 : tolerance;
      if (got[3] !== 255 || want.some((c, i) => Math.abs(got[i] - c) > tol)) {
        throw new CaseFailure(`pixel (${px},${py}) got ${got} expected ${want}`, { x: px, y: py, got, expected: want });
      }
      if (want !== BACKGROUND) nonBackground++;
      assertions++;
    }
  }
  if (!nonBackground) throw new CaseFailure("frame is entirely background");
  return { assertions, nonBackground };
}

// Seam oracle for a nearest-neighbour view of `bounds` at `scale` pixels per metre.
function seamSample(bounds, height, scale, px, py) {
  const sx = Math.floor(bounds[0] - 1000 + (px + 0.5) / scale);
  const sy = Math.floor(2000 - bounds[3] + (height - py - 0.5) / scale);
  if (sx < 0 || sy < 0 || sx >= 64 || sy >= 64 || (sx === 31 && sy === 31)) return null;
  return 1 + sx + 2 * sy;
}

function nativeFields(client) {
  const ready = client.state.ready ?? {};
  const caps = ready.capabilities ?? {};
  return {
    renderer: ready.renderer ?? null,
    pagedNative: caps.pagedNative === true,
    df64Verified: caps.df64Verified === true,
    gpuExpr: caps.gpuExpr ?? null,
    glLimits: glLimits({ ...caps, gpuBudgetBytes: ready.gpuBudgetBytes }),
  };
}

// Native status: what the worker reported, never what the test hoped for.
function nativeStatus(fields, client) {
  if (fields.renderer !== "webgl2" || !fields.pagedNative) return "fallback-pass";
  return client.state.fallbacks.length ? "fallback-pass" : "native-pass";
}

const isNative = (fields) => fields.renderer === "webgl2" && fields.pagedNative;
const probeReason = (client) => {
  const caps = client.state.ready?.capabilities ?? {};
  return caps.reason ?? caps.pagedReason ?? (client.state.ready?.renderer !== "webgl2" ? "WebGL2 unavailable" : null);
};

// The reason the capability probe gave for rejecting native rendering on a WebGL2 worker, or
// throw: any other non-native state (no WebGL2, or a rejection without a reason) has no
// defined fallback outcome and fails the case.
function probeRejection(client, fields) {
  const reason = client.state.ready?.capabilities?.reason;
  if (fields.renderer === "webgl2" && typeof reason === "string" && reason) return reason;
  throw new CaseFailure(`native path unavailable without a capability-probe rejection: ${probeReason(client) ?? "no reason"}` +
    ` (renderer ${fields.renderer}, pagedNative ${fields.pagedNative})`);
}

// The capability probe rejected the native path. Submit anyway: the engine must produce the
// case's exact expected fallback outcome, recorded with the probe's reason (the gate fails it
// where native rendering is required, unless expectations.json pins that reason). A timeout, a
// worker script error or any other worker error propagates and fails the case.
//   Screen Patches (nativeTiles3857): a device-scope `fallback` carrying the probe reason, then `done`.
//   Mosaic (nativeMosaic3857): no patch fallback; exactly the `error` "Native mosaic unavailable: <reason>".
async function nonNative(client, fields, message) {
  const reason = probeRejection(client, fields);
  if (message.type === "nativeMosaic3857") {
    const expected = "Native mosaic unavailable: " + reason;
    const outcome = await client.wait(["error", "done", "fallback"], () => client.post(message), 60_000);
    if (outcome.type !== "error" || outcome.message !== expected || outcome.fallback) {
      throw new CaseFailure(`expected the rejection ${JSON.stringify(expected)}, got ${outcome.type}` +
        (outcome.message ? ` ${JSON.stringify(outcome.message)}` : ""));
    }
    return { ...fields, status: "unsupported", assertions: 1, fallbackReason: reason,
      detail: { outcome: "rejected", message: outcome.message } };
  }
  if (message.type !== "nativeTiles3857") throw new CaseFailure(`no expected fallback outcome for ${message.type}`);
  const done = await client.wait("done", () => client.post(message), 60_000);
  const { fallbacks, errors } = client.state;
  if (errors.length) throw new CaseFailure(`worker error during Screen Patches fallback: ${errors[0].message}`);
  const wrong = fallbacks.find((f) => f.type !== "fallback" || f.reason !== reason || f.scope !== "device");
  if (!fallbacks.length || wrong) {
    throw new CaseFailure(`Screen Patches fallback was not reported with the probe reason ${JSON.stringify(reason)}` +
      (wrong ? ` (got ${JSON.stringify({ type: wrong.type, reason: wrong.reason ?? wrong.message, scope: wrong.scope })})` : ""));
  }
  return { ...fields, status: "fallback-pass", assertions: 2, fallbackReason: reason,
    detail: { outcome: "done", scope: "device", httpGets: done.httpGets } };
}

// Ask the fault wrapper (fault_patch.js) how often it injected its fault.
async function faultInjected(client) {
  const reply = await client.wait("rgFault", () => client.post({ type: "rgFaultQuery" }), 10_000);
  return Number.isInteger(reply.injected) ? reply.injected : 0;
}

const W = 128, SCALE = 4, VIEW = [1016, 1952, 1048, 1984];
const seamQuery = (irBytes, extra = {}) => ({
  sources: [SEAM], irBytes, bounds: VIEW, width: W, height: W, resample: 0, vmin: 76, vmax: 114, rampKind: 0,
  arenaBytes: 1 << 24, mesh: false, slowMo: "off", ...extra,
});

async function scalarView(client, formula, valueOf, options) {
  const done = await client.wait("done", () => client.post({ type: "nativeTiles3857", ...seamQuery(compileFormula(formula, { b0: 0 })) }));
  const frame = await settledPixels(client, W);
  const check = comparePixels(frame.pixels, W, W, (px, py) => {
    const v = seamSample(VIEW, W, SCALE, px, py);
    if (v === null) return BACKGROUND;
    const c = stretch(valueOf(v), 76, 114);
    return [c, c, c];
  }, options);
  return { frame, done, check };
}

const CASES = {
  // Module worker + OffscreenCanvas + dist WASM: scalar paged render with a settled pixel oracle.
  async "worker-scalar"(options) {
    const client = await startWorker("worker-scalar", { width: W, height: W });
    try {
      const fields = nativeFields(client);
      if (!isNative(fields)) return await nonNative(client, fields, { type: "nativeTiles3857", ...seamQuery(compileFormula("b0", { b0: 0 })) });
      const { done, check } = await scalarView(client, "b0", (v) => v, options);
      return { ...fields, status: nativeStatus(fields, client), assertions: check.assertions + 1,
        fallbackReason: client.state.fallbacks[0]?.reason ?? client.state.fallbacks[0]?.message ?? null,
        detail: { nonBackground: check.nonBackground, httpGets: done.httpGets, fragsEmitted: done.fragsEmitted } };
    } finally {
      client.close();
    }
  },

  // Three-channel composite from one band.
  async "worker-rgb"(options) {
    const client = await startWorker("worker-rgb", { width: W, height: W });
    try {
      const fields = nativeFields(client);
      const channels = ["b0", "190 - b0", "b0 * 0.5 + 40"];
      const fns = [(v) => v, (v) => 190 - v, (v) => v * 0.5 + 40];
      const rgbIrBytes = channels.map((f) => compileFormula(f, { b0: 0 }));
      if (!isNative(fields)) return await nonNative(client, fields, { type: "nativeTiles3857", ...seamQuery(undefined, { rgbIrBytes, gamma: 1 }) });
      await client.wait("done", () => client.post({ type: "nativeTiles3857", ...seamQuery(undefined, { rgbIrBytes, gamma: 1 }) }));
      const frame = await settledPixels(client, W);
      const check = comparePixels(frame.pixels, W, W, (px, py) => {
        const v = seamSample(VIEW, W, SCALE, px, py);
        return v === null ? BACKGROUND : fns.map((f) => stretch(f(v), 76, 114));
      }, options);
      return { ...fields, status: nativeStatus(fields, client), assertions: check.assertions,
        detail: { nonBackground: check.nonBackground } };
    } finally {
      client.close();
    }
  },

  // Overlapping UTM mosaic (generated fixtures) against independently rendered single scenes.
  async "worker-mosaic"(options) {
    const response = await fetch(base + "/fixtures/mosaic.json");
    if (!response.ok) {
      throw new CaseFailure("mosaic fixtures missing: cargo run --release -p rg-sim --example mosaic_bench -- --webgl-fixtures js/demo/fixtures");
    }
    const catalog = await response.json();
    const size = 160;
    const client = await startWorker("worker-mosaic", { width: size, height: size });
    try {
      const fields = nativeFields(client);
      const scenes = catalog.scenes.slice(0, 4).map((s) => ({ url: base + "/fixtures/" + s.file, bounds3857: s.bounds3857 }));
      // Nudge the camera by a small sub-pixel offset (~0.07 px) for both the single-scene oracle
      // and the mosaic render so nearest-neighbor `floor(v_px)` does not land within ~1e-5 of an
      // integer texel boundary (which llvmpipe's single-scene vs stencil pipelines can tie-break differently).
      const bounds = [catalog.bounds[0] + 17.3, catalog.bounds[1] + 23.7, catalog.bounds[2] + 17.3, catalog.bounds[3] + 23.7];
      const query = { bandRows: 256, sliceMs: 50, bounds, width: size, height: size,
        irBytes: compileFormula("b0", { b0: 0 }), resample: 0, vmin: 1000, vmax: 5000, rampKind: 0, arenaBytes: 16 << 20, mesh: false };
      if (!isNative(fields)) return await nonNative(client, fields, { ...query, type: "nativeMosaic3857", scenes });
      // Painter oracle: the highest scene with a valid (grey, r === b) pixel wins.
      const expected = new Uint8Array(size * size * 4);
      let overlap = 0, assertions = 0;
      for (const [index, scene] of scenes.entries()) {
        await client.wait("done", () => client.post({ ...query, type: "nativeTiles3857", sources: [scene.url] }), 120_000);
        const rgba = (await settledPixels(client, size)).pixels;
        for (let i = 0; i < rgba.length; i += 4) {
          if (index && rgba[i] === rgba[i + 2] && expected[i] === expected[i + 2]) overlap++;
          if (index === 0 || rgba[i] === rgba[i + 2]) expected.set(rgba.subarray(i, i + 4), i);
        }
      }
      if (!overlap) throw new CaseFailure("mosaic fixture has no overlapping valid pixels");
      // An offscreen fifth scene that does not exist: any GET for it fails the case.
      const mosaic = [...scenes, { url: base + "/fixtures/intentionally-absent-offscreen.tif", bounds3857: catalog.scenes[4].bounds3857 }];
      await client.wait("done", () => client.post({ ...query, type: "nativeMosaic3857", scenes: mosaic }), 120_000);
      const got = (await settledPixels(client, size)).pixels;
      let valid = 0;
      for (let i = 0; i < got.length; i += 4) {
        let want = [expected[i], expected[i + 1], expected[i + 2], expected[i + 3]];
        if (options.corrupt && i === 4 * (size * (size >> 1) + (size >> 1))) want = want.map((c) => (c + 128) % 256);
        const have = [got[i], got[i + 1], got[i + 2], got[i + 3]];
        if (want.some((c, k) => c !== have[k])) {
          const p = i >> 2;
          throw new CaseFailure(`painter mismatch at (${p % size},${Math.floor(p / size)})`,
            { x: p % size, y: Math.floor(p / size), got: have, expected: want });
        }
        if (want[0] === want[2]) valid++;
        assertions++;
      }
      if (!valid) throw new CaseFailure("mosaic frame is entirely background");
      return { ...fields, status: nativeStatus(fields, client), assertions,
        detail: { scenes: scenes.length, validPixels: valid, overlap } };
    } finally {
      client.close();
    }
  },

  // The MapLibre custom layer on a host-owned WebGL2 context (worker in relay mode), with a
  // map double. Foreign GL state must survive every render() and the frame must match the oracle.
  async "maplibre-host-gl"(options) {
    const { RastergeistLayer } = await import("/maplibre/rastergeist-layer.js");
    const { WORLD, CAP } = await import("/geo/mercator.js");
    const size = W;
    const canvas = stageCanvas(size, size, "maplibre-host-gl");
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: true, depth: false });
    if (!gl) throw new CaseFailure("host WebGL2 unavailable");
    const listeners = new Map();
    let repaint = true;
    const worldSize = size * WORLD / (VIEW[2] - VIEW[0]);
    const map = {
      transform: { worldSize },
      on(type, fn) { (listeners.get(type) ?? listeners.set(type, new Set()).get(type)).add(fn); return this; },
      off(type, fn) { listeners.get(type)?.delete(fn); return this; },
      once(type, fn) { const w = (e) => { this.off(type, w); fn(e); }; return this.on(type, w); },
      triggerRepaint() { repaint = true; },
      getZoom: () => Math.log2(worldSize / 512),
      getRenderWorldCopies: () => false,
      fitBounds() {},
      isStyleLoaded: () => true,
      getLayer: (id) => (id === "smoke" ? { id } : undefined),
      getLayersOrder: () => ["smoke"],
      getCanvas: () => canvas,
    };
    // Orthographic Mercator camera on VIEW (column-major, Mercator units, Y down).
    const mx = (x) => (x + CAP) / WORLD, my = (y) => (CAP - y) / WORLD;
    const sx = 2 / (mx(VIEW[2]) - mx(VIEW[0])), sy = 2 / (my(VIEW[1]) - my(VIEW[3]));
    const cx = (mx(VIEW[0]) + mx(VIEW[2])) / 2, cy = (my(VIEW[1]) + my(VIEW[3])) / 2;
    const mainMatrix = [sx, 0, 0, 0, 0, -sy, 0, 0, 0, 0, 1, 0, -cx * sx, cy * sy, 0, 1];
    // MapLibre-like foreign state, set before each render() and verified after it.
    const foreign = {
      program: gl.createProgram(), buffer: gl.createBuffer(), vao: gl.createVertexArray(), texture: gl.createTexture(),
    };
    gl.bindTexture(gl.TEXTURE_2D, foreign.texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const vs = gl.createShader(gl.VERTEX_SHADER), fs = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(vs, "#version 300 es\nvoid main(){gl_Position=vec4(0.);}");
    gl.shaderSource(fs, "#version 300 es\nprecision mediump float;out vec4 c;void main(){c=vec4(1.);}");
    gl.compileShader(vs); gl.compileShader(fs);
    gl.attachShader(foreign.program, vs); gl.attachShader(foreign.program, fs);
    gl.linkProgram(foreign.program);
    const setForeign = () => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, size, size);
      gl.useProgram(foreign.program);
      gl.bindVertexArray(foreign.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, foreign.buffer);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, foreign.texture);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.SCISSOR_TEST);
      gl.scissor(1, 2, 3, 4);
      gl.disable(gl.DEPTH_TEST);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
      gl.clearColor(0.25, 0.5, 0.75, 1);
    };
    const snapshot = () => ({
      program: gl.getParameter(gl.CURRENT_PROGRAM) === foreign.program,
      vao: gl.getParameter(gl.VERTEX_ARRAY_BINDING) === foreign.vao,
      buffer: gl.getParameter(gl.ARRAY_BUFFER_BINDING) === foreign.buffer,
      activeTexture: gl.getParameter(gl.ACTIVE_TEXTURE) === gl.TEXTURE3,
      texture: gl.getParameter(gl.TEXTURE_BINDING_2D) === foreign.texture,
      framebuffer: gl.getParameter(gl.FRAMEBUFFER_BINDING) === null,
      viewport: [...gl.getParameter(gl.VIEWPORT)].join() === `0,0,${size},${size}`,
      scissorBox: [...gl.getParameter(gl.SCISSOR_BOX)].join() === "1,2,3,4",
      blend: gl.isEnabled(gl.BLEND) && gl.getParameter(gl.BLEND_SRC_RGB) === gl.ONE &&
        gl.getParameter(gl.BLEND_DST_RGB) === gl.ONE_MINUS_SRC_ALPHA,
      scissorTest: !gl.isEnabled(gl.SCISSOR_TEST),
      depthTest: !gl.isEnabled(gl.DEPTH_TEST),
      unpackAlignment: gl.getParameter(gl.UNPACK_ALIGNMENT) === 2,
      clearColor: [...gl.getParameter(gl.COLOR_CLEAR_VALUE)].join() === "0.25,0.5,0.75,1",
    });
    const layer = new RastergeistLayer({ id: "smoke", url: SEAM, colormap: "grayscale", range: [76, 114], filter: "nearest" });
    let workerRenderer = null, layerError = null, doneCount = 0;
    layer.on("ready", (e) => { workerRenderer = e.renderer; });
    layer.on("error", (e) => { layerError = e?.error ?? e; });
    layer.on("done", () => { doneCount++; });
    let assertions = 0;
    try {
      layer.onAdd(map, gl);
      const caps = layer._caps ?? {};
      if (caps.reason || caps.tested !== true) {
        // The layer must report its failed self-test rather than draw nothing silently.
        if (!layerError) throw new CaseFailure("host probe failed without a layer error: " + (caps.reason ?? "untested"));
        return { renderer: "webgl2", pagedNative: false, df64Verified: caps.df64Verified === true, gpuExpr: caps.gpuExpr ?? null,
          glLimits: glLimits(caps), status: "unsupported", assertions: 1,
          fallbackReason: String(layerError.message ?? layerError) };
      }
      const started = performance.now();
      let settledFrames = 0;
      while (settledFrames < 3) {
        if (layerError) throw new CaseFailure("layer error: " + (layerError.message ?? layerError));
        if (performance.now() - started > 60_000) throw new CaseFailure(`layer did not settle (done=${doneCount}, ready=${workerRenderer})`);
        await new Promise((resolve) => requestAnimationFrame(resolve));
        if (!repaint && !doneCount) continue;
        repaint = false;
        setForeign();
        gl.clear(gl.COLOR_BUFFER_BIT);
        layer.render(gl, { defaultProjectionData: { mainMatrix } });
        const error = gl.getError();
        if (error !== gl.NO_ERROR) throw new CaseFailure("GL error after render(): " + error);
        const state = snapshot();
        const broken = Object.keys(state).filter((k) => !state[k]);
        if (broken.length) throw new CaseFailure("render() leaked GL state: " + broken.join(", "));
        assertions += Object.keys(state).length + 1;
        if (doneCount && !repaint) settledFrames++;
      }
      const pixels = new Uint8Array(size * size * 4);
      gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      // The layer blends over MapLibre's clear colour where it draws nothing (nodata).
      const clear = [64, 128, 191];
      const check = comparePixels(pixels, size, size, (px, py) => {
        const v = seamSample(VIEW, size, SCALE, px, py);
        if (v === null) return clear;
        const c = stretch(v, 76, 114);
        return [c, c, c];
      }, { ...options, tolerance: 2 });
      const hostNative = !caps.reason && caps.tested === true;
      return {
        renderer: hostNative ? "webgl2" : "2d",
        pagedNative: caps.pagedNative === true,
        df64Verified: caps.df64Verified === true,
        gpuExpr: caps.gpuExpr ?? null,
        glLimits: glLimits(caps),
        status: hostNative && caps.pagedNative === true ? "native-pass" : "fallback-pass",
        assertions: assertions + check.assertions,
        detail: { workerRenderer, nonBackground: check.nonBackground, done: doneCount },
      };
    } finally {
      layer.onRemove(map, gl);
    }
  },

  // A program link failure after the capability probe passed must be *reported* as a fallback,
  // not swallowed into a blank or stale native frame.
  async "fault-link-after-probe"() {
    const client = await startWorker("fault-link-after-probe", { width: W, height: W,
      url: base + "/__rg_test__/fault_worker.js?fault=link-after-ready" });
    try {
      const fields = nativeFields(client);
      if (!isNative(fields)) {
        // The fault arms after `ready`, so it never reached a native renderer: record the probe's reason.
        return { ...fields, status: "unsupported", assertions: 1,
          fallbackReason: "probe rejected native before the injected fault: " + probeRejection(client, fields) };
      }
      const reported = await client.wait(["fallback", "done", "error"],
        () => client.post({ type: "nativeTiles3857", ...seamQuery(compileFormula("b0", { b0: 0 })) }));
      const fallback = client.state.fallbacks[0];
      if (!fallback) {
        throw new CaseFailure(`injected link failure was not reported (first message: ${reported.type}${reported.message ? " " + reported.message : ""})`);
      }
      const reason = fallback.reason ?? fallback.message ?? "";
      if (!reason.includes(LINK_FAULT)) {
        throw new CaseFailure(`fallback reason ${JSON.stringify(reason)} is not the injected link failure`);
      }
      const injected = await faultInjected(client);
      if (!(injected > 0)) throw new CaseFailure("the link fault was never injected");
      return { ...fields, status: "fallback-pass", assertions: 3, fallbackReason: reason, faultInjected: injected,
        detail: { firstMessage: reported.type, scope: fallback.scope } };
    } finally {
      client.close();
    }
  },

  // A failed GPU expression probe must leave the native paged display on and evaluate the
  // expression on the CPU, matching both the analytic oracle and an unfaulted worker.
  async "fault-gpu-expr-probe"(options) {
    const formula = "b0 * 2 - 96", fn = (v) => v * 2 - 96;
    const faulted = await startWorker("fault-gpu-expr-probe", { width: W, height: W,
      url: base + "/__rg_test__/fault_worker.js?fault=gpu-expr-probe" });
    let reference;
    try {
      const fields = nativeFields(faulted);
      if (!isNative(fields)) {
        return await nonNative(faulted, fields, { type: "nativeTiles3857", ...seamQuery(compileFormula(formula, { b0: 0 })) });
      }
      const injected = await faultInjected(faulted);
      if (!(injected > 0)) throw new CaseFailure("the GPU expression probe fault was never injected");
      if (fields.gpuExpr !== false) throw new CaseFailure(`injected probe failure left gpuExpr=${JSON.stringify(fields.gpuExpr)}`);
      const cpu = await scalarView(faulted, formula, fn, options);
      reference = await startWorker("fault-gpu-expr-reference", { width: W, height: W });
      const refFields = nativeFields(reference);
      // Parity is only meaningful against a reference that really evaluates on the GPU.
      if (refFields.gpuExpr !== true) {
        throw new CaseFailure(`unfaulted reference reports gpuExpr=${JSON.stringify(refFields.gpuExpr)}, not true`);
      }
      const gpu = await scalarView(reference, formula, fn, {});
      let parity = 0;
      for (let i = 0; i < cpu.frame.pixels.length; i++) {
        if (Math.abs(cpu.frame.pixels[i] - gpu.frame.pixels[i]) > 1) {
          const p = i >> 2;
          throw new CaseFailure(`CPU/GPU expression parity at (${p % W},${Math.floor(p / W)})`,
            { x: p % W, y: Math.floor(p / W), got: [...cpu.frame.pixels.subarray(p * 4, p * 4 + 4)],
              expected: [...gpu.frame.pixels.subarray(p * 4, p * 4 + 4)] });
        }
        parity++;
      }
      return { ...fields, status: nativeStatus(fields, faulted), assertions: cpu.check.assertions + parity + 3,
        fallbackReason: faulted.state.fallbacks[0]?.reason ?? null, faultInjected: injected,
        referenceGpuExpr: refFields.gpuExpr, detail: { nonBackground: cpu.check.nonBackground } };
    } finally {
      faulted.close();
      reference?.close();
    }
  },
};

async function run(name, options = {}) {
  const started = performance.now();
  const expect = EXPECT[name] ?? null;
  if (!CASES[name] || !expect) return { case: name, expect, status: "failed", assertions: 0, error: "unknown case" };
  try {
    const result = await CASES[name](options);
    return { ...result, case: name, expect, elapsedMs: Math.round(performance.now() - started) };
  } catch (error) {
    return { case: name, expect, status: "failed", assertions: 0, error: String(error?.message ?? error),
      mismatch: error?.mismatch ?? null, elapsedMs: Math.round(performance.now() - started) };
  }
}

window.rgSmoke = { cases: Object.keys(CASES), expect: EXPECT, run };

if (params.get("autorun") === "1") {
  const summary = document.getElementById("summary"), out = document.getElementById("results");
  const corrupt = params.get("corrupt") === "1";
  const only = params.get("cases")?.split(",").filter(Boolean);
  const records = [];
  for (const name of only ?? Object.keys(CASES)) {
    summary.textContent = `Running ${name}…`;
    records.push(await run(name, { corrupt }));
    out.textContent = JSON.stringify({ userAgent: navigator.userAgent, cases: records }, null, 2);
  }
  const bad = records.filter((r) => r.status === "failed" || (r.expect === "fallback" ? r.status !== "fallback-pass" : r.status !== "native-pass"));
  summary.textContent = bad.length ? `FAILED: ${bad.map((r) => r.case).join(", ")}` : `PASS: ${records.length} cases native`;
  window.rgSmokeDone = records;
}
document.getElementById("summary").textContent ||= "Ready";
if (params.get("autorun") !== "1") document.getElementById("summary").textContent = `Ready: ${Object.keys(CASES).join(", ")}`;
