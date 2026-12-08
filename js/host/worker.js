// Rastergeist raw-WASM Web Worker host (zero wasm-bindgen, zero frameworks).
// Supports both aligned queries (`run`) and continuous Web Mercator EPSG:3857 slippy-map
// queries (`viewport3857` / `xyzTile`) with dual-texture WebGL2 compositing (no blank flashes
// on pan/zoom, instant 60fps camera transforms while new patches stream in!).

import { NativeRenderer } from "./gl_native.js";

const INGEST_SLAB_BYTES = 65536;
const MAX_INPUTS = 16;

let wasm = null;
let memory = null;
let handle = 0;

let ingestPtr = 0;
let fetchInfoPtr = 0;
let rectPtr = 0;
let statsPtr = 0;
let histPtr = 0;
let srcIdsPtr = 0;
let f64Ptr = 0; // 6 x f64 scratch for rg_inspect_3857 / rg_source_bounds_3857
let lastNetError = "";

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
const activeControllers = new Map();

let native = null;
let nativeMode = false;
let lastQuery = null;
let contextLost = false;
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
let previewMs = 0;
let wasmCpuMs = 0;

function resize(width, height) {
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
}

function requestDraw() {
  if (framePending || contextLost) return;
  framePending = true;
  requestAnimationFrame(() => {
    framePending = false;
    if (contextLost) return;
    if (!nativeMode || !native || !curBounds) {
      if (gl && (frontBounds || backBounds)) presentFrame(false);
      return;
    }
    const start = performance.now();
    const { labels, flashing } = native.draw(curBounds, canvas.width, canvas.height, meshOverlay);
    lastDrawMs = performance.now() - start;
    if (panDrawPending) {
      previewMs = lastDrawMs;
      panDrawPending = false;
    }
    if (start >= labelsDue) {
      labelsDue = start + 100;
      self.postMessage({ type: "manifestLabels", labels });
    } else if (!flashing && meshOverlay) {
      clearTimeout(labelTimer);
      labelTimer = setTimeout(requestDraw, labelsDue - start + 1);
    }
    if (flashing) requestDraw();
  });
}
let labelTimer = 0;

function liveCounters() {
  wasm.rg_native_stats(handle, statsPtr);
  const s = Array.from(new BigUint64Array(memory.buffer, statsPtr, 12), Number);
  return {
    warpCalls: s[0],
    warpPx: s[1],
    visible: s[3],
    strips: s[5],
    rows: s[6],
    verts: s[7],
    error: s[9] / 1e6,
    firstBytes: s[10],
    blockLen: s[11],
    resident: native?.tiles.size ?? 0,
    gpuBytes: native?.bytes ?? 0,
    lookupBytes: native?.cpuBytes ?? 0,
    cells: native?.cells,
    drawMs: previewMs,
    wasmCpuMs,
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

  const compile = (type, src) => {
    const sh = ctx.createShader(type);
    ctx.shaderSource(sh, src);
    ctx.compileShader(sh);
    if (!ctx.getShaderParameter(sh, ctx.COMPILE_STATUS)) {
      throw new Error(ctx.getShaderInfoLog(sh) || "shader compile failed");
    }
    return sh;
  };
  const prog = ctx.createProgram();
  ctx.attachShader(prog, compile(ctx.VERTEX_SHADER, vsSrc));
  ctx.attachShader(prog, compile(ctx.FRAGMENT_SHADER, fsSrc));
  ctx.linkProgram(prog);
  if (!ctx.getProgramParameter(prog, ctx.LINK_STATUS)) {
    throw new Error(ctx.getProgramInfoLog(prog) || "program link failed");
  }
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

function createTex(internalFormat, width, height) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, width, height);
  return t;
}

function clearTex(tex) {
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  if (ok) {
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(fb);
  return ok;
}

function ensureTextures(width, height, preserveFront) {
  canvas.width = width;
  canvas.height = height;
  if (!gl) {
    if (ctx2d && !preserveFront) {
      ctx2d.fillStyle = "#0b0f17";
      ctx2d.fillRect(0, 0, width, height);
    }
    return;
  }
  gl.viewport(0, 0, width, height);
  if (glTexW !== width || glTexH !== height || !backTex || !frontTex || !backMaskTex) {
    if (frontTex) gl.deleteTexture(frontTex);
    if (backTex) gl.deleteTexture(backTex);
    if (backMaskTex) gl.deleteTexture(backMaskTex);
    frontTex = createTex(gl.RGBA8, width, height);
    backTex = createTex(gl.RGBA8, width, height);
    backMaskTex = createTex(gl.R8, width, height);
    glTexW = width;
    glTexH = height;
    frontBounds = null;
    if (!clearTex(frontTex) || !clearTex(backTex) || !clearTex(backMaskTex)) {
      throw new Error(`WebGL2 texture allocation failed for ${width}x${height}`);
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
  if (!gl) return;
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

let wasmPromise = null;
function ensureWasm() {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const wasmUrl = new URL("../wasm/rg_wasm.wasm", import.meta.url);
      const resp = await fetch(wasmUrl);
      const { instance } = await WebAssembly.instantiateStreaming(resp, {});
      const ex = instance.exports;
      const iPtr = ex.rg_alloc(INGEST_SLAB_BYTES);
      const fPtr = ex.rg_alloc(32);
      const rPtr = ex.rg_alloc(40);
      const sPtr = ex.rg_alloc(96);
      const hPtr = ex.rg_alloc(256);
      const idPtr = ex.rg_alloc(MAX_INPUTS * 8);
      const dPtr = ex.rg_alloc(48);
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

function abortActive() {
  if (native?.streaming && native.visible.length) {
    const capacity = native.visible.length;
    const ptr = wasm.rg_alloc(4 * capacity);
    if (ptr) {
      try {
        const count = wasm.rg_native_completed_tiles(handle, ptr, capacity);
        for (const id of new Uint32Array(memory.buffer, ptr, count)) {
          const t = native.visible[id];
          if (t.genRows === t.h) t.complete = true;
        }
      } finally {
        wasm.rg_free(ptr, 4 * capacity);
      }
    }
    native.streaming = false;
  }
  activeRunId++;
  stepCredit=0;
  for (const wake of stepWaiters.splice(0)) wake();
  for (const ctrl of activeControllers.values()) {
    try { ctrl.abort(); } catch {}
  }
  activeControllers.clear();
  if (wasm && handle) {
    wasm.rg_cancel_active(handle);
  }
}

function updateStyle({ vmin, vmax, resample, rampKind }) {
  let ptr = 0;
  try {
    if (rampKind !== native.rampKind) {
      ptr = wasm.rg_alloc(1024);
      if (!ptr || wasm.rg_ramp_lut(rampKind, ptr) !== 1024) throw Error("Invalid native color ramp");
    }
    native.style(vmin, vmax, resample === 1, ptr ? new Uint8Array(memory.buffer, ptr, 1024) : null);
    native.rampKind = rampKind;
    requestDraw();
  } finally {
    wasm.rg_free(ptr, 1024);
  }
}

function lastErrorText() {
  const ep = wasm.rg_last_error_ptr(handle), el = wasm.rg_last_error_len(handle);
  return new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el));
}

// Read [f64; 6] written by an rg_* call that returned 1. Views are created after the call
// because the call may grow (and detach) WASM memory.
function readF64x6(ok) {
  return ok ? Array.from(new Float64Array(memory.buffer, f64Ptr, 6)) : null;
}

// Exact f64 source-pixel readout from the engine's warm block cache (never fetches).
function exactAt(x, y) {
  if (!wasm || !handle) return null;
  const r = readF64x6(wasm.rg_inspect_3857(handle, x, y, f64Ptr));
  return r && { valid: r[0] === 1, value: r[1], srcX: r[2], srcY: r[3], ifd: r[4], raw: r[5] };
}

// Value @ cursor: the exact rendered f32 texel (native GPU mode) plus the f64 engine readout.
// Pure reads: no draw is requested and no query is touched.
function inspectAt(x, y) {
  const gpu = nativeMode && native && !contextLost ? native.lookup(x, y) : null;
  return { gpu, exact: exactAt(x, y) };
}

// 2nd-98th percentile of valid values on a grid over `bounds` (camera ∩ layer footprint).
function stretch(bounds) {
  const [x0, y0, x1, y1] = bounds, n = 40, values = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const x = x0 + ((x1 - x0) * (i + 0.5)) / n, y = y0 + ((y1 - y0) * (j + 0.5)) / n;
      const hit = exactAt(x, y) ?? (nativeMode && native && !contextLost ? native.lookup(x, y) : null);
      if (hit?.valid && Number.isFinite(hit.value)) values.push(hit.value);
    }
  }
  values.sort((a, b) => a - b);
  const q = (p) => values[Math.round(p * (values.length - 1))];
  return values.length ? { lo: q(0.02), hi: q(0.98), n: values.length } : { lo: NaN, hi: NaN, n: 0 };
}

async function probe(msg) {
  try {
    await runQuery({ ...msg, type: "probe" });
  } catch (err) {
    abortActive();
    self.postMessage({ type: "probeError", seq: msg.seq, message: err.message });
  }
}

async function submit(msg) {
  lastQuery = msg;
  if (contextLost) return;
  try {
    await runQuery(msg);
  } catch (err) {
    abortActive();
    self.postMessage({ type: "error", message: err.message });
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type === "init") {
    canvas = msg.canvas;
    testHooks = !!msg.testHooks;
    try {
      gl = initWebGL2(canvas);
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
        contextLost = true;
        // All objects belonging to this context are invalid, including cached meshes.
        native = null;
        abortActive();
        frontTex = backTex = backMaskTex = null;
        frontBounds = backBounds = null;
      });
      canvas.addEventListener("webglcontextrestored", () => {
        gl = initWebGL2(canvas);
        contextLost = false;
        if (lastQuery) void submit(lastQuery);
      });
    }
    await ensureWasm();
    self.postMessage({ type: "ready", renderer: gl ? "webgl2" : "2d" });
    return;
  }
  if (msg.type === "cancel") {
    lastQuery = null;
    abortActive();
    self.postMessage({ type: "cancelled" });
    return;
  }
  if (msg.type === "camera") {
    panDrawPending = nativeMode;
    curBounds = msg.bounds;
    resize(msg.width ?? canvas.width, msg.height ?? canvas.height);
    requestDraw();
    return;
  }
  if (msg.type === "nativeStyle") {
    if (lastQuery?.type === "nativeTiles3857") {
      Object.assign(lastQuery, msg.style);
      if (native && !contextLost) {
        const before = liveCounters(), {httpGets, stripUploads} = totals;
        updateStyle(lastQuery);
        self.postMessage({ type: "nativeStyled", rows: liveCounters().rows - before.rows,
          uploads: totals.stripUploads - stripUploads, gets: totals.httpGets - httpGets });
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
    self.postMessage({ type: "inspect", seq: msg.seq, ...inspectAt(msg.x, msg.y) });
    return;
  }
  if (msg.type === "stretch") {
    self.postMessage({ type: "stretch", seq: msg.seq, final: msg.final, ...stretch(msg.bounds) });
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
    canvas.addEventListener("webglcontextlost", () => setTimeout(() => loss.restoreContext(), 10), {once:true});
    loss.loseContext();
    return;
  }
  if (testHooks && msg.type === "readPixels" && nativeMode && native) {
    native.draw(curBounds, canvas.width, canvas.height, meshOverlay);
    const pixels = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    self.postMessage({
      type: "pixels",
      pixels,
      width: canvas.width,
      height: canvas.height,
      bounds: curBounds,
      counters: liveCounters(), totals,
      tiles: native.visible.map((t) => ({ key: t.key, rows: t.readyRows })),
    }, [pixels.buffer]);
    return;
  }
  if (["run", "viewport3857", "xyzTile", "nativeTiles3857"].includes(msg.type)) {
    await submit(msg);
  }
};

function parseContentRangeStart(header) {
  if (!header) return null;
  const m = /^bytes\s+(\d+)-/.exec(header);
  return m ? BigInt(m[1]) : null;
}

// Protocol-aware adaptive coalescing: HTTP/1.1 (e.g. direct S3) coalesces aggressively
// to avoid 6-connection head-of-line stalls; HTTP/2+ multiplexed origins use tighter gaps.
const originProto = new Map(); // origin -> "h1" | "h2"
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
function observeProto(url) {
  if (typeof performance?.getEntriesByName !== "function") return null;
  const entries = performance.getEntriesByName(url, "resource");
  const proto = entries?.length ? entries[entries.length - 1].nextHopProtocol : "";
  if (!proto) return null;
  const kind = proto === "h2" || proto === "h3" || proto.startsWith("h3-") ? "h2" : "h1";
  originProto.set(originOf(url), kind);
  return kind;
}
function applyCoalescing(url) {
  if (!wasm?.rg_set_coalescing || !handle) return;
  const kind = guessProto(url);
  if (kind === "h1") {
    // HTTP/1.1: 256 KiB gap, 4 MiB span, 6 concurrent fetches, 128 KiB header probe
    wasm.rg_set_coalescing(handle, 262144n, 4194304n, 6, 131072n);
  } else {
    // HTTP/2 / HTTP/3: 64 KiB gap, 2 MiB span, 8 concurrent fetches, 64 KiB header probe
    wasm.rg_set_coalescing(handle, 65536n, 2097152n, 8, 65536n);
  }
}

async function runQuery(msg) {
  abortActive();
  const runId = activeRunId;
  await ensureWasm();
  if (runId !== activeRunId) return;

  const {
    type,
    sources = msg.inputs?.map(i=>i.url),
    irBytes,
    ifd = 0,
    x0 = 0,
    y0 = 0,
    width,
    height,
    bounds = null,
    z = 0,
    tx = 0,
    ty = 0,
    tmsFlip = 0,
    resample = 1,
    arenaBytes,
    bandRows = 16,
    slowMo = "off",
    throttleMbps = slowMo === "net02" ? 0.2 : slowMo === "net1" ? 1 : 0,
    vmin,
    vmax,
    rampKind,
  } = msg;

  // A probe loads TIFF headers only and leaves the current layer, renderer and replay state alone.
  const isProbe = type === "probe";
  const fail = (message) => self.postMessage(isProbe
    ? { type: "probeError", seq: msg.seq, message }
    : { type: "error", message });
  if (sources.length > MAX_INPUTS) {
    fail(`Too many sources (${sources.length} > ${MAX_INPUTS})`);
    return;
  }
  lastNetError = "";

  const outH = type === "xyzTile" ? width : height;
  const isMap = type === "viewport3857";
  if (!isProbe) nativeMode = type === "nativeTiles3857";
  const isNetSlow = ["net1", "net02", "step"].includes(slowMo);
  const cold = !isProbe && Boolean(msg.coldReload);
  const shouldReplay = !isProbe && (cold || msg.forceReplay || slowMo !== lastSlow);
  if (shouldReplay && (cold || slowMo === "paced")) replay++;
  if (cold || (shouldReplay && isNetSlow)) {
    // Deliberately start the network demonstration cold, including displayed rows.
    const replacement = wasm.rg_engine_new(arenaBytes, bandRows);
    if (!replacement) throw Error("Failed to recreate the streaming engine");
    wasm.rg_engine_free(handle);
    handle = replacement;
    if (!cold) replay++;
  }
  if (!isProbe) lastSlow = slowMo;
  const srcIds = sources.map((url, i) => getOrAssignSourceId(url, msg.inputs?.[i].revision ?? msg.sourceRevision));
  const bindings = srcIds.flatMap((id, i) => [id, msg.inputs?.[i].band ?? 0]);
  if (isProbe) {
    // Headers only: keep the current frame and GPU tiles on screen.
  } else if (nativeMode) {
    if (!gl) throw Error("Native Mesh requires WebGL2");
    native ??= new NativeRenderer(gl, createTex);
    meshOverlay = msg.mesh ?? true;
    resize(width, height);
    curBounds = bounds;
    native.layer(bindings.join(","), replay + "/" + irBytes.join(","));
    if (cold || shouldReplay) requestDraw();
    updateStyle({vmin, vmax, rampKind, resample});
    native.byteCap = msg.gpuBytes ?? native.defaultByteCap;
    wasm.rg_set_native_gpu_budget(handle, native.byteCap);
  } else {
    native?.dispose();
    native = null;
    ensureTextures(width, outH, isMap);
    if (cold) {
      frontBounds = null;
      if (frontTex) clearTex(frontTex);
    }
    backBounds = isMap ? bounds : null;
    curBounds = backBounds;
    presentFrame(!isMap);
  }

  if (!isProbe) wasm.rg_set_budget(handle, arenaBytes, bandRows);
  if (sources.length) applyCoalescing(sources[0]);

  new Uint32Array(memory.buffer, srcIdsPtr, srcIds.length).set(srcIds);

  const t0 = performance.now();
  wasmCpuMs = 0;
  const irLen = irBytes?.byteLength ?? 0;
  const irPtr = irLen ? wasm.rg_alloc(irLen) : 0;
  if (irLen && !irPtr) {
    fail("WASM IR allocation failed");
    return;
  }
  if (irLen) new Uint8Array(memory.buffer, irPtr, irLen).set(irBytes);

  let qid = 0;
  try {
    if (isProbe) {
      qid = wasm.rg_submit_probe(handle, srcIdsPtr, srcIds.length);
    } else if (nativeMode) {
      new Uint32Array(memory.buffer, srcIdsPtr, bindings.length).set(bindings);
      const have = native.have();
      const size = have.length * 4;
      const ptr = wasm.rg_alloc(size);
      try {
        if (size && !ptr) throw Error("Failed to allocate native resident list");
        if (size) new Uint32Array(memory.buffer, ptr, have.length).set(have);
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
        resample,
        vmin,
        vmax,
        rampKind,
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
        resample,
        vmin,
        vmax,
        rampKind,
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
    wasm.rg_free(irPtr, irLen);
  }

  if (qid === 0) {
    const ep = wasm.rg_last_error_ptr(handle);
    const el = wasm.rg_last_error_len(handle);
    fail(new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el)));
    return;
  }

  let firstEmitMs = null;
  let totalBytesIn = 0;
  let httpGets = 0;
  let fragsEmitted = 0;
  let lastProgressPost = 0;
  let done = false;

  let viewSeen = false, stripBytes = 0, frameQuota = 1, paceGate = null;
  const waitForSlice = async () => {
    while (paceGate && runId === activeRunId) await paceGate;
    if (slowMo === "step" && viewSeen && runId === activeRunId) {
      if (stepCredit) stepCredit--;
      else await new Promise((resolve) => stepWaiters.push(resolve));
    }
  };

  const pumpOnce = () => {
    if (paceGate) return;
    if (runId !== activeRunId || done) return;
    let dirty = false;
    while (true) {
      const pollStart = performance.now();
      const code = wasm.rg_poll(handle, 1_000_000n);
      wasmCpuMs += performance.now()-pollStart;
      if (code === 0) {
        break;
      } else if (code === 1) {
        wasm.rg_last_fetch_info(handle, fetchInfoPtr);
        const dv = new DataView(memory.buffer, fetchInfoPtr, 32);
        const fetchId = dv.getBigUint64(0, true);
        const sourceId = Number(dv.getBigUint64(8, true));
        const offset = dv.getBigUint64(16, true);
        const len = dv.getBigUint64(24, true);
        httpGets++;
        totals.httpGets++;
        startFetch(
          runId,
          fetchId,
          sourceIdToUrl.get(sourceId),
          offset,
          len,
          viewSeen ? throttleMbps : 0,
          slowMo, waitForSlice,
          pump,
          () => done,
          (n) => { totalBytesIn += n; },
          () => viewSeen,
          cold,
        );
      } else if (code === 2) {
        const token = wasm.rg_last_emit_rect(handle, rectPtr);
        const r = new Uint32Array(memory.buffer, rectPtr, 4);
        const [x, y, w, h] = [r[0], r[1], r[2], r[3]];
        const ptr = wasm.rg_last_emit_ptr(handle);
        const len = wasm.rg_last_emit_len(handle);
        try { uploadFragment(x, y, w, h, ptr, len); }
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
        native.manifest(new Uint8Array(memory.buffer, ptr, len).slice());
        labelsDue = 0;
        requestDraw();
        self.postMessage({ type: "nativeView", rowStreaming: native.rowStreaming, proof: liveCounters() });
      } else if (code === 7) {
        const token = wasm.rg_last_native_strip(handle, rectPtr);
        try {
          const desc = new Uint32Array(memory.buffer, rectPtr, 10);
          if (desc[0] !== qid) throw Error("Strip belongs to a different query");
          const len = wasm.rg_last_emit_len(handle);
          native.upload(desc, new Float32Array(memory.buffer, wasm.rg_last_emit_ptr(handle), len / 4));
          totals.stripUploads++;
          totals.rows += desc[6];
          stripBytes += len;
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
        if (slowMo === "paced" && --frameQuota === 0) {
          paceGate = new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
          paceGate.then(() => {
            paceGate = null;
            frameQuota = 1;
            pump();
          });
          break;
        }
      } else if (code === 3 && isProbe) {
        done = true;
        // [min_x, min_y, max_x, max_y, width, height] per source, or null without usable georeferencing.
        const footprints = srcIds.map((id) => readF64x6(wasm.rg_source_bounds_3857(handle, id, f64Ptr)));
        self.postMessage({ type: "probed", seq: msg.seq, sources, bounds: footprints,
          bytesMeta: totalBytesIn, httpGets });
        break;
      } else if (code === 3) {
        done = true;
        if (nativeMode) { native.commit(); requestDraw(); }
        else if (isMap && gl && backBounds) {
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
        };
        const nbins = wasm.rg_last_histogram(handle, histPtr, 64);
        const histogram = Array.from(new Uint32Array(memory.buffer, histPtr, nbins));
        self.postMessage({
          type: "done",proof:liveCounters(),stripBytes,
          elapsedMs,
          firstEmitMs,
          totalBytesIn,
          httpGets,
          fragsEmitted,
          stats,
          histogram,
        });
        break;
      } else if (code === 4) {
        if (dirty) presentFrame(!isMap);
        setTimeout(pump, 0);
        break;
      } else if (code === 5) {
        wasm.rg_last_fetch_info(handle, fetchInfoPtr);
        const fid = new DataView(memory.buffer, fetchInfoPtr, 8).getBigUint64(0, true);
        const ctrl = activeControllers.get(fid);
        if (ctrl) {
          ctrl.abort();
          activeControllers.delete(fid);
        }
      } else {
        done = true;
        for (const ctrl of activeControllers.values()) {
          try { ctrl.abort(); } catch {}
        }
        activeControllers.clear();
        const ep = wasm.rg_last_error_ptr(handle);
        const el = wasm.rg_last_error_len(handle);
        let message = el > 0
          ? new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el))
          : "Engine returned failure state";
        // The transport-level cause (HTTP status, CORS/network) is more useful than the engine's generic one.
        if (lastNetError && message.includes("host fetch failed")) message = lastNetError;
        if (isProbe) {
          fail(message);
          break;
        }
        if (code === -2 && nativeMode) {
          self.postMessage({ type: "fallback", reason: message });
          void submit({ ...msg, type: "viewport3857", slowMo: "off" });
          break;
        }
        if (viewSeen) { native.clear(); requestDraw(); }
        self.postMessage({ type: "error", message });
        break;
      }
    }
    if (dirty && !done) {
      presentFrame(!isMap);
    }
  };

  const pump = () => {
    try {
      pumpOnce();
    } catch (err) {
      done = true;
      abortActive();
      if (viewSeen) {
        native.clear();
        requestDraw();
      }
      fail(err.message);
    }
  };


  pump();
}

async function startFetch(runId, fetchId, url, offset, len, throttleMbps, slowMo, waitForSlice, pump, isDone, onBytes, isViewSeen = () => true, noStore = false) {
  const ctrl = new AbortController();
  activeControllers.set(fetchId, ctrl);
  const endInclusive = offset + len - 1n;

  try {
    const resp = await fetch(url, {
      headers: { Range: `bytes=${offset}-${endInclusive}` },
      cache: noStore ? "no-store" : "default",
      signal: ctrl.signal,
    });
    if (runId !== activeRunId || isDone()) return;
    if (observeProto(url)) applyCoalescing(url);

    const crStart = parseContentRangeStart(resp.headers.get("Content-Range"));
    const rc = wasm.rg_response_begin(
      handle,
      fetchId,
      resp.status,
      crStart !== null ? 1 : 0,
      crStart ?? 0n,
    );
    if (rc !== 0) {
      lastNetError = resp.status === 200
        ? "HTTP 200: the server ignored the Range header"
        : resp.status !== 206 ? `HTTP ${resp.status} ${resp.statusText}`.trim() : lastErrorText();
      try { ctrl.abort(); } catch {}
      if (!isDone()) {
        wasm.rg_fetch_end(handle, fetchId, 0);
        pump();
      }
      return;
    }

    const reader = resp.body.getReader();
    const bytesPerMs = throttleMbps > 0 ? (throttleMbps * 1_000_000) / 8 / 1000 : 0;
    const throttleSlice = throttleMbps > 0 ? Math.max(throttleMbps<=0.25 ? 1024 : 4096, Math.floor(bytesPerMs * 16)) : INGEST_SLAB_BYTES;
    const maxSlice = Math.min(slowMo === "step" && isViewSeen() ? 1024 : INGEST_SLAB_BYTES, throttleSlice);

    while (true) {
      const { value, done } = await reader.read();
      if (runId !== activeRunId || isDone()) {
        try { await reader.cancel(); } catch {}
        return;
      }
      if (done) break;

      let pos = 0;
      while (pos < value.byteLength) {
        await waitForSlice();
        if (runId !== activeRunId || isDone()) {
          try { await reader.cancel(); } catch {}
          return;
        }
        const n = Math.min(maxSlice, value.byteLength - pos);
        const sub = value.subarray(pos, pos + n);
        new Uint8Array(memory.buffer, ingestPtr, n).set(sub);
        const ingestStart = performance.now();
        const ok = wasm.rg_ingest_bytes(handle, fetchId, ingestPtr, n);
        wasmCpuMs += performance.now()-ingestStart;
        onBytes(n);
        pos += n;
        if (ok !== 0) {
          try { await reader.cancel(); } catch {}
          try { ctrl.abort(); } catch {}
          if (!isDone()) {
            wasm.rg_fetch_end(handle, fetchId, 0);
            pump();
          }
          return;
        }
        pump();
        if (isDone()) {
          try { await reader.cancel(); } catch {}
          return;
        }
        if (bytesPerMs > 0) {
          const delayMs = n / bytesPerMs;
          if (delayMs >= 1) {
            await new Promise((r) => setTimeout(r, delayMs));
          }
        }
      }
    }

    if (runId !== activeRunId || isDone()) return;
    if (observeProto(url)) applyCoalescing(url);
    wasm.rg_fetch_end(handle, fetchId, 1);
    pump();
  } catch (err) {
    if (runId !== activeRunId || isDone() || err.name === "AbortError") return;
    // fetch() rejects with a bare TypeError on DNS, TLS and CORS failures.
    lastNetError = err.name === "TypeError" ? `network or CORS error: ${err.message}` : err.message;
    wasm.rg_fetch_end(handle, fetchId, 0);
    pump();
  } finally {
    if (activeControllers.get(fetchId)===ctrl) activeControllers.delete(fetchId);
  }
}
