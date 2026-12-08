// Rastergeist raw-WASM Web Worker host (zero wasm-bindgen, zero frameworks).
// Supports both aligned queries (`run`) and continuous Web Mercator EPSG:3857 slippy-map
// queries (`viewport3857` / `xyzTile`) with dual-texture WebGL2 compositing (no blank flashes
// on pan/zoom, instant 60fps camera transforms while new patches stream in!).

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

let nextSourceId = 1;
const urlToSourceId = new Map();
const sourceIdToUrl = new Map();

function getOrAssignSourceId(url) {
  let id = urlToSourceId.get(url);
  if (id === undefined) {
    id = nextSourceId++;
    urlToSourceId.set(url, id);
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
      const rPtr = ex.rg_alloc(16);
      const sPtr = ex.rg_alloc(64);
      const hPtr = ex.rg_alloc(256);
      const idPtr = ex.rg_alloc(MAX_INPUTS * 4);
      const eng = ex.rg_engine_new(16 * 1024 * 1024, 16);
      if (!iPtr || !fPtr || !rPtr || !sPtr || !hPtr || !idPtr || !eng) {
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
      handle = eng;
    })();
  }
  return wasmPromise;
}

function abortActive() {
  activeRunId++;
  for (const ctrl of activeControllers.values()) {
    try { ctrl.abort(); } catch {}
  }
  activeControllers.clear();
  if (wasm && handle) {
    wasm.rg_cancel_active(handle);
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type === "init") {
    canvas = msg.canvas;
    try {
      gl = initWebGL2(canvas);
    } catch (e) {
      self.postMessage({ type: "error", message: "WebGL2 init failed: " + e.message });
      return;
    }
    if (!gl) {
      ctx2d = canvas.getContext("2d");
    }
    await ensureWasm();
    self.postMessage({ type: "ready", renderer: gl ? "webgl2" : "2d" });
    return;
  }
  if (msg.type === "cancel") {
    abortActive();
    self.postMessage({ type: "cancelled" });
    return;
  }
  if (msg.type === "camera") {
    // Silky 60fps preview transform of both backTex and frontTex while user pans/zooms!
    curBounds = msg.bounds;
    if (gl && (frontBounds || backBounds)) {
      presentFrame(false);
    }
    return;
  }
  if (msg.type === "run" || msg.type === "viewport3857" || msg.type === "xyzTile") {
    await runQuery(msg);
  }
};

function parseContentRangeStart(header) {
  if (!header) return null;
  const m = /^bytes\s+(\d+)-/.exec(header);
  return m ? BigInt(m[1]) : null;
}

async function runQuery(msg) {
  abortActive();
  const runId = activeRunId;
  await ensureWasm();
  if (runId !== activeRunId) return;

  const {
    type,
    sources,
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
    throttleMbps = 0,
    vmin,
    vmax,
    rampKind,
  } = msg;

  if (sources.length > MAX_INPUTS) {
    self.postMessage({ type: "error", message: `Too many sources (${sources.length} > ${MAX_INPUTS})` });
    return;
  }

  const outH = type === "xyzTile" ? width : height;
  const isMap = type === "viewport3857";
  try {
    ensureTextures(width, outH, isMap);
  } catch (e) {
    self.postMessage({ type: "error", message: e.message });
    return;
  }

  if (isMap && bounds) {
    backBounds = bounds;
    curBounds = bounds;
    presentFrame(false);
  } else {
    backBounds = null;
    curBounds = null;
    presentFrame(true);
  }

  wasm.rg_set_budget(handle, arenaBytes, bandRows);

  const srcIds = sources.map(getOrAssignSourceId);
  new Uint32Array(memory.buffer, srcIdsPtr, srcIds.length).set(srcIds);

  const t0 = performance.now();
  const irPtr = wasm.rg_alloc(irBytes.byteLength);
  if (!irPtr) {
    self.postMessage({ type: "error", message: "WASM IR allocation failed" });
    return;
  }
  new Uint8Array(memory.buffer, irPtr, irBytes.byteLength).set(irBytes);

  let qid = 0;
  if (type === "viewport3857") {
    qid = wasm.rg_submit_viewport_3857(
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
  wasm.rg_free(irPtr, irBytes.byteLength);

  if (qid === 0) {
    const ep = wasm.rg_last_error_ptr(handle);
    const el = wasm.rg_last_error_len(handle);
    const message = new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el));
    self.postMessage({ type: "error", message });
    return;
  }

  let firstEmitMs = null;
  let totalBytesIn = 0;
  let httpGets = 0;
  let fragsEmitted = 0;
  let lastProgressPost = 0;
  let done = false;

  const pump = () => {
    if (runId !== activeRunId || done) return;
    let dirty = false;
    while (true) {
      const code = wasm.rg_poll(handle, 1_000_000n);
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
        startFetch(
          runId,
          fetchId,
          sourceIdToUrl.get(sourceId),
          offset,
          len,
          throttleMbps,
          pump,
          () => done,
          (n) => { totalBytesIn += n; },
        );
      } else if (code === 2) {
        const token = wasm.rg_last_emit_rect(handle, rectPtr);
        const r = new Uint32Array(memory.buffer, rectPtr, 4);
        const [x, y, w, h] = [r[0], r[1], r[2], r[3]];
        const ptr = wasm.rg_last_emit_ptr(handle);
        const len = wasm.rg_last_emit_len(handle);
        uploadFragment(x, y, w, h, ptr, len);
        wasm.rg_release_frag(handle, token);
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
      } else if (code === 3) {
        done = true;
        if (isMap && gl && backBounds) {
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
          type: "done",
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
        const message = el > 0
          ? new TextDecoder().decode(new Uint8Array(memory.buffer, ep, el))
          : "Engine returned failure state";
        self.postMessage({ type: "error", message });
        break;
      }
    }
    if (dirty && !done) {
      presentFrame(!isMap);
    }
  };

  pump();
}

async function startFetch(runId, fetchId, url, offset, len, throttleMbps, pump, isDone, onBytes) {
  const ctrl = new AbortController();
  activeControllers.set(fetchId, ctrl);
  const endInclusive = offset + len - 1n;

  try {
    const resp = await fetch(url, {
      headers: { Range: `bytes=${offset}-${endInclusive}` },
      signal: ctrl.signal,
    });
    if (runId !== activeRunId || isDone()) return;

    const crStart = parseContentRangeStart(resp.headers.get("Content-Range"));
    const rc = wasm.rg_response_begin(
      handle,
      fetchId,
      resp.status,
      crStart !== null ? 1 : 0,
      crStart ?? 0n,
    );
    if (rc !== 0) {
      try { ctrl.abort(); } catch {}
      if (!isDone()) {
        wasm.rg_fetch_end(handle, fetchId, 0);
        pump();
      }
      return;
    }

    const reader = resp.body.getReader();
    const bytesPerMs = throttleMbps > 0 ? (throttleMbps * 1_000_000) / 8 / 1000 : 0;
    const throttleSlice = throttleMbps > 0 ? Math.max(4096, Math.floor(bytesPerMs * 16)) : INGEST_SLAB_BYTES;
    const maxSlice = Math.min(INGEST_SLAB_BYTES, throttleSlice);

    while (true) {
      const { value, done } = await reader.read();
      if (runId !== activeRunId || isDone()) {
        try { await reader.cancel(); } catch {}
        return;
      }
      if (done) break;

      let pos = 0;
      while (pos < value.byteLength) {
        if (runId !== activeRunId || isDone()) {
          try { await reader.cancel(); } catch {}
          return;
        }
        const n = Math.min(maxSlice, value.byteLength - pos);
        const sub = value.subarray(pos, pos + n);
        new Uint8Array(memory.buffer, ingestPtr, n).set(sub);
        const ok = wasm.rg_ingest_bytes(handle, fetchId, ingestPtr, n);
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
    wasm.rg_fetch_end(handle, fetchId, 1);
    pump();
  } catch (err) {
    if (runId !== activeRunId || isDone() || err.name === "AbortError") return;
    wasm.rg_fetch_end(handle, fetchId, 0);
    pump();
  } finally {
    activeControllers.delete(fetchId);
  }
}
