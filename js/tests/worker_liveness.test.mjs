import assert from "node:assert/strict";
import test from "node:test";
import { gpu } from "./gl_mock.mjs";

function encodeSeries(samples) {
  const buf = new ArrayBuffer(8 + 64 * samples.length);
  const dv = new DataView(buf);
  dv.setUint32(0, samples.length, true);
  dv.setUint32(4, 0, true);
  const statuses = ["ok", "nodata", "outside", "sparse", "not-resident", "error"];
  samples.forEach((s, i) => {
    const base = 8 + i * 64;
    dv.setFloat64(base + 0, s.scene, true);
    dv.setFloat64(base + 8, s.valid ? 1 : 0, true);
    dv.setFloat64(base + 16, s.value ?? 0, true);
    dv.setFloat64(base + 24, s.raw ?? 0, true);
    dv.setFloat64(base + 32, s.ifd ?? 0, true);
    dv.setFloat64(base + 40, s.srcX ?? 0, true);
    dv.setFloat64(base + 48, s.srcY ?? 0, true);
    dv.setFloat64(base + 56, statuses.indexOf(s.status), true);
  });
  return new Uint8Array(buf);
}

async function createMockWorker(t, {
  warmSamples = [], gl = null, onSubmit = null, canvas = null, wasmResponse = null, instantiate = "mock",
  expectReady = true, init = {}, imageData = true, exports = {},
} = {}) {
  const mem = new WebAssembly.Memory({ initial: 16 });
  let bump = 65536;
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  const sourcesByKey = new Map();
  const urlById = new Map();
  let nextSourceId = 1;
  let nextQid = 1;
  const pollQueue = [];

  function writeEvent(outPtr, code, payload) {
    const dv = new DataView(mem.buffer, outPtr);
    dv.setUint32(0, code, true);
    dv.setUint32(4, payload.length, true);
    new Uint8Array(mem.buffer, outPtr + 8, payload.length).set(payload);
    return 8 + payload.length;
  }

  const fakeWasm = {
    memory: mem,
    rg_abi_version: () => 6,
    rg_source_capabilities: () => 1, // display profile: the worker verifies every capability mask
    rg_alloc(n) { const p = bump; bump = (bump + n + 15) & ~15; return p; },
    rg_free() {},
    rg_engine_new: () => 1,
    rg_engine_free() {},
    rg_decode_epoch: () => 1,
    rg_set_external_jpeg() {},
    rg_activate_decoder() {},
    rg_decode_backlog: () => 0,
    rg_command(_handle, inPtr, inLen, outPtr) {
      const dv = new DataView(mem.buffer, inPtr, inLen);
      const op = dv.getUint32(0, true);
      const readStr = (off) => {
        const len = dv.getUint32(off, true);
        return [dec.decode(new Uint8Array(mem.buffer, inPtr + off + 4, len)), off + 4 + len];
      };
      if (op === 12) { // limits -> EV.limits (19)
        const b = new Uint8Array(24);
        const bv = new DataView(b.buffer);
        [256, 256, 4096, 256, 256, 8].forEach((v, i) => bv.setUint32(i * 4, v, true));
        return writeEvent(outPtr, 19, b);
      }
      if (op === 9) { // resolveSource -> EV.source (16)
        const [url, o1] = readStr(4);
        const [rev] = readStr(o1);
        const key = `${url}\0${rev}`;
        let id = sourcesByKey.get(key);
        if (!id) { id = nextSourceId++; sourcesByKey.set(key, id); urlById.set(id, url); }
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, id, true);
        return writeEvent(outPtr, 16, b);
      }
      if (op === 10) { // resolveOrigin -> EV.origin (17)
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, 1, true);
        return writeEvent(outPtr, 17, b);
      }
      if (op === 11) { // sourceUrl -> EV.url (18)
        const id = dv.getUint32(4, true);
        const url = urlById.get(id);
        if (!url) return writeEvent(outPtr, 18, new Uint8Array(0));
        const u = enc.encode(url);
        const b = new Uint8Array(4 + u.length);
        new DataView(b.buffer).setUint32(0, u.length, true);
        b.set(u, 4);
        return writeEvent(outPtr, 18, b);
      }
      if (op === 16) { // submit -> EV.submitted (1)
        const qid = nextQid++;
        onSubmit?.(qid);
        pollQueue.push({ code: 3, query: qid });
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, qid, true);
        return writeEvent(outPtr, 1, b);
      }
      if (op === 62) { // inspectSeries -> EV.series (4)
        return writeEvent(outPtr, 4, encodeSeries(warmSamples));
      }
      if (op === 69) {
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, 0xffffffff, true);
        return writeEvent(outPtr, 35, b);
      }
      if (op === 28) return writeEvent(outPtr, 27, new Uint8Array(8));
      if (op === 25) return writeEvent(outPtr, 24, new Uint8Array(0));
      if (op === 26) return writeEvent(outPtr, 25, new Uint8Array(4));
      if (op === 22) return writeEvent(outPtr, 21, new Uint8Array(0));
      if (op === 23) return writeEvent(outPtr, 22, new Uint8Array(64));
      if (op === 41) return writeEvent(outPtr, 30, new Uint8Array(0));
      if (op === 49) return writeEvent(outPtr, 34, new Uint8Array(256));
      if (op === 73) return writeEvent(outPtr, 37, new Uint8Array(256));
      return 0;
    },
    rg_poll(_handle, _now, _budget, outPtr) {
      const next = pollQueue.shift() ?? { code: 0, query: 0 };
      const dv = new DataView(mem.buffer, outPtr);
      dv.setInt32(0, next.code, true);
      dv.setUint32(4, next.query ?? 0, true);
      if (next.code === 3) {
        dv.setUint32(8, 84, true);
        dv.setUint32(12, 0, true);
        new Uint8Array(mem.buffer, outPtr + 16, 84).fill(0);
        return 100;
      }
      dv.setUint32(8, 0, true);
      dv.setUint32(12, 0, true);
      return 16;
    },
  };
  // `exports` overrides the fake planner exports; an `undefined` value removes one.
  for (const [k, v] of Object.entries(exports)) {
    if (v === undefined) delete fakeWasm[k];
    else fakeWasm[k] = v;
  }

  const prevSelf = globalThis.self;
  const prevFetch = globalThis.fetch;
  const prevRAF = globalThis.requestAnimationFrame;
  const prevCAF = globalThis.cancelAnimationFrame;
  const prevInstantiate = WebAssembly.instantiateStreaming;

  const events = [];
  const rafQueue = [];
  const fills = [];
  const scope = {
    location: { href: "https://app.example.test/worker.js", origin: "https://app.example.test" },
    postMessage: (m) => events.push(m),
  };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = (cb) => {
    rafQueue.push(cb);
    return rafQueue.length;
  };
  globalThis.cancelAnimationFrame = (id) => {
    rafQueue[id - 1] = null;
  };
  if (instantiate === "mock") {
    WebAssembly.instantiateStreaming = async () => ({ module: {}, instance: { exports: fakeWasm } });
  }
  // "buffered" / "buffered-real": a runtime with only WebAssembly.instantiate (restored below).
  const bufferedInputs = [];
  if (instantiate === "buffered" || instantiate === "buffered-real") {
    delete WebAssembly.instantiateStreaming;
    const real = WebAssembly.instantiate;
    t.mock.method(WebAssembly, "instantiate", async (bytes, imports) => {
      bufferedInputs.push(bytes);
      if (instantiate === "buffered-real") return real.call(WebAssembly, bytes, imports);
      return { module: {}, instance: { exports: fakeWasm } };
    });
  }
  const wasmFetches = [];
  globalThis.fetch = async (url) => {
    if (String(url).endsWith(".wasm")) {
      wasmFetches.push(String(url));
      if (wasmResponse) return wasmResponse();
      return new Response(new Uint8Array(0), { status: 200 });
    }
    return new Response(new Uint8Array(0), { status: 404 });
  };

  t.after(() => {
    globalThis.self = prevSelf;
    globalThis.fetch = prevFetch;
    globalThis.requestAnimationFrame = prevRAF;
    globalThis.cancelAnimationFrame = prevCAF;
    WebAssembly.instantiateStreaming = prevInstantiate;
  });

  // The 2D present path needs the ImageData constructor (Node has none).
  const ownImageData = imageData && typeof globalThis.ImageData !== "function";
  if (ownImageData) {
    globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };
    t.after(() => { delete globalThis.ImageData; });
  }

  const workerUrl = new URL("../host/worker.js", import.meta.url);
  await import(`${workerUrl}?liveness=${Math.random()}`);
  const send = (msg) => scope.onmessage({ data: msg });
  const ctx2d = {
    fillStyle: "",
    fillRect(x, y, w, h) { fills.push({ style: this.fillStyle, x, y, w, h }); },
    clearRect() {},
    drawImage() {},
    putImageData() {},
    createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
  };

  await send({
    type: "init",
    canvas: canvas ?? {
      width: 16,
      height: 16,
      getContext: (kind) => (kind === "webgl2" ? gl : kind === "2d" ? ctx2d : null),
      addEventListener() {},
    },
    diskCache: "off",
    ...init,
  });
  if (expectReady) assert.ok(events.some((e) => e.type === "ready"));

  const flushRaf = () => {
    const pending = rafQueue.splice(0, rafQueue.length);
    for (const cb of pending) cb?.(performance.now());
  };

  return { send, events, fills, rafQueue, flushRaf, wasmFetches, ctx2d, bufferedInputs };
}

test("hidden cancel({ clear: true }) schedules a blank draw on visibility restoration", async (t) => {
  const w = await createMockWorker(t);
  w.fills.length = 0;

  // Hide the page, then cancel with clear: true while hidden.
  await w.send({ type: "visibility", hidden: true });
  await w.send({ type: "cancel", clear: true });
  assert.equal(w.rafQueue.filter(Boolean).length, 0, "no draw scheduled while hidden");
  assert.equal(w.fills.length, 0, "canvas not blanked yet while hidden");

  // Show the page again: resumeQuery is null, but frameCleared is true, so a blank draw must be scheduled.
  await w.send({ type: "visibility", hidden: false });
  assert.equal(w.rafQueue.filter(Boolean).length, 1, "visibility restoration must schedule a blank draw");

  w.flushRaf();
  assert.equal(w.fills.length, 1, "blank draw must fill the canvas with background color");
  assert.equal(w.fills[0].style, "#0b0f17");
});

test("fetching inspectSeries emits seriesStarted before warm samples; cache-only stays interruption-free", async (t) => {
  const warmSamples = [
    { scene: 0, valid: true, value: 42.5, raw: 42.5, ifd: 0, srcX: 1, srcY: 1, status: "ok" },
    { scene: 1, valid: false, value: 0, raw: 0, ifd: 0, srcX: 0, srcY: 0, status: "not-resident" },
  ];
  const w = await createMockWorker(t, { warmSamples });

  // 1. Cache-only inspectSeries ({ fetch: false }): emits warm sample + inspectedSeries, NO seriesStarted.
  w.events.length = 0;
  await w.send({
    type: "inspectSeries",
    seq: 10,
    x: 1,
    y: 1,
    level: 0,
    fetch: false,
    scenes: [
      { url: "https://tiles.example.test/s0.tif", id: "s0" },
      { url: "https://tiles.example.test/s1.tif", id: "s1" },
    ],
    irBytes: new Uint8Array([0]),
  });
  const cacheOnlyTypes = w.events.filter((e) => e.seq === 10).map((e) => e.type);
  assert.equal(cacheOnlyTypes.includes("seriesStarted"), false, "cache-only inspectSeries must not emit seriesStarted");
  assert.deepEqual(cacheOnlyTypes, ["seriesSample", "seriesSample", "inspectedSeries"]);

  // 2. Fetching inspectSeries ({ fetch: true }) with 1 warm + 1 not-resident scene:
  //    replaces the active render, so seriesStarted MUST precede the warm seriesSample.
  w.events.length = 0;
  await w.send({
    type: "inspectSeries",
    seq: 11,
    x: 1,
    y: 1,
    level: 0,
    fetch: true,
    scenes: [
      { url: "https://tiles.example.test/s0.tif", id: "s0" },
      { url: "https://tiles.example.test/s1.tif", id: "s1" },
    ],
    irBytes: new Uint8Array([0]),
  });
  const fetchEvents = w.events.filter((e) => e.seq === 11);
  const startedIdx = fetchEvents.findIndex((e) => e.type === "seriesStarted");
  const firstSampleIdx = fetchEvents.findIndex((e) => e.type === "seriesSample");
  assert.ok(startedIdx >= 0, "fetching inspectSeries must emit seriesStarted");
  assert.ok(firstSampleIdx > startedIdx, `seriesStarted (${startedIdx}) must precede warm seriesSample (${firstSampleIdx})`);
});

test("failed final Patches.swap() fails the active render instead of emitting done", async (t) => {
  const g = gpu();
  // Fault checkFramebufferStatus right when submit() finishes allocating and starts polling Done.
  const w = await createMockWorker(t, {
    gl: g.gl,
    onSubmit() {
      g.gl.checkFramebufferStatus = () => "INCOMPLETE";
    },
  });
  w.events.length = 0;

  await w.send({
    type: "viewport3857",
    sources: ["https://tiles.example.test/scene.tif"],
    inputs: [{ url: "https://tiles.example.test/scene.tif", band: 0 }],
    irBytes: new Uint8Array([0]),
    bounds: [0, 0, 16, 16],
    width: 16,
    height: 16,
    arenaBytes: 1 << 20,
    bandRows: 4,
    vmin: 0,
    vmax: 1,
    rampKind: 0,
    slowMo: "off",
    sliceMs: 5000,
  });

  assert.equal(w.events.some((e) => e.type === "done"), false, "failed swap must never emit done");
  assert.ok(
    w.events.some((e) => e.type === "error" && /patch mask clear failed/i.test(e.message)),
    `expected render error on failed swap, got: ${JSON.stringify(w.events)}`
  );
});

// ---- Startup faults (#268): no false `ready`, one classified error, no WASM fetch when the
// browser cannot run it. ----

import { CONTROL_MODULE, SIMD_MODULE, STARTUP_ERROR, preflightWasm, loadWasmModule } from "../host/wasm_startup.js";

const WASM_HEADER = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
// memory + `rg_abi_version() -> abi`, nothing else.
const abiModule = (abi) => Uint8Array.of(
  ...WASM_HEADER,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
  0x03, 0x02, 0x01, 0x00,
  0x05, 0x03, 0x01, 0x00, 0x01,
  0x07, 0x1b, 0x02,
  0x06, ...new TextEncoder().encode("memory"), 0x02, 0x00,
  0x0e, ...new TextEncoder().encode("rg_abi_version"), 0x00, 0x00,
  0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, abi, 0x0b,
);
// Imports `env.f`: a build for another host.
const importingModule = Uint8Array.of(
  ...WASM_HEADER,
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
  0x02, 0x09, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x01, 0x66, 0x00, 0x00,
);
const wasmResponse = (bytes, type = "application/wasm", status = 200) => () =>
  new Response(bytes, { status, headers: type ? { "Content-Type": type } : {} });

function startupErrors(w) {
  return w.events.filter((e) => e.type === "error");
}
function assertStartupFailure(w, code, pattern) {
  assert.equal(w.events.some((e) => e.type === "ready"), false, "no false ready");
  const errors = startupErrors(w);
  assert.equal(errors.length, 1, `exactly one startup error: ${JSON.stringify(w.events)}`);
  assert.equal(errors[0].code, code);
  assert.equal(errors[0].fatal, true);
  assert.equal(errors[0].startup, true);
  if (pattern) assert.match(errors[0].message, pattern);
  return errors[0];
}

test("preflight modules: the control and SIMD128 modules validate on this runtime", async () => {
  assert.equal(WebAssembly.validate(CONTROL_MODULE), true);
  assert.equal(WebAssembly.validate(SIMD_MODULE), true);
  await preflightWasm();
  assert.equal(WebAssembly.validate(abiModule(5)), true);
  assert.equal(WebAssembly.validate(importingModule), true);
});

test("preflight distinguishes missing WebAssembly, a broken runtime, no SIMD128 and blocked compile", async () => {
  const real = WebAssembly;
  const fake = (over) => ({ validate: (b) => real.validate(b), compile: (b) => real.compile(b), instantiate() {}, ...over });
  const code = async (W) => (await preflightWasm(W).then(() => null, (e) => e))?.code ?? null;
  assert.equal(await code(null), STARTUP_ERROR.WASM_UNAVAILABLE);
  assert.equal(await code({}), STARTUP_ERROR.WASM_UNAVAILABLE);
  assert.equal(await code(fake({ validate: () => false })), STARTUP_ERROR.WASM_UNAVAILABLE, "a runtime rejecting everything is not 'no SIMD'");
  assert.equal(await code(fake({ validate: () => { throw new Error("boom"); } })), STARTUP_ERROR.WASM_UNAVAILABLE);
  assert.equal(await code(fake({ validate: (b) => b !== SIMD_MODULE })), STARTUP_ERROR.SIMD_UNSUPPORTED);
  const csp = new WebAssembly.CompileError("Refused to compile or instantiate WebAssembly module because 'wasm-unsafe-eval' is not an allowed source");
  const blocked = await preflightWasm(fake({ compile: async () => { throw csp; } })).catch((e) => e);
  assert.equal(blocked.code, STARTUP_ERROR.COMPILE_BLOCKED);
  assert.match(blocked.message, /wasm-unsafe-eval/);
  assert.equal(blocked.cause, csp);
  assert.equal(await code(fake({})), null);
});

test("loadWasmModule keeps network, HTTP, MIME, corrupt and ABI failures distinguishable", async () => {
  const load = (resp, opts = {}) => loadWasmModule("https://app.test/rg_wasm.wasm", {
    fetch: typeof resp === "function" ? resp : async () => resp, ...opts,
  }).then(() => null, (e) => e);
  const network = await load(async () => { throw new TypeError("Failed to fetch"); });
  assert.equal(network.code, STARTUP_ERROR.FETCH_FAILED);
  const missing = await load(new Response("not found", { status: 404, statusText: "Not Found" }));
  assert.equal(missing.code, STARTUP_ERROR.HTTP_STATUS);
  assert.equal(missing.status, 404);
  assert.match(missing.message, /HTTP 404 Not Found/);
  const html = await load(new Response(abiModule(6), { headers: { "Content-Type": "text/html; charset=utf-8" } }));
  assert.equal(html.code, STARTUP_ERROR.MIME_TYPE);
  assert.match(html.message, /"text\/html".*application\/wasm/);
  const untyped = await load(new Response(abiModule(6)));
  assert.equal(untyped.code, STARTUP_ERROR.MIME_TYPE);
  const corrupt = await load(new Response(Uint8Array.of(...WASM_HEADER, 0xff, 0xff), { headers: { "Content-Type": "application/wasm" } }));
  assert.equal(corrupt.code, STARTUP_ERROR.INVALID_MODULE);
  const html404 = await load(new Response("<html>", { headers: { "Content-Type": "application/wasm" } }));
  assert.equal(html404.code, STARTUP_ERROR.INVALID_MODULE);
  const linked = await load(new Response(importingModule, { headers: { "Content-Type": "application/wasm" } }));
  assert.equal(linked.code, STARTUP_ERROR.ABI_MISMATCH);
  const stale = await load(new Response(abiModule(5), { headers: { "Content-Type": "application/wasm" } }), {
    checkExports: (ex) => ex.rg_abi_version() !== 6 && `expected 6, got ${ex.rg_abi_version()}`,
  });
  assert.equal(stale.code, STARTUP_ERROR.ABI_MISMATCH);
  assert.match(stale.message, /expected 6, got 5/);
  const codes = [network, missing, html, corrupt, stale].map((e) => e.code);
  assert.equal(new Set(codes).size, codes.length, "every fault has its own code");
});

for (const [name, getContext] of [
  ["both context requests return null", () => null],
  ["both context requests throw", () => { throw new DOMException("context creation failed", "InvalidStateError"); }],
  ["webgl2 is null and 2d is not a real 2D context", (kind) => (kind === "2d" ? {} : null)],
]) {
  test(`${name}: one no-drawing-surface error, no ready, no WASM fetch`, async (t) => {
    const w = await createMockWorker(t, {
      expectReady: false,
      canvas: { width: 8, height: 8, getContext, addEventListener() {} },
    });
    assertStartupFailure(w, STARTUP_ERROR.NO_DRAWING_SURFACE, /Neither a WebGL2 nor a 2D context/);
    assert.deepEqual(w.wasmFetches, []);
  });
}

test("a missing canvas fails startup with no-drawing-surface", async (t) => {
  const w = await createMockWorker(t, { expectReady: false, init: { canvas: undefined } });
  assertStartupFailure(w, STARTUP_ERROR.NO_DRAWING_SURFACE);
  assert.deepEqual(w.wasmFetches, []);
});

test("a throwing webgl2 request falls back to a real 2D context and reports renderer 2d", async (t) => {
  let ctx2d;
  const w = await createMockWorker(t, {
    canvas: {
      width: 8, height: 8, addEventListener() {},
      getContext(kind) {
        if (kind === "webgl2") throw new Error("GPU process unavailable");
        return (ctx2d = { fillStyle: "", fillRect() {}, putImageData() {} });
      },
    },
  });
  const ready = w.events.filter((e) => e.type === "ready");
  assert.equal(ready.length, 1);
  assert.equal(ready[0].renderer, "2d");
  assert.ok(ctx2d);
  assert.equal(startupErrors(w).length, 0);
});

for (const [name, mock, code] of [
  ["unsupported SIMD128", { validate: (b) => b !== SIMD_MODULE && b.length > 0 }, STARTUP_ERROR.SIMD_UNSUPPORTED],
  ["missing WebAssembly validation", { validate: () => false }, STARTUP_ERROR.WASM_UNAVAILABLE],
  ["CSP-blocked compilation", { compile: async () => { throw new WebAssembly.CompileError("Refused to compile"); } }, STARTUP_ERROR.COMPILE_BLOCKED],
]) {
  test(`${name} fails startup cleanly before fetching either WASM binary`, async (t) => {
    for (const [key, fn] of Object.entries(mock)) t.mock.method(WebAssembly, key, fn);
    const w = await createMockWorker(t, { expectReady: false });
    assertStartupFailure(w, code, /^WASM init failed: /);
    assert.deepEqual(w.wasmFetches, [], "no WASM binary was fetched");
  });
}

test("SIMD preflight failure in analysis mode also skips the analysis binary", async (t) => {
  t.mock.method(WebAssembly, "validate", (b) => b !== SIMD_MODULE);
  const w = await createMockWorker(t, { expectReady: false, init: { analysis: true } });
  assertStartupFailure(w, STARTUP_ERROR.SIMD_UNSUPPORTED);
  assert.deepEqual(w.wasmFetches, []);
});

for (const [name, response, code, pattern] of [
  ["404", wasmResponse("missing", "text/html", 404), STARTUP_ERROR.HTTP_STATUS, /HTTP 404/],
  ["wrong MIME", wasmResponse(abiModule(6), "text/plain"), STARTUP_ERROR.MIME_TYPE, /application\/wasm/],
  ["corrupt bytes", wasmResponse(Uint8Array.of(...WASM_HEADER, 0x0b, 0x01)), STARTUP_ERROR.INVALID_MODULE, /not a valid WebAssembly module/],
  ["ABI version mismatch", wasmResponse(abiModule(5)), STARTUP_ERROR.ABI_MISMATCH, /expected 6, got 5/],
  ["missing engine exports", wasmResponse(abiModule(6)), STARTUP_ERROR.ABI_MISMATCH, /missing exports rg_alloc/],
  ["unsatisfiable imports", wasmResponse(importingModule), STARTUP_ERROR.ABI_MISMATCH, /imports/],
]) {
  test(`worker startup: ${name} is reported as ${code} after the preflight`, async (t) => {
    const w = await createMockWorker(t, { expectReady: false, instantiate: "real", wasmResponse: response });
    const error = assertStartupFailure(w, code, pattern);
    assert.equal(w.wasmFetches.length, 1, "exactly one fetch of the planner binary");
    if (code === STARTUP_ERROR.HTTP_STATUS) assert.equal(error.status, 404);
  });
}

// ---- Startup review follow-ups (#268) ----

test("loadWasmModule instantiates from a buffered body when instantiateStreaming is absent", async () => {
  const real = WebAssembly;
  const inputs = [];
  const W = {
    instantiate: (bytes, imports) => { inputs.push(bytes); return real.instantiate(bytes, imports); },
    CompileError: real.CompileError,
    LinkError: real.LinkError,
  };
  const load = (resp, opts = {}) => loadWasmModule("https://app.test/rg_wasm.wasm", {
    fetch: async () => resp, W, ...opts,
  }).then((r) => r, (e) => e);
  // The buffered path does not depend on the Content-Type.
  const ok = await load(new Response(abiModule(6), { headers: { "Content-Type": "application/octet-stream" } }));
  assert.equal(ok.instance.exports.rg_abi_version(), 6);
  assert.ok(inputs[0] instanceof ArrayBuffer, "instantiate receives the response body");
  const corrupt = await load(new Response(Uint8Array.of(...WASM_HEADER, 0xff, 0xff)));
  assert.equal(corrupt.code, STARTUP_ERROR.INVALID_MODULE);
  const linked = await load(new Response(importingModule));
  assert.equal(linked.code, STARTUP_ERROR.ABI_MISMATCH);
  const missing = await load(new Response("not found", { status: 404 }));
  assert.equal(missing.code, STARTUP_ERROR.HTTP_STATUS);
  const truncated = await load({ ok: true, status: 200, headers: new Headers(), arrayBuffer: async () => { throw new TypeError("network error"); } });
  assert.equal(truncated.code, STARTUP_ERROR.FETCH_FAILED);
  assert.match(truncated.message, /network error/);
  // A runtime with neither entry point is rejected by the preflight before any fetch.
  const none = await preflightWasm({ validate: () => true, compile: async () => {} }).catch((e) => e);
  assert.equal(none.code, STARTUP_ERROR.WASM_UNAVAILABLE);
});

test("worker startup on an instantiate-only runtime reaches ready through the buffered loader", async (t) => {
  const w = await createMockWorker(t, { instantiate: "buffered" });
  assert.equal(typeof WebAssembly.instantiateStreaming, "undefined");
  assert.equal(w.events.filter((e) => e.type === "ready").length, 1);
  assert.equal(startupErrors(w).length, 0);
  assert.equal(w.wasmFetches.length, 1);
  assert.equal(w.bufferedInputs.length, 1);
  assert.ok(w.bufferedInputs[0] instanceof ArrayBuffer);
});

test("worker startup on an instantiate-only runtime still classifies a stale binary", async (t) => {
  const w = await createMockWorker(t, { expectReady: false, instantiate: "buffered-real", wasmResponse: wasmResponse(abiModule(5)) });
  assertStartupFailure(w, STARTUP_ERROR.ABI_MISMATCH, /expected 6, got 5/);
});

for (const [name, exports, pattern] of [
  ["no rg_abi_version", { rg_abi_version: undefined }, /missing export rg_abi_version/],
  ["rg_abi_version not a function", { rg_abi_version: 6 }, /missing export rg_abi_version/],
  ["no rg_set_external_jpeg", { rg_set_external_jpeg: undefined }, /missing exports rg_set_external_jpeg/],
  ["no rg_decode_epoch", { rg_decode_epoch: undefined }, /missing exports rg_decode_epoch/],
  ["no rg_activate_decoder or rg_decode_backlog", { rg_activate_decoder: undefined, rg_decode_backlog: undefined },
    /missing exports rg_activate_decoder, rg_decode_backlog/],
  ["no rg_free", { rg_free: undefined }, /missing exports rg_free/],
]) {
  test(`worker startup: ${name} is wasm-abi-mismatch before decoders are configured`, async (t) => {
    const w = await createMockWorker(t, { expectReady: false, exports });
    assertStartupFailure(w, STARTUP_ERROR.ABI_MISMATCH, pattern);
  });
}

for (const [name, opts] of [
  ["a 2D context without fillRect", { ctx: { putImageData() {} } }],
  ["a 2D context without putImageData", { ctx: { fillRect() {} } }],
  ["a worker scope without ImageData", { ctx: { fillRect() {}, putImageData() {} }, imageData: false }],
]) {
  test(`${name} is no-drawing-surface, with no ready and no WASM fetch`, async (t) => {
    const hadImageData = typeof globalThis.ImageData === "function";
    const w = await createMockWorker(t, {
      expectReady: false,
      imageData: opts.imageData ?? true,
      canvas: { width: 8, height: 8, addEventListener() {}, getContext: (kind) => (kind === "2d" ? opts.ctx : null) },
    });
    if (!hadImageData && opts.imageData === false) assert.equal(typeof globalThis.ImageData, "undefined");
    assertStartupFailure(w, STARTUP_ERROR.NO_DRAWING_SURFACE, /fillRect\/putImageData\/ImageData/);
    assert.deepEqual(w.wasmFetches, []);
  });
}
