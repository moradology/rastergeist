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

async function createMockWorker(t, { warmSamples = [], gl = null, onSubmit = null } = {}) {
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
    rg_abi_version: () => 5,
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
  WebAssembly.instantiateStreaming = async () => ({ module: {}, instance: { exports: fakeWasm } });
  globalThis.fetch = async (url) => {
    if (String(url).endsWith(".wasm")) return new Response(new Uint8Array(0), { status: 200 });
    return new Response(new Uint8Array(0), { status: 404 });
  };

  t.after(() => {
    globalThis.self = prevSelf;
    globalThis.fetch = prevFetch;
    globalThis.requestAnimationFrame = prevRAF;
    globalThis.cancelAnimationFrame = prevCAF;
    WebAssembly.instantiateStreaming = prevInstantiate;
  });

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
    canvas: {
      width: 16,
      height: 16,
      getContext: (kind) => (kind === "webgl2" ? gl : kind === "2d" ? ctx2d : null),
      addEventListener() {},
    },
    diskCache: "off",
  });
  assert.ok(events.some((e) => e.type === "ready"));

  const flushRaf = () => {
    const pending = rafQueue.splice(0, rafQueue.length);
    for (const cb of pending) cb?.(performance.now());
  };

  return { send, events, fills, rafQueue, flushRaf };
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
