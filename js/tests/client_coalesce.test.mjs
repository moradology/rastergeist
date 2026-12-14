// Render dedup + trailing-edge coalescing of RastergeistClient (zero dependencies).
// Run: node --test js/tests/client_coalesce.test.mjs

import { test, describe, afterEach, mock } from "node:test";
import assert from "node:assert/strict";

import { RastergeistClient, compileFormula } from "../rastergeist.js";

const RENDER_TYPES = ["nativeTiles3857", "nativeMosaic3857", "viewport3857"];

class MockWorker {
  constructor() { this.posted = []; this.onmessage = null; this.onerror = null; }
  postMessage(msg) { this.posted.push(msg); }
  terminate() {}
  emit(data) { this.onmessage?.({ data }); }
  count(type) { return this.posted.filter((m) => m.type === type).length; }
  renders() { return this.posted.filter((m) => RENDER_TYPES.includes(m.type)).length; }
  last(type) { return this.posted.filter((m) => m.type === type).at(-1); }
}

function makeClient(opts = {}) {
  const worker = new MockWorker();
  const client = new RastergeistClient({ workerFactory: () => worker, ...opts });
  return { client, worker };
}

async function readyClient(opts = {}) {
  const h = makeClient(opts);
  const p = h.client.init({});
  h.worker.emit({ type: "ready", renderer: "webgl2" });
  await p;
  return h;
}

const BASE = {
  sources: ["https://example.com/a.tif"],
  formula: "elev",
  env: { elev: 0 },
  bounds: [0, 0, 100, 100],
  width: 10,
  height: 10,
  ramp: "viridis",
  vmin: 0,
  vmax: 1,
};
const MOSAIC = {
  mosaic: [
    { inputs: [{ url: "https://e.com/a/red.tif", band: 0 }, { url: "https://e.com/a/nir.tif", band: 0 }], bounds3857: [0, 0, 50, 50] },
    { inputs: [{ url: "https://e.com/b/red.tif", band: 0 }, { url: "https://e.com/b/nir.tif", band: 0 }], bounds3857: [40, 0, 90, 50] },
  ],
  formula: "(nir - red) / (nir + red)",
  env: { red: { idx: 0, scale: 0.0001, addOffset: -1000 }, nir: { idx: 1, scale: 0.0001, addOffset: -1000 } },
  bounds: [0, 0, 100, 100],
  width: 64,
  height: 64,
  ramp: "ndvi",
  vmin: -0.25,
  vmax: 0.75,
};

describe("requestRender dedup", () => {
  test("identical requests post once; changes, force, forceReplay and coldReload post", async () => {
    const { client, worker } = await readyClient();
    const a = client.requestRender(MOSAIC);
    assert.deepEqual(a, { status: "submitted", renderId: 1 });
    // Fresh but equal objects (new arrays, env key order, new scene objects) are the same request.
    const clone = structuredClone(MOSAIC);
    clone.env = { nir: MOSAIC.env.nir, red: MOSAIC.env.red };
    assert.deepEqual(client.requestRender(clone), { status: "deduped", renderId: 1 });
    assert.equal(worker.renders(), 1);

    assert.equal(client.requestRender({ ...MOSAIC, bounds: [1, 0, 101, 100] }).status, "submitted");
    assert.equal(client.requestRender({ ...MOSAIC, bounds: [1, 0, 101, 100] }).status, "deduped");
    assert.equal(client.requestRender({ ...MOSAIC, bounds: [1, 0, 101, 100], force: true }).status, "submitted");
    assert.equal(client.requestRender({ ...MOSAIC, bounds: [1, 0, 101, 100], forceReplay: true }).status, "submitted");
    assert.equal(client.requestRender({ ...MOSAIC, bounds: [1, 0, 101, 100], coldReload: true }).status, "submitted");
    assert.equal(worker.renders(), 5);
    assert.equal("force" in client.lastRenderOpts, false);

    // Scene order, formula, style, size and render options are all part of the key.
    const variants = [
      { mosaic: [...MOSAIC.mosaic].reverse() },
      { formula: "nir - red" },
      { vmax: 0.8 },
      { ramp: "viridis" },
      { width: 65 },
      { mesh: false },
      { arenaBytes: 1 << 20 },
      { mosaic: [MOSAIC.mosaic[0]] },
    ];
    for (const v of variants) {
      const before = worker.renders();
      assert.equal(client.requestRender({ ...MOSAIC, ...v }).status, "submitted", JSON.stringify(Object.keys(v)));
      assert.equal(worker.renders(), before + 1);
    }
    assert.equal(client.requestRender({ ...MOSAIC, mosaic: [MOSAIC.mosaic[0]] }).status, "deduped");
  });

  test("typed arrays are keyed by content and precompiled IR equals the formula", async () => {
    const { client, worker } = await readyClient();
    const ir = compileFormula("elev", { elev: 0 });
    const { formula: _f, ...noFormula } = BASE;
    client.requestRender({ ...noFormula, irBytes: ir });
    assert.equal(client.requestRender({ ...noFormula, irBytes: new Uint8Array(ir) }).status, "deduped");
    assert.equal(client.requestRender(BASE).status, "deduped");
    const other = new Uint8Array(ir);
    other[other.length - 1] ^= 1;
    assert.equal(client.requestRender({ ...noFormula, irBytes: other }).status, "submitted");
    assert.equal(worker.renders(), 2);
  });

  test("legacy render() always posts but records the key", async () => {
    const { client, worker } = await readyClient();
    assert.equal(client.render(BASE), true);
    assert.equal(client.render(BASE), true);
    assert.equal(worker.renders(), 2);
    assert.equal(client.requestRender(BASE).status, "deduped");
    assert.equal(client.renderId, 2);
  });

  test("camera moves are separate messages and never touch the key", async () => {
    const { client, worker } = await readyClient();
    client.requestRender(BASE);
    client.setCamera([5, 5, 105, 105], 10, 10);
    client.setCamera([0, 0, 100, 100], 10, 10, { dpr: 2 });
    assert.equal(worker.count("camera"), 2);
    assert.equal(client.requestRender(BASE).status, "deduped");
    // A reversing wheel may abort the in-flight query, so the next identical render posts.
    client.setCamera([0, 0, 100, 100], 10, 10, { reverseWheel: true });
    assert.equal(client.requestRender(BASE).status, "submitted");
  });

  test("native setStyle updates the key exactly as the worker merges the style", async () => {
    const { client, worker } = await readyClient();
    client.requestRender(BASE);
    client.setStyle({ vmin: 5, vmax: 6 });
    assert.equal(client.requestRender({ ...BASE, vmin: 5, vmax: 6 }).status, "deduped");
    assert.equal(client.requestRender(BASE).status, "submitted");
    client.setStyle({ ramp: "magma" });
    assert.equal(client.requestRender({ ...BASE, ramp: "magma" }).status, "deduped");
    assert.equal(worker.renders(), 2);
  });

  test("the key is dropped whenever the worker's query may have diverged", async () => {
    const { client, worker } = await readyClient();
    const again = () => client.requestRender(BASE).status;
    client.requestRender(BASE);
    const steps = [
      () => client.cancel(),
      () => client.cancel({ clear: true }),
      () => client.invalidateRender(),
      () => worker.emit({ type: "error", message: "HTTP 500" }),
      () => worker.emit({ type: "fallback", reason: "x" }),
      () => worker.emit({ type: "context", state: "failed", generation: 2 }),
      () => worker.onerror({ message: "crash" }),
    ];
    for (const step of steps) {
      step();
      assert.equal(again(), "submitted", step.toString());
      assert.equal(again(), "deduped", step.toString());
    }
    const p = client.probe("https://example.com/b.tif", { timeoutMs: 0 });
    assert.equal(again(), "submitted");
    worker.emit({ type: "probed", seq: worker.last("probe").seq, sources: [], bounds: [null], bytesMeta: 0, httpGets: 0 });
    await p;

    // Context loss keeps the query (the worker resubmits it on restore).
    worker.emit({ type: "context", state: "lost", generation: 3 });
    assert.equal(client.contextState, "lost");
    assert.equal(again(), "deduped");
    worker.emit({ type: "context", state: "active", generation: 3 });
    assert.equal(client.contextState, "active");

    // A late `cancelled` reply must not drop the key of a render submitted after cancel().
    client.cancel();
    assert.equal(again(), "submitted");
    worker.emit({ type: "cancelled" });
    assert.equal(again(), "deduped");
  });

  test("setMeshOverlay updates the key in place instead of dropping it", async () => {
    const { client, worker } = await readyClient();
    assert.equal(client.requestRender(MOSAIC).status, "submitted");
    client.setMeshOverlay(false);
    assert.deepEqual(worker.last("mesh"), { type: "mesh", enabled: false });
    // The worker applied mesh=false live: re-requesting the same view with mesh=false is free...
    assert.equal(client.requestRender({ ...MOSAIC, mesh: false }).status, "deduped");
    assert.equal(client.requestRender(client.lastRenderOpts).status, "deduped");
    // ...while the stale mesh=true request is a real change and posts with the right flag.
    assert.equal(client.requestRender(MOSAIC).status, "submitted");
    assert.equal(worker.last("nativeMosaic3857").mesh, true);
    // Toggling back and forth leaves the key matching the live state.
    client.setMeshOverlay(false);
    client.setMeshOverlay(true);
    assert.equal(client.requestRender(MOSAIC).status, "deduped");
    // Mesh and style updates compose: both are reflected in the in-place key.
    client.setMeshOverlay(false);
    client.setStyle({ vmax: 0.9 });
    assert.equal(client.requestRender({ ...MOSAIC, mesh: false, vmax: 0.9 }).status, "deduped");
    // An explicit render() always posts and carries the live mesh value.
    assert.equal(client.render(client.lastRenderOpts), true);
    assert.equal(worker.last("nativeMosaic3857").mesh, false);
    assert.equal(worker.renders(), 3);
  });

  test("setMeshOverlay before ready updates the queued render", async () => {
    const { client, worker } = makeClient();
    const p = client.init({});
    assert.equal(client.requestRender(BASE).status, "queued");
    client.setMeshOverlay(false);
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    assert.equal(worker.last("nativeTiles3857").mesh, false);
    assert.equal(client.requestRender({ ...BASE, mesh: false }).status, "deduped");
  });

  test("before ready: queued once, identical requests dedup against the queued one", async () => {
    const { client, worker } = makeClient();
    const p = client.init({});
    assert.equal(client.requestRender(BASE).status, "queued");
    assert.equal(client.requestRender(BASE).status, "deduped");
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    assert.equal(worker.renders(), 1);
  });

  test("a render submitted from a ready listener follows the flushed queued one and wins", async () => {
    const { client, worker } = makeClient();
    client.on("ready", () => client.requestRender({ ...BASE, vmax: 2 }));
    const p = client.init({});
    client.requestRender(BASE);
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    // The queued render is flushed before `ready` is emitted; the listener's render supersedes it.
    assert.equal(worker.renders(), 2);
    assert.equal(worker.last("nativeTiles3857").vmax, 2);
    assert.equal(worker.last("nativeTiles3857").viewportId, client.renderId);
  });

  test("dedupe: false always submits; disposed reports disposed", async () => {
    const { client, worker } = await readyClient({ dedupe: false });
    client.requestRender(BASE);
    assert.equal(client.requestRender(BASE).status, "submitted");
    assert.equal(worker.renders(), 2);
    client.dispose();
    assert.equal(client.requestRender(BASE).status, "disposed");
  });

  test("inspectSeries({ fetch: true }) synchronously fences dedup; fetch: false stays deduped", async () => {
    const { client, worker } = await readyClient();
    assert.deepEqual(client.requestRender(BASE), { status: "submitted", renderId: 1 });
    assert.equal(worker.renders(), 1);

    // Warm / cache-only drill does not supersede the active render: requestRender(A) stays deduped.
    const warm = client.inspectSeries(50, 50, { fetch: false });
    const warmReq = worker.last("inspectSeries");
    assert.equal(warmReq.fetch, false);
    assert.deepEqual(client.requestRender(BASE), { status: "deduped", renderId: 1 });
    assert.equal(worker.renders(), 1);
    worker.emit({ type: "inspectedSeries", seq: warmReq.seq, result: { samples: [] } });
    await warm;

    // Fetching drill synchronously clears the dedup key before async seriesStarted arrives,
    // so an immediate requestRender(A) is NOT falsely deduped.
    const fetching = client.inspectSeries(50, 50, { fetch: true });
    const fetchReq = worker.last("inspectSeries");
    assert.equal(fetchReq.fetch, true);
    assert.deepEqual(client.requestRender(BASE), { status: "submitted", renderId: 2 });
    assert.equal(worker.renders(), 2);

    // A late seriesStarted for the superseded series must not clobber render 2's dedup key.
    worker.emit({ type: "seriesStarted", seq: fetchReq.seq });
    assert.deepEqual(client.requestRender(BASE), { status: "deduped", renderId: 2 });
    assert.equal(worker.renders(), 2);

    worker.emit({ type: "seriesError", seq: fetchReq.seq, message: "Series superseded" });
    await assert.rejects(fetching, /superseded/i);

    // A late seriesStarted for a missing/timed-out waiter must NOT clear the active render's dedup key.
    worker.emit({ type: "seriesStarted", seq: 9999 });
    assert.deepEqual(client.requestRender(BASE), { status: "deduped", renderId: 2 });
    assert.equal(worker.renders(), 2);
  });

  test("pre-ready requestRender snapshots mutable caller arrays/objects and SharedArrayBuffer views before queuing", async () => {
    const { client, worker } = makeClient();
    const p = client.init({});
    const sources = ["https://example.com/a.tif"];
    const bounds = [0, 0, 100, 100];
    const inputs = [{ url: "https://example.com/a.tif", band: 0 }];
    const compiled = compileFormula("elev", { elev: 0 });
    const sab = new SharedArrayBuffer(compiled.byteLength);
    const sharedIr = new Uint8Array(sab);
    sharedIr.set(compiled);
    const { formula: _f, ...noFormula } = BASE;
    assert.deepEqual(client.requestRender({ ...noFormula, irBytes: sharedIr, sources, bounds, inputs }), { status: "queued", renderId: 1 });

    // Mutate caller-owned arrays/objects AND the SharedArrayBuffer backing irBytes before worker readiness.
    sources[0] = "https://example.com/b.tif";
    bounds[0] = 999;
    inputs[0].url = "https://example.com/b.tif";
    sharedIr.fill(0xff);

    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    assert.equal(worker.renders(), 1);
    const posted = worker.last("nativeTiles3857");
    assert.deepEqual(posted.sources, ["https://example.com/a.tif"]);
    assert.deepEqual(posted.bounds, [0, 0, 100, 100]);
    assert.deepEqual(posted.inputs, [{ url: "https://example.com/a.tif", band: 0 }]);
    assert.deepEqual(posted.irBytes, compiled, "SharedArrayBuffer mutation must not alter queued irBytes");
    assert.equal(posted.irBytes.buffer instanceof SharedArrayBuffer, false);

    // Dedup still matches A, while mutated B posts as a new render.
    assert.equal(client.requestRender({ ...BASE, sources: ["https://example.com/a.tif"], bounds: [0, 0, 100, 100], inputs: [{ url: "https://example.com/a.tif", band: 0 }] }).status, "deduped");
    assert.equal(client.requestRender({ ...BASE, sources, bounds, inputs }).status, "submitted");
    assert.equal(worker.renders(), 2);
  });
});

describe("scheduleRender coalescing", () => {
  afterEach(() => mock.timers.reset());

  test("rapid calls share one promise; latest wins; an unchanged batch posts nothing", async () => {
    const { client, worker } = await readyClient({ debounceMs: 40 });
    mock.timers.enable({ apis: ["setTimeout"] });
    const promises = [];
    for (let i = 0; i < 30; i++) promises.push(client.scheduleRender({ ...BASE, vmax: 1 + i }));
    assert.ok(promises.every((p) => p === promises[0]));
    assert.equal(client.renderPending, true);
    mock.timers.tick(40);
    assert.equal(client.renderPending, false);
    const r = await promises[0];
    assert.deepEqual(r, { status: "submitted", renderId: 1 });
    assert.equal(worker.renders(), 1);
    assert.equal(worker.last("nativeTiles3857").vmax, 30);

    // A slider that lands back on the rendered value does not restart the worker.
    const q = client.scheduleRender({ ...BASE, vmax: 30 });
    mock.timers.tick(40);
    assert.deepEqual(await q, { status: "deduped", renderId: 1 });
    assert.equal(worker.renders(), 1);
  });

  test("superseded, cancelled, skipped, failed and disposed batches all resolve", async () => {
    const { client, worker } = await readyClient();
    mock.timers.enable({ apis: ["setTimeout"] });

    const superseded = client.scheduleRender({ ...BASE, vmax: 9 }, 50);
    client.render(BASE);
    assert.deepEqual(await superseded, { status: "submitted", renderId: 1 });
    const viaRequest = client.scheduleRender({ ...BASE, vmax: 9 }, 50);
    client.requestRender(BASE);
    assert.deepEqual(await viaRequest, { status: "deduped", renderId: 1 });
    const viaThrow = client.scheduleRender(BASE, 50);
    assert.throws(() => client.requestRender({ ...BASE, formula: "nope" }), /Unknown band/);
    assert.equal((await viaThrow).status, "error");

    const cancelled = client.scheduleRender({ ...BASE, vmax: 3 }, 50);
    client.cancelPendingRender();
    assert.equal((await cancelled).status, "cancelled");
    const viaCancel = client.scheduleRender({ ...BASE, vmax: 3 }, 50);
    client.cancel();
    assert.equal((await viaCancel).status, "cancelled");

    const skipped = client.scheduleRender(() => null, 10);
    mock.timers.tick(10);
    assert.equal((await skipped).status, "skipped");

    const failed = client.scheduleRender({ ...BASE, formula: "nope + 1" }, 10);
    mock.timers.tick(10);
    const f = await failed;
    assert.equal(f.status, "error");
    assert.match(f.error.message, /Unknown band/);

    const flushed = client.scheduleRender({ ...BASE, vmax: 4 }, 1000);
    assert.equal(client.flushPendingRender(), true);
    assert.equal((await flushed).status, "submitted");
    assert.equal(client.flushPendingRender(), false);

    const disposed = client.scheduleRender({ ...BASE, vmax: 5 }, 50);
    client.dispose();
    assert.equal((await disposed).status, "disposed");
    assert.equal((await client.scheduleRender(BASE)).status, "disposed");
    mock.timers.tick(100);
    assert.equal(worker.last("nativeTiles3857").vmax, 4);
  });

  test("force is sticky across a coalesced batch", async () => {
    const { client, worker } = await readyClient();
    mock.timers.enable({ apis: ["setTimeout"] });
    client.requestRender(BASE);
    client.scheduleRender(BASE, { delayMs: 20, force: true });
    const p = client.scheduleRender(BASE, 20);
    mock.timers.tick(20);
    assert.equal((await p).status, "submitted");
    assert.equal(worker.renders(), 2);
  });

  test("frame: true fires once on the next animation frame", async () => {
    const frames = [];
    const saved = { raf: globalThis.requestAnimationFrame, caf: globalThis.cancelAnimationFrame };
    globalThis.requestAnimationFrame = (cb) => frames.push(cb);
    globalThis.cancelAnimationFrame = (id) => { frames[id - 1] = null; };
    try {
      const { client, worker } = await readyClient();
      let reads = 0;
      let vmax = 1;
      const factory = () => { reads++; return { ...BASE, vmax }; };
      const p = client.scheduleRender(factory, { frame: true });
      for (vmax = 2; vmax <= 10; vmax++) client.scheduleRender(factory, { frame: true });
      vmax = 42;
      assert.equal(worker.renders(), 0);
      for (const cb of frames) cb?.(16);
      assert.equal((await p).status, "submitted");
      assert.equal(reads, 1);
      assert.equal(worker.renders(), 1);
      assert.equal(worker.last("nativeTiles3857").vmax, 42);
    } finally {
      globalThis.requestAnimationFrame = saved.raf;
      globalThis.cancelAnimationFrame = saved.caf;
    }
  });

  test("mutating caller paletteBytes after render() or setStyle() does not corrupt dedup keys", async () => {
    const { client, worker } = await readyClient();
    const lut = new Uint8Array(1024).fill(10);
    assert.equal(client.requestRender({ ...BASE, paletteBytes: lut, discrete: true }).status, "submitted");
    assert.equal(worker.renders(), 1);

    // Mutate caller's paletteBytes in place: next requestRender must NOT falsely dedupe.
    lut[0] = 200;
    assert.equal(client.requestRender({ ...BASE, paletteBytes: lut, discrete: true }).status, "submitted");
    assert.equal(worker.renders(), 2);

    // Now test setStyle() with mutable paletteBytes (in-flight before styled ack, and after ack).
    const lut2 = new Uint8Array(1024).fill(50);
    client.setStyle({ paletteBytes: lut2, discrete: true });
    const styleSeq = worker.last("nativeStyle").seq;
    // Mutate lut2 before the worker acknowledges the restyle.
    lut2[0] = 250;
    assert.equal(
      client.requestRender({ ...BASE, paletteBytes: lut2, discrete: true }).status,
      "submitted",
      "mutating paletteBytes while nativeStyle is in-flight must not falsely dedupe via _expectedKey()"
    );
    assert.equal(worker.renders(), 3);

    // Also verify after styled ack on the latest render.
    const lut3 = new Uint8Array(1024).fill(77);
    client.setStyle({ paletteBytes: lut3, discrete: true });
    const styleSeq2 = worker.last("nativeStyle").seq;
    lut3[0] = 99;
    worker.emit({ type: "styled", seq: styleSeq, applied: true }); // stale seq ignored
    worker.emit({ type: "styled", seq: styleSeq2, applied: true }); // commits snapshot of 77, not mutated 99
    assert.equal(
      client.requestRender({ ...BASE, paletteBytes: lut3, discrete: true }).status,
      "submitted",
      "mutating paletteBytes before styled ack must not corrupt _restyleKey()"
    );
    assert.equal(worker.renders(), 4);

    // Mutating caller's paletteBytes after render() must not corrupt lastStyle / lastRenderOpts
    // when a subsequent setStyle({ vmax }) re-posts the merged style.
    const lut4 = new Uint8Array(1024).fill(33);
    assert.equal(client.requestRender({ ...BASE, paletteBytes: lut4, discrete: true }).status, "submitted");
    lut4[0] = 244;
    client.setStyle({ vmax: 9 });
    assert.equal(worker.last("nativeStyle").style.paletteBytes[0], 33, "lastStyle must retain original palette snapshot");
    assert.equal(client.lastRenderOpts.paletteBytes[0], 33, "lastRenderOpts must retain original palette snapshot");
  });

  test("setStyle() flushes pending scheduleRender() in patches, RGB restretch, and queued not-ready modes", async () => {
    const noStyleBase = { sources: BASE.sources, formula: BASE.formula, env: BASE.env, width: BASE.width, height: BASE.height };
    // 1. Patches mode: setStyle() runs the pending factory with the updated style instead of dropping it.
    {
      const { client, worker } = await readyClient({ mode: "patches" });
      client.render({ ...BASE, mode: "patches", bounds: [0, 0, 100, 100] });
      let factoryCalls = 0;
      const pending = client.scheduleRender(() => {
        factoryCalls++;
        return { ...noStyleBase, mode: "patches", bounds: [10, 10, 110, 110] };
      }, 100);
      client.setStyle({ vmin: 25, vmax: 75 });
      const res = await pending;
      assert.equal(factoryCalls, 1, "pending factory must run instead of being dropped");
      assert.equal(res.status, "submitted");
      assert.equal(client.renderPending, false);
      const last = worker.last("viewport3857");
      assert.deepEqual(last.bounds, [10, 10, 110, 110]);
      assert.equal(last.vmin, 25);
      assert.equal(last.vmax, 75);
    }

    // 2. RGB restretch: setStyle({ vmin, vmax }) flushes the pending factory with the new stretch.
    {
      const { client, worker } = await readyClient();
      const rgbBase = { sources: BASE.sources, rgb: "b0, b0, b0", env: { b0: 0 }, width: 64, height: 64 };
      client.render({ ...rgbBase, bounds: [0, 0, 100, 100] });
      let factoryCalls = 0;
      const pending = client.scheduleRender(() => {
        factoryCalls++;
        return { ...rgbBase, bounds: [20, 20, 120, 120] };
      }, 100);
      client.setStyle({ vmin: 5, vmax: 200 });
      const res = await pending;
      assert.equal(factoryCalls, 1);
      assert.equal(res.status, "submitted");
      const last = worker.last("nativeTiles3857");
      assert.deepEqual(last.bounds, [20, 20, 120, 120]);
      assert.equal(last.vmin, 5);
      assert.equal(last.vmax, 200);
    }

    // 3. Queued not-ready mode: setStyle() flushes the pending factory into the queued render.
    {
      const { client, worker } = makeClient();
      const readyP = client.init({});
      client.render({ ...BASE, bounds: [0, 0, 100, 100] });
      let factoryCalls = 0;
      const pending = client.scheduleRender(() => {
        factoryCalls++;
        return { ...noStyleBase, bounds: [30, 30, 130, 130] };
      }, 100);
      client.setStyle({ vmin: 10, vmax: 90 });
      const res = await pending;
      assert.equal(factoryCalls, 1);
      assert.equal(res.status, "queued");
      worker.emit({ type: "ready", renderer: "webgl2" });
      await readyP;
      const last = worker.last("nativeTiles3857");
      assert.deepEqual(last.bounds, [30, 30, 130, 130]);
      assert.equal(last.vmin, 10);
      assert.equal(last.vmax, 90);
    }

    // 4. Skipped factory fallback: if the pending factory returns null, lastRenderOpts still re-renders with the new style.
    {
      const { client, worker } = await readyClient({ mode: "patches" });
      client.render({ ...BASE, mode: "patches", bounds: [0, 0, 100, 100] });
      const pending = client.scheduleRender(() => null, 100);
      client.setStyle({ vmin: 42, vmax: 84 });
      const res = await pending;
      assert.equal(res.status, "skipped");
      const last = worker.last("viewport3857");
      assert.deepEqual(last.bounds, [0, 0, 100, 100]);
      assert.equal(last.vmin, 42);
      assert.equal(last.vmax, 84);
    }

    // 5. Pending factory carrying stale explicit vmin/vmax must NOT overwrite a newer setStyle() edit.
    {
      const { client, worker } = await readyClient({ mode: "patches" });
      client.render({ ...BASE, mode: "patches", bounds: [0, 0, 100, 100], vmin: 0, vmax: 1 });
      const pending = client.scheduleRender(
        () => ({ ...BASE, mode: "patches", bounds: [15, 15, 115, 115], vmin: 0, vmax: 1 }),
        100
      );
      client.setStyle({ vmin: 25, vmax: 75 });
      const res = await pending;
      assert.equal(res.status, "submitted");
      const last = worker.last("viewport3857");
      assert.deepEqual(last.bounds, [15, 15, 115, 115]);
      assert.equal(last.vmin, 25, "newer setStyle vmin must override stale pending factory vmin");
      assert.equal(last.vmax, 75, "newer setStyle vmax must override stale pending factory vmax");
    }

    // 6. Throwing pending factory resolves with error AND falls back to re-rendering lastRenderOpts with the new style.
    {
      const { client, worker } = await readyClient({ mode: "patches" });
      client.render({ ...BASE, mode: "patches", bounds: [0, 0, 100, 100], vmin: 0, vmax: 1 });
      const pending = client.scheduleRender(() => { throw new Error("factory boom"); }, 100);
      client.setStyle({ vmin: 33, vmax: 66 });
      const res = await pending;
      assert.equal(res.status, "error");
      assert.match(res.error?.message ?? "", /factory boom/);
      const last = worker.last("viewport3857");
      assert.deepEqual(last.bounds, [0, 0, 100, 100]);
      assert.equal(last.vmin, 33, "throwing pending factory must not swallow style rerender");
      assert.equal(last.vmax, 66);
    }
  });
});

// ---- Sweep #5: a native setStyle() while a debounced render waits ----
describe("native setStyle() syncs the pending scheduled render", () => {
  afterEach(() => mock.timers.reset());

  test("the debounced render carries the latest style instead of snapping back", async () => {
    mock.timers.enable({ apis: ["setTimeout"] });
    const { client, worker } = await readyClient();
    client.requestRender(BASE);
    // The factory captured its style before the restyle (a host building options from stale UI state).
    const pending = client.scheduleRender(() => ({ ...BASE, bounds: [10, 10, 110, 110] }), 100);
    client.setStyle({ vmin: 5, vmax: 9, ramp: "magma" });
    assert.equal(worker.count("nativeStyle"), 1, "the GPU restyle is still immediate");
    assert.equal(client.renderPending, true, "and the pending render keeps waiting");
    mock.timers.tick(100);
    assert.equal((await pending).status, "submitted");
    const m = worker.last("nativeTiles3857");
    assert.deepEqual(m.bounds, [10, 10, 110, 110]);
    assert.deepEqual([m.vmin, m.vmax], [5, 9], "not BASE's 0..1");
    assert.equal(m.rampKind, client.lastStyle.rampKind);
    assert.notEqual(m.rampKind, worker.posted.find((p) => p.type === "nativeTiles3857").rampKind);
  });

  test("the last of several restyles wins, and flushPendingRender() uses it too", async () => {
    const { client, worker } = await readyClient();
    client.requestRender(BASE);
    const pending = client.scheduleRender({ ...BASE, bounds: [10, 10, 110, 110] }, 1000);
    client.setStyle({ vmin: 5, vmax: 9 });
    client.setStyle({ vmax: 12 });
    assert.equal(client.flushPendingRender(), true);
    assert.equal((await pending).status, "submitted");
    const m = worker.last("nativeTiles3857");
    assert.deepEqual([m.vmin, m.vmax], [5, 12]);
    client.cancelPendingRender();
  });

  test("options scheduled after the restyle are newer than it and keep their own style", async () => {
    const { client, worker } = await readyClient();
    client.requestRender(BASE);
    const first = client.scheduleRender({ ...BASE, bounds: [10, 10, 110, 110] }, 1000);
    client.setStyle({ vmin: 5, vmax: 9 });
    const second = client.scheduleRender({ ...BASE, bounds: [20, 20, 120, 120], vmin: 2, vmax: 3 }, 1000);
    assert.equal(first, second, "one coalesced batch");
    client.flushPendingRender();
    await second;
    const m = worker.last("nativeTiles3857");
    assert.deepEqual([m.bounds[0], m.vmin, m.vmax], [20, 2, 3]);
  });

  test("with nothing pending a native setStyle() posts no render", async () => {
    const { client, worker } = await readyClient();
    client.requestRender(BASE);
    client.setStyle({ vmin: 5, vmax: 9 });
    assert.equal(worker.renders(), 1);
    assert.equal(client.renderPending, false);
  });

  test("a partial native setStyle() preserves unrelated style keys on the pending scheduled render", async () => {
    mock.timers.enable({ apis: ["setTimeout"] });
    const { client, worker } = await readyClient();
    client.requestRender(BASE);
    const pending = client.scheduleRender({ ...BASE, bounds: [10, 10, 110, 110], vmin: 100, vmax: 200 }, 100);
    client.setStyle({ resample: 0 });
    mock.timers.tick(100);
    assert.equal((await pending).status, "submitted");
    const m = worker.last("nativeTiles3857");
    assert.deepEqual([m.vmin, m.vmax], [100, 200], "pending vmin/vmax must not be wiped by a partial setStyle");
    assert.equal(m.resample, 0, "the explicitly changed key from setStyle still applies");
  });
});
