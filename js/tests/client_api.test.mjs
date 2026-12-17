// Zero-dependency unit tests for the embeddable ES module API.
// Run: node --test js/tests/client_api.test.mjs

import { test, describe, beforeEach, afterEach, mock } from "node:test";
import assert from "node:assert/strict";

import {
  RastergeistClient, compileFormula, ExprBuilder, ExprRef,
  ORIGIN_SHIFT, WORLD_SPAN, RAMP, RESAMPLE, isDiscreteRamp, normalizeRamp, normalizeResample,
  lonLatTo3857, mercator3857ToLonLat, zoomToResolution, resolutionToZoom, viewportBounds,
  panCamera, zoomCameraAt, parseHashState, formatHashState, splitChannelFormulas,
  fitCamera, parseSourceUrls, MAX_SOURCES, normalizeMosaic, MAX_MOSAIC_SCENES, STARTUP_ERROR,
} from "../rastergeist.js";

class MockWorker {
  constructor(url) {
    this.url = url;
    this.posted = [];
    this.transfers = [];
    this.terminated = false;
    this.onmessage = null;
    this.onerror = null;
  }
  postMessage(msg, transfer) {
    this.posted.push(msg);
    this.transfers.push(transfer);
  }
  terminate() { this.terminated = true; }
  emit(data) { this.onmessage?.({ data }); }
  fail(message) { this.onerror?.({ message }); }
  last(type) { return this.posted.filter((m) => m.type === type).at(-1); }
  count(type) { return this.posted.filter((m) => m.type === type).length; }
}

class MockOffscreen {}
class MockHtmlCanvas {
  constructor() { this.offscreen = new MockOffscreen(); this.transfers = 0; }
  transferControlToOffscreen() { this.transfers++; return this.offscreen; }
}

function makeClient(opts = {}) {
  // Created eagerly so tests can destructure it before init() calls the factory.
  const worker = new MockWorker(null);
  const client = new RastergeistClient({
    workerFactory: (url) => { worker.url = url; return worker; },
    ...opts,
  });
  return { client, worker };
}

async function readyClient(opts = {}) {
  const h = makeClient(opts);
  const p = h.client.init(new MockOffscreen());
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

describe("RastergeistClient lifecycle", () => {
  test("reports pack statuses and only the current viewport's provisional range", async () => {
    const { client, worker } = await readyClient();
    const events = [];
    for (const event of ["packInstalled", "provisionalStretch"]) client.on(event, m => events.push(m));
    client.render(BASE);
    const { viewportId } = worker.posted.at(-1);
    const pack = { type: "packInstalled", entries: ["Installed", "Partial", "Rejected"] };
    const stretch = { type: "provisionalStretch", viewportId, qid: 1, p02: 4, p98: 20, approx: "block-footprint" };
    worker.emit(pack);
    worker.emit({ ...stretch, viewportId: viewportId - 1 });
    worker.emit(stretch);
    assert.deepEqual(events, [pack, stretch]);
    client.dispose();
  });

  test("packError and statsError emit scoped events without killing init or clearing dedup key", async () => {
    const { client, worker } = makeClient();
    const events = [];
    for (const event of ["packError", "statsError", "error"]) client.on(event, m => events.push(m));
    const initPromise = client.init(new MockHtmlCanvas());
    worker.emit({ type: "packError", message: "bad pack" });
    worker.emit({ type: "statsError", message: "bad stats" });
    assert.equal(client.failed, false, "packError/statsError before ready must not fail init()");
    worker.emit({ type: "ready", renderer: "webgl2" });
    await initPromise;
    assert.equal(client.requestRender(BASE).status, "submitted");
    worker.emit({ type: "packError", message: "bad pack 2" });
    worker.emit({ type: "statsError", message: "bad stats 2" });
    assert.equal(client.requestRender(BASE).status, "deduped", "packError/statsError must not clear dedup key");
    assert.deepEqual(events.map(e => e.type), ["packError", "statsError", "packError", "statsError"]);
    client.dispose();
  });

  test("packError payload is exactly { type, message } and capabilities.stencils reaches ready listeners", async () => {
    const { client, worker } = makeClient();
    const packErrors = [];
    const ready = [];
    client.on("packError", (m) => packErrors.push(m));
    client.on("ready", (m) => ready.push(m));
    const initPromise = client.init(new MockHtmlCanvas());
    worker.emit({ type: "ready", renderer: "webgl2", capabilities: { tested: true, reason: null, stencils: true } });
    await initPromise;
    worker.emit({ type: "packError", message: "bad pack" });
    assert.deepEqual(packErrors, [{ type: "packError", message: "bad pack" }]);
    assert.equal(ready[0].capabilities.stencils, true);
    assert.equal(client.supportsStencils, true);
    client.dispose();
  });

  test("init with HTMLCanvasElement transfers control and resolves on ready", async () => {
    const { client, worker } = makeClient({ testHooks: true });
    const canvas = new MockHtmlCanvas();
    assert.equal(client.ready, false);
    assert.equal(client.renderer, null);
    const events = [];
    client.on("ready", (m) => events.push(m));
    const p = client.init(canvas);
    assert.equal(canvas.transfers, 1);
    const init = worker.posted[0];
    assert.deepEqual(init, {
      type: "init",
      canvas: canvas.offscreen,
      testHooks: true,
      diskCache: "off",
      diskCacheBytes: 256 * 1024 * 1024,
      pagedNative: true,
    });
    assert.deepEqual(worker.transfers[0], [canvas.offscreen]);
    assert.ok(String(worker.url).endsWith("/host/worker.js"));
    worker.emit({ type: "ready", renderer: "webgl2" });
    assert.deepEqual(await p, { renderer: "webgl2" });
    assert.equal(client.ready, true);
    assert.equal(client.renderer, "webgl2");
    assert.equal(events.length, 1);
  });

  test("init with OffscreenCanvas posts it directly", async () => {
    const { client, worker } = makeClient();
    const off = new MockOffscreen();
    const p = client.init(off);
    assert.equal(worker.posted[0].canvas, off);
    assert.equal(worker.posted[0].testHooks, false);
    worker.emit({ type: "ready", renderer: "2d" });
    assert.deepEqual(await p, { renderer: "2d" });
  });

  test("init rejects on double init, worker error, error message, and dispose", async () => {
    const a = makeClient();
    const pa = a.client.init(new MockOffscreen());
    await assert.rejects(a.client.init(new MockOffscreen()), /already initialized/);
    a.worker.fail("boom");
    await assert.rejects(pa, /boom/);

    const b = makeClient();
    const pb = b.client.init(new MockOffscreen());
    b.worker.emit({ type: "error", message: "WebGL2 init failed: x" });
    await assert.rejects(pb, /WebGL2 init failed/);

    const c = makeClient();
    const pc = c.client.init(new MockOffscreen());
    c.client.dispose();
    await assert.rejects(pc, /disposed/);
    await assert.rejects(c.client.init(new MockOffscreen()), /disposed/);
  });

  test("render with formula+env posts nativeTiles3857 with defaults", async () => {
    const { client, worker } = await readyClient();
    assert.equal(client.render(BASE), true);
    const m = worker.last("nativeTiles3857");
    assert.deepEqual(m.irBytes, compileFormula("elev", { elev: 0 }));
    assert.deepEqual(m.sources, BASE.sources);
    assert.deepEqual(m.bounds, BASE.bounds);
    assert.equal(m.rampKind, 2);
    assert.equal(m.discrete, false);
    assert.equal(m.arenaBytes, 33554432);
    assert.equal(m.bandRows, 16);
    assert.equal(m.mesh, true);
    assert.equal(m.slowMo, "off");
    assert.equal(m.forceReplay, false);
    assert.equal(m.coldReload, false);
    assert.equal("ramp" in m, false);
    assert.equal(client.mode, "native");
    assert.equal(client.lastRenderOpts.formula, "elev");
  });

  test("render with irBytes, patches mode and explicit type", async () => {
    const { client, worker } = await readyClient();
    const ir = new ExprBuilder();
    ir.band(0).add(1);
    const irBytes = ir.encode();
    client.render({ ...BASE, formula: undefined, irBytes, mode: "patches", slowMo: "step" });
    const m = worker.last("viewport3857");
    assert.equal(m.irBytes, irBytes);
    assert.equal(m.slowMo, "off");
    assert.equal(client.mode, "patches");
    client.render({ ...BASE, type: "xyzTile", z: 3, tx: 1, ty: 2 });
    const x = worker.last("xyzTile");
    assert.deepEqual([x.z, x.tx, x.ty], [3, 1, 2]);
    client.render({ ...BASE, type: "nativeTiles3857", gpuBytes: 1024, sourceRevision: "r1" });
    const n = worker.last("nativeTiles3857");
    assert.equal(n.gpuBytes, 1024);
    assert.equal(n.sourceRevision, "r1");
    assert.equal(client.mode, "native");
  });

  test("render rethrows formula errors synchronously without posting", async () => {
    const { client, worker } = await readyClient();
    const before = worker.posted.length;
    assert.throws(() => client.render({ ...BASE, formula: "nope + 1" }), /Unknown band "nope"/);
    assert.throws(() => client.render({ ...BASE, formula: undefined }), /formula/);
    assert.equal(worker.posted.length, before);
    assert.equal(client.lastRenderOpts, null);
  });

  test("render before ready is queued and flushed on ready", async () => {
    const { client, worker } = makeClient();
    const p = client.init(new MockOffscreen());
    assert.equal(client.render(BASE), false);
    assert.equal(worker.count("nativeTiles3857"), 0);
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    assert.equal(worker.count("nativeTiles3857"), 1);
  });

  test("events: progress, done, labels, styled, view, cancelled, error, fallback", async () => {
    const { client, worker } = await readyClient();
    const got = {};
    for (const ev of ["progress", "done", "labels", "styled", "view", "cancelled", "error"]) {
      client.on(ev, (...args) => { got[ev] = args; });
    }
    worker.emit({ type: "progress", fragsEmitted: 3 });
    worker.emit({ type: "done", stats: { resolvedIfd: 1 } });
    const labels = [{ key: "0/0", x: 1, y: 2, rows: 16, h: 256 }];
    worker.emit({ type: "manifestLabels", labels });
    worker.emit({ type: "nativeStyled", rows: 1, uploads: 2, gets: 0 });
    worker.emit({ type: "nativeView", rowStreaming: true });
    worker.emit({ type: "cancelled" });
    worker.emit({ type: "error", message: "bad" });
    assert.equal(got.progress[0].fragsEmitted, 3);
    assert.equal(got.done[0].stats.resolvedIfd, 1);
    assert.equal(got.labels[0], labels);
    assert.equal(got.labels[1].type, "manifestLabels");
    assert.equal(got.styled[0].gets, 0);
    assert.equal(got.view[0].rowStreaming, true);
    assert.equal(got.cancelled[0].type, "cancelled");
    assert.equal(got.error[0].message, "bad");

    let modeAtFallback;
    client.on("fallback", () => { modeAtFallback = client.mode; });
    assert.equal(client.mode, "native");
    worker.emit({ type: "fallback", reason: "grids differ" });
    assert.equal(modeAtFallback, "patches");

    worker.fail("crash");
    assert.equal(got.error[0].message, "crash");
    assert.ok(got.error[0].error);
  });

  test("on returns unsubscribe; off removes; unknown events throw", async () => {
    const { client, worker } = await readyClient();
    let n = 0;
    const h = () => n++;
    const unsub = client.on("progress", h);
    worker.emit({ type: "progress" });
    unsub();
    worker.emit({ type: "progress" });
    client.on("progress", h);
    client.off("progress", h);
    worker.emit({ type: "progress" });
    assert.equal(n, 1);
    assert.throws(() => client.on("bogus", h), /Unknown event/);
  });

  test("cancel posts cancel and clears pending render", async () => {
    const { client, worker } = await readyClient();
    mock.timers.enable({ apis: ["setTimeout"] });
    try {
      client.scheduleRender(BASE, 50);
      client.cancel();
      mock.timers.tick(100);
      assert.equal(worker.count("nativeTiles3857"), 0);
      assert.equal(worker.count("cancel"), 1);
      assert.deepEqual(worker.last("cancel"), { type: "cancel" });
    } finally {
      mock.timers.reset();
    }
  });

  test("firstPaint is delivered once per render and never after cancel()", async () => {
    const { client, worker } = await readyClient();
    const paints = [];
    client.on("firstPaint", (m) => paints.push(m.viewportId));
    client.on("error", () => {});
    client.render(BASE);
    const first = client.renderId;
    // A render that completes before its frame: `firstPaint` follows `done`.
    worker.emit({ type: "done", viewportId: first, stats: {}, firstEmitMs: 1, firstPaintMs: null, elapsedMs: 2 });
    worker.emit({ type: "firstPaint", viewportId: first, firstPaintMs: 3, firstEmitMs: 1 });
    worker.emit({ type: "firstPaint", viewportId: first, firstPaintMs: 9, firstEmitMs: 1 });
    assert.deepEqual(paints, [first], "once");
    // The worker painted before it saw the cancel: the host already cancelled.
    client.render({ ...BASE, forceReplay: true });
    const second = client.renderId;
    client.cancel();
    worker.emit({ type: "firstPaint", viewportId: second, firstPaintMs: 3, firstEmitMs: 1 });
    worker.emit({ type: "cancelled", cleared: false });
    worker.emit({ type: "firstPaint", viewportId: second, firstPaintMs: 4, firstEmitMs: 1 });
    assert.deepEqual(paints, [first]);
    // A cleared render also drops firstPaint.
    client.render({ ...BASE, forceReplay: true });
    const cleared = client.renderId;
    client.cancel({ clear: true });
    worker.emit({ type: "firstPaint", viewportId: cleared, firstPaintMs: 3, firstEmitMs: 1 });
    // A superseded render.
    client.render({ ...BASE, forceReplay: true });
    client.render({ ...BASE, forceReplay: true });
    worker.emit({ type: "firstPaint", viewportId: client.renderId - 1, firstPaintMs: 3, firstEmitMs: 1 });
    assert.deepEqual(paints, [first]);
    // The next render reports normally.
    worker.emit({ type: "firstPaint", viewportId: client.renderId, firstPaintMs: 3, firstEmitMs: 1 });
    assert.deepEqual(paints, [first, client.renderId]);
  });

  test("cancel({ clear: true }) asks the worker to blank the frame and labels", async () => {
    const { client, worker } = await readyClient();
    const labels = [], cancelled = [];
    client.on("labels", (l) => labels.push(l));
    client.on("cancelled", (m) => cancelled.push(m));
    client.render(BASE);
    worker.emit({ type: "done", viewportId: client.renderId, sketch: { valid: 4, invalid: 0, p2: 0, p98: 1, bins: [1] }, stats: {} });
    assert.ok(client.sketch);
    assert.equal(client.cancel({ clear: true }), true);
    assert.deepEqual(worker.last("cancel"), { type: "cancel", clear: true });
    // The cleared frame has no analytics: auto-stretch must not use the old viewport's sketch.
    assert.equal(client.sketch, null);
    assert.equal(client.autoStretch(), null);
    // A late `done` of the blanked render must not resurrect its analytics.
    worker.emit({ type: "done", viewportId: client.renderId, sketch: { valid: 4, invalid: 0, p2: 0, p98: 1, bins: [1] }, stats: {} });
    assert.equal(client.sketch, null);
    // The worker's protocol reply: empty labels, then `cancelled` with `cleared: true`.
    worker.emit({ type: "manifestLabels", labels: [] });
    worker.emit({ type: "cancelled", cleared: true });
    assert.deepEqual(labels, [[]]);
    assert.deepEqual(cancelled, [{ type: "cancelled", cleared: true }]);
    // The dedup key is dropped: re-rendering the same view posts (and un-blanks the worker).
    assert.equal(client.requestRender(BASE).status, "submitted");
    // Falsy/absent options keep the plain cancel message.
    client.cancel({ clear: false });
    assert.deepEqual(worker.last("cancel"), { type: "cancel" });
  });

  test("dispose is idempotent and makes the client inert", async () => {
    const { client, worker } = await readyClient({ testHooks: true });
    let n = 0;
    client.on("progress", () => n++);
    const px = client.readPixels();
    client.dispose();
    client.dispose();
    await assert.rejects(px, /disposed/);
    assert.equal(client.disposed, true);
    assert.equal(client.ready, false);
    assert.equal(worker.terminated, true);
    const before = worker.posted.length;
    assert.equal(client.render(BASE), false);
    client.setCamera([0, 0, 1, 1], 1, 1);
    client.step();
    client.cancel();
    client.setMeshOverlay(false);
    assert.equal(client.setStyle({ ramp: 0 }), null);
    assert.equal(worker.posted.length, before);
    worker.emit({ type: "progress" });
    assert.equal(n, 0);
    await assert.rejects(client.readPixels(), /disposed/);
  });
});

describe("debouncing", () => {
  let h;
  beforeEach(async () => {
    h = await readyClient({ debounceMs: 40 });
    mock.timers.enable({ apis: ["setTimeout"] });
  });
  afterEach(() => mock.timers.reset());

  test("scheduleRender coalesces rapid calls and uses the factory at fire time", () => {
    let x = 0;
    for (let i = 0; i < 5; i++) {
      x = i;
      h.client.scheduleRender(() => ({ ...BASE, bounds: [x, 0, x + 1, 1] }));
    }
    mock.timers.tick(39);
    assert.equal(h.worker.count("nativeTiles3857"), 0);
    x = 99;
    mock.timers.tick(1);
    assert.equal(h.worker.count("nativeTiles3857"), 1);
    assert.deepEqual(h.worker.last("nativeTiles3857").bounds, [99, 0, 100, 1]);
  });

  test("factory returning null skips render", () => {
    h.client.scheduleRender(() => null, 10);
    mock.timers.tick(20);
    assert.equal(h.worker.count("nativeTiles3857"), 0);
  });

  test("cancelPendingRender prevents firing", () => {
    h.client.scheduleRender(BASE, 10);
    h.client.cancelPendingRender();
    mock.timers.tick(50);
    assert.equal(h.worker.count("nativeTiles3857"), 0);
  });

  test("render cancels pending debounced render", () => {
    h.client.scheduleRender({ ...BASE, vmax: 7 }, 10);
    h.client.render(BASE);
    mock.timers.tick(50);
    assert.equal(h.worker.count("nativeTiles3857"), 1);
    assert.equal(h.worker.last("nativeTiles3857").vmax, 1);
  });

  test("flushPendingRender runs immediately once", () => {
    assert.equal(h.client.flushPendingRender(), false);
    h.client.scheduleRender(BASE, 1000);
    assert.equal(h.client.flushPendingRender(), true);
    assert.equal(h.worker.count("nativeTiles3857"), 1);
    mock.timers.tick(2000);
    assert.equal(h.worker.count("nativeTiles3857"), 1);
  });

  test("dispose cancels pending render", () => {
    h.client.scheduleRender(BASE, 10);
    h.client.dispose();
    mock.timers.tick(50);
    assert.equal(h.worker.count("nativeTiles3857"), 0);
  });
});

describe("style", () => {
  test("native mode sends nativeStyle without re-rendering", async () => {
    const { client, worker } = await readyClient();
    client.render(BASE);
    const style = client.setStyle({ ramp: "Magma", vmin: 5, vmax: 6, resample: "nearest" });
    assert.equal(worker.count("nativeTiles3857"), 1);
    const m = worker.last("nativeStyle");
    assert.deepEqual(m.style, { rampKind: 3, discrete: false, vmin: 5, vmax: 6, resample: 0 });
    assert.deepEqual(style, m.style);
    assert.equal(client.lastRenderOpts.rampKind, 3);
    assert.equal(client.lastRenderOpts.vmin, 5);
    assert.equal("ramp" in client.lastRenderOpts, false);
  });

  test("discrete ramps force nearest resampling", async () => {
    const { client, worker } = await readyClient();
    client.render({ ...BASE, resample: "bilinear" });
    assert.equal(worker.last("nativeTiles3857").resample, 1);
    client.setStyle({ ramp: "nlcd", resample: 1 });
    assert.equal(worker.last("nativeStyle").style.resample, 0);
    assert.equal(worker.last("nativeStyle").style.discrete, true);
    client.setStyle({ rampKind: 5 });
    assert.equal(worker.last("nativeStyle").style.resample, 0);
    client.render({ ...BASE, ramp: "worldcover", resample: 1 });
    assert.equal(worker.last("nativeTiles3857").resample, 0);
  });

  test("new ramp drops a stale custom palette", async () => {
    const { client, worker } = await readyClient();
    const lut = new Uint8Array(1024);
    client.setStyle({ paletteBytes: lut, discrete: true });
    assert.equal(worker.last("nativeStyle").style.paletteBytes, lut);
    client.setStyle({ ramp: 1 });
    assert.equal("paletteBytes" in worker.last("nativeStyle").style, false);
  });

  test("patches mode re-submits render", async () => {
    const { client, worker } = await readyClient();
    client.render({ ...BASE, mode: "patches" });
    client.setStyle({ vmin: -1, vmax: 2 });
    assert.equal(worker.count("nativeStyle"), 0);
    assert.equal(worker.count("viewport3857"), 2);
    const m = worker.last("viewport3857");
    assert.deepEqual([m.vmin, m.vmax, m.rampKind], [-1, 2, 2]);
  });

  test("invalid style throws", async () => {
    const { client } = await readyClient();
    assert.throws(() => client.setStyle({ ramp: "rainbow-unicorn" }), RangeError);
    assert.throws(() => client.setStyle({ resample: "cubic" }), RangeError);
  });
});

describe("RGB true color", () => {
  const ENV = { r: { idx: 0, addOffset: -1000 }, g: { idx: 1, addOffset: -1000 }, b: { idx: 2, addOffset: -1000 } };
  const RGB = {
    sources: ["https://example.com/B04.tif", "https://example.com/B03.tif", "https://example.com/B02.tif"],
    rgb: "r, g, b",
    env: ENV,
    bounds: [0, 0, 100, 100],
    width: 10,
    height: 10,
    ramp: "grayscale",
    vmin: 0,
    vmax: 3000,
    gamma: 2,
    resample: "bilinear",
  };

  test("splitChannelFormulas splits top-level commas only", () => {
    assert.deepEqual(splitChannelFormulas(" r , clamp(g, 0, 1), b "), ["r", "clamp(g, 0, 1)", "b"]);
    assert.throws(() => splitChannelFormulas("r, g"), SyntaxError);
    assert.throws(() => splitChannelFormulas("r, , b"), SyntaxError);
    assert.throws(() => splitChannelFormulas("r, g, b, a"), SyntaxError);
  });

  test("render compiles 3 channels and posts rgbIrBytes + gamma", async () => {
    const { client, worker } = await readyClient();
    assert.equal(client.render(RGB), true);
    const m = worker.last("nativeTiles3857");
    assert.equal(m.irBytes, null);
    assert.deepEqual(m.rgbIrBytes, ["r", "g", "b"].map((c) => compileFormula(c, ENV)));
    assert.equal(m.gamma, 2);
    assert.equal(m.discrete, false);
    assert.equal(m.resample, 1);
    assert.deepEqual([m.vmin, m.vmax], [0, 3000]);
    assert.equal(client.rgb, true);

    // Array form, `rgb: true` + formula, and precompiled IR are equivalent; patches mode works too.
    client.render({ ...RGB, rgb: ["r", "g", "b"], mode: "patches" });
    assert.deepEqual(worker.last("viewport3857").rgbIrBytes, m.rgbIrBytes);
    client.render({ ...RGB, rgb: true, formula: "r,g,b", mode: "native" });
    assert.equal(worker.count("nativeTiles3857"), 2);
    assert.deepEqual(worker.last("nativeTiles3857").rgbIrBytes, m.rgbIrBytes);
    const { rgb: _rgb, ...noRgb } = RGB;
    client.render({ ...noRgb, rgbIrBytes: m.rgbIrBytes });
    assert.equal(worker.count("nativeTiles3857"), 3);
    assert.deepEqual(worker.last("nativeTiles3857").rgbIrBytes, m.rgbIrBytes);

    // A scalar render afterwards carries no RGB fields.
    client.render(BASE);
    assert.equal(worker.count("nativeTiles3857"), 4);
    const s = worker.last("nativeTiles3857");
    assert.equal("rgbIrBytes" in s, false);
    assert.equal("gamma" in s, false);
    assert.equal(client.rgb, false);
  });

  test("RGB ignores discrete ramps for resampling", async () => {
    const { client, worker } = await readyClient();
    client.render({ ...RGB, ramp: "nlcd" });
    const m = worker.last("nativeTiles3857");
    assert.equal(m.discrete, false);
    assert.equal(m.resample, 1);
  });

  test("RGB option errors throw synchronously without posting", async () => {
    const { client, worker } = await readyClient();
    assert.throws(() => client.render({ ...RGB, rgb: "r, g" }), SyntaxError);
    assert.throws(() => client.render({ ...RGB, rgb: "r, g, nope" }));
    assert.throws(() => client.render({ ...RGB, gamma: 0 }), RangeError);
    assert.throws(() => client.render({ ...RGB, type: "xyzTile" }), RangeError);
    assert.throws(() => client.render({ ...RGB, rgb: undefined, rgbIrBytes: [new Uint8Array(1)] }), TypeError);
    assert.equal(worker.count("nativeTiles3857"), 0);
  });

  test("setStyle: resample is a GPU update, stretch changes re-render", async () => {
    const { client, worker } = await readyClient();
    client.render(RGB);
    client.setStyle({ resample: "nearest" });
    assert.equal(worker.count("nativeTiles3857"), 1);
    const st = worker.last("nativeStyle").style;
    assert.equal(st.resample, 0);
    assert.equal(st.discrete, false);

    client.setStyle({ vmin: 0, vmax: 3000 }); // unchanged stretch: no re-render
    assert.equal(worker.count("nativeTiles3857"), 1);
    assert.equal(worker.count("nativeStyle"), 2);

    client.setStyle({ vmax: 2500 });
    assert.equal(worker.count("nativeTiles3857"), 2);
    assert.equal(worker.count("nativeStyle"), 2);
    let m = worker.last("nativeTiles3857");
    assert.deepEqual([m.vmax, m.gamma, m.resample], [2500, 2, 0]);
    assert.deepEqual(m.rgbIrBytes, ["r", "g", "b"].map((c) => compileFormula(c, ENV)));

    client.setStyle({ gamma: 1.5 });
    assert.equal(worker.count("nativeTiles3857"), 3);
    m = worker.last("nativeTiles3857");
    assert.equal(m.gamma, 1.5);
    assert.equal(client.lastRenderOpts.gamma, 1.5);
    assert.throws(() => client.setStyle({ gamma: -1 }), RangeError);
  });
});

describe("misc commands", () => {
  test("setCamera, setMeshOverlay, step", async () => {
    const { client, worker } = makeClient();
    client.init(new MockOffscreen());
    assert.equal(client.setCamera([0, 0, 1, 1], 2, 3), false);
    worker.emit({ type: "ready", renderer: "webgl2" });
    client.setCamera([0, 0, 1, 1], 2, 3);
    assert.deepEqual(worker.last("camera"), { type: "camera", bounds: [0, 0, 1, 1], width: 2, height: 3 });
    client.setCamera([0, 0, 1, 1], 2, 3, { reverseWheel: true });
    assert.deepEqual(worker.last("camera"), { type: "camera", bounds: [0, 0, 1, 1], width: 2, height: 3, reverseWheel: true });
    client.render(BASE);
    client.setMeshOverlay(0);
    assert.deepEqual(worker.last("mesh"), { type: "mesh", enabled: false });
    assert.equal(client.lastRenderOpts.mesh, false);
    client.step();
    assert.deepEqual(worker.last("netStep"), { type: "netStep" });
  });

  test("clearCache re-submits cold, merged with opts", async () => {
    const { client, worker } = await readyClient();
    assert.equal(client.clearCache(), false);
    assert.equal(worker.count("nativeTiles3857"), 0);
    client.clearCache(BASE);
    assert.equal(worker.last("nativeTiles3857").coldReload, true);
    client.render({ ...BASE, slowMo: "net1" });
    client.clearCache({ arenaBytes: 1 << 20 });
    const m = worker.last("nativeTiles3857");
    assert.deepEqual([m.forceReplay, m.coldReload, m.arenaBytes, m.slowMo], [true, true, 1 << 20, "net1"]);
    client.render(BASE);
    assert.equal(worker.last("nativeTiles3857").coldReload, false);
  });

  test("readPixels resolves on pixels and requires testHooks", async () => {
    const { client, worker } = await readyClient({ testHooks: true });
    const p = client.readPixels();
    assert.equal(worker.last("readPixels").type, "readPixels");
    worker.emit({ type: "pixels", width: 2, height: 1, pixels: new Uint8Array(8) });
    assert.equal((await p).width, 2);
    const q = client.readPixels();
    worker.emit({ type: "error", message: "nope" });
    await assert.rejects(q, /nope/);

    const plain = await readyClient();
    await assert.rejects(plain.client.readPixels(), /testHooks/);
  });
});

describe("geo & camera helpers", () => {
  const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);

  test("constants & normalization", () => {
    assert.equal(WORLD_SPAN, ORIGIN_SHIFT * 2);
    assert.ok(Object.isFrozen(RAMP) && Object.isFrozen(RESAMPLE));
    assert.equal(normalizeRamp("ViRiDiS"), 2);
    assert.equal(normalizeRamp("turbo"), "turbo");
    assert.equal(normalizeRamp("Viridis_R"), "viridis_r");
    assert.equal(normalizeRamp(5), 5);
    assert.throws(() => normalizeRamp(6), RangeError);
    assert.throws(() => normalizeRamp(1.5), RangeError);
    assert.throws(() => normalizeRamp(null), RangeError);
    assert.equal(normalizeResample("Bilinear"), 1);
    assert.equal(normalizeResample(0), 0);
    assert.throws(() => normalizeResample(2), RangeError);
    assert.equal(isDiscreteRamp(4), true);
    assert.equal(isDiscreteRamp("worldcover"), true);
    assert.equal(isDiscreteRamp(2), false);
    assert.equal(isDiscreteRamp("junk"), false);
    assert.ok(new ExprBuilder().const(1) instanceof ExprRef);
  });

  test("lon/lat <-> 3857 round-trip", () => {
    for (const v of lonLatTo3857(0, 0)) close(v, 0);
    close(lonLatTo3857(180, 0)[0], ORIGIN_SHIFT);
    for (const [lon, lat] of [[13.224, 78.622], [-122.38, 37.76], [169.44, -77.41]]) {
      const [x, y] = lonLatTo3857(lon, lat);
      const [lon2, lat2] = mercator3857ToLonLat(x, y);
      close(lon2, lon, 1e-9);
      close(lat2, lat, 1e-9);
    }
  });

  test("zoom <-> resolution round-trip", () => {
    close(zoomToResolution(0), 156543.03392804097);
    for (const z of [0, 3.5, 12, 19]) close(resolutionToZoom(zoomToResolution(z)), z, 1e-12);
  });

  test("viewportBounds, panCamera, zoomCameraAt", () => {
    assert.deepEqual(viewportBounds(100, 200, 2, 10, 20), [90, 180, 110, 220]);
    const cam = { cx: 1000, cy: 2000, res: 10 };
    assert.deepEqual(panCamera(cam, 3, -4), { cx: 970, cy: 1960, res: 10 });
    assert.deepEqual(cam, { cx: 1000, cy: 2000, res: 10 });

    const [w, h, px, py] = [800, 600, 123, 456];
    const world = (c) => [c.cx + (px - w / 2) * c.res, c.cy - (py - h / 2) * c.res];
    const z = zoomCameraAt(cam, 0.5, px, py, w, h);
    assert.equal(z.res, 5);
    const [a, b] = [world(cam), world(z)];
    close(a[0], b[0]);
    close(a[1], b[1]);
    assert.equal(zoomCameraAt(cam, 0.001, px, py, w, h).res, 2);
    assert.equal(zoomCameraAt(cam, 1e6, px, py, w, h).res, 5000);
    assert.equal(zoomCameraAt(cam, 0.001, px, py, w, h, 0.5).res, 0.5);
  });
});

describe("URL hash helpers", () => {
  test("round-trip", () => {
    const state = {
      scene: "s2-sf", mode: "patches", mesh: false, slow: "step", grid: true,
      expr: "(nir - red) / (nir + red)", arena: 16777216, resample: 0, ramp: 4,
      vmin: -0.25, vmax: 0.75, camera: { cx: -1.5e7, cy: 4.5e6, res: 120 }, cog: null,
    };
    const hash = formatHashState(state);
    assert.ok(hash.startsWith("#scene=s2-sf&mode=patches&mesh=0&slow=step&grid=1&expr="));
    assert.deepEqual(parseHashState(hash), state);
    assert.deepEqual(parseHashState(hash.slice(1)), state);
    assert.equal(formatHashState({ camera: [1, 2, 3] }), "#camera=1%2C2%2C3");
  });

  test("defaults and invalid input resilience", () => {
    const empty = parseHashState("");
    assert.deepEqual(empty, {
      scene: null, mode: "native", mesh: true, slow: null, grid: false, expr: null, arena: null,
      resample: null, ramp: null, vmin: null, vmax: null, camera: null, cog: null,
    });
    assert.deepEqual(parseHashState(undefined), empty);
    const bad = parseHashState(
      "#mode=gpu&slow=fast&arena=-3&ramp=9&vmin=5&vmax=1&camera=1,2,1&resample=7&mesh=yes&grid=true",
    );
    assert.equal(bad.mode, "native");
    assert.equal(bad.slow, null);
    assert.equal(bad.arena, null);
    assert.equal(bad.ramp, null);
    assert.equal(bad.vmin, null);
    assert.equal(bad.vmax, null);
    assert.equal(bad.camera, null);
    assert.equal(bad.resample, 1);
    assert.equal(bad.mesh, true);
    assert.equal(bad.grid, false);
    assert.equal(parseHashState("#camera=1,2").camera, null);
    assert.equal(parseHashState("#camera=a,2,3").camera, null);
    assert.equal(parseHashState("#camera=,2,3").camera, null);
    assert.equal(parseHashState("#vmin=&vmax=1").vmin, null);
    assert.equal(parseHashState("#ramp=magma").ramp, 3);
    assert.equal(parseHashState("#%E0%A4%A").scene, null);
  });
});

describe("viewport sketch", () => {
  const sketch = (bins) => ({
    valid: 10, invalid: 2, min: 1, max: 9, mean: 5, stddev: 2, p2: 1.5, p50: 5, p98: 8.5, bins,
  });

  test("sketch events follow the latest render and its restyles only", async () => {
    const { client, worker } = await readyClient();
    const events = [];
    client.on("sketch", (e) => events.push(e));
    client.render(BASE);
    const first = worker.last("nativeTiles3857").viewportId;
    client.render({ ...BASE, bounds: [1, 1, 101, 101] });
    const second = worker.last("nativeTiles3857").viewportId;
    assert.equal(client.renderId, second);
    assert.ok(second > first);

    // A late result from the superseded render is ignored.
    worker.emit({ type: "done", viewportId: first, sketch: sketch([9]), rampColors: ["a"], stats: {} });
    assert.equal(client.sketch, null);
    assert.equal(events.length, 0);

    worker.emit({ type: "done", viewportId: second, sketch: sketch([1, 2]), rampColors: ["x", "y"], stats: {} });
    assert.deepEqual(client.sketch, sketch([1, 2]));
    assert.deepEqual(events.at(-1), {
      viewportId: second, reason: "done", sketch: sketch([1, 2]), rampColors: ["x", "y"],
    });

    // A restyle re-bins the same sketch. Moments and percentiles stay fixed.
    worker.emit({ type: "nativeStyled", viewportId: second, bins: [3, 0], rampColors: ["p", "q"],
      rows: 0, uploads: 0, gets: 0, styleMs: 0.01 });
    assert.deepEqual(client.sketch, sketch([3, 0]));
    assert.equal(events.at(-1).reason, "styled");
    assert.deepEqual(events.at(-1).rampColors, ["p", "q"]);
    worker.emit({ type: "nativeStyled", viewportId: first, bins: [7, 7], rows: 0, uploads: 0, gets: 0 });
    assert.deepEqual(client.sketch.bins, [3, 0]);
    assert.equal(events.length, 2);
  });

  test("autoStretch applies P2-P98 as a zero-GET native restyle", async () => {
    const { client, worker } = await readyClient();
    assert.equal(client.autoStretch(), null);
    client.render(BASE);
    const id = worker.last("nativeTiles3857").viewportId;
    worker.emit({ type: "done", viewportId: id, sketch: sketch([1]), stats: {} });
    const style = client.autoStretch();
    assert.equal(style.vmin, 1.5);
    assert.equal(style.vmax, 8.5);
    const posted = worker.last("nativeStyle");
    assert.equal(posted.style.vmin, 1.5);
    assert.equal(posted.style.vmax, 8.5);
    assert.equal(worker.count("nativeTiles3857"), 1);

    // No visible values, or a degenerate range, cannot stretch.
    client.render(BASE);
    const next = worker.last("nativeTiles3857").viewportId;
    worker.emit({ type: "done", viewportId: next, sketch: { ...sketch([0]), p98: 1.5 }, stats: {} });
    assert.equal(client.autoStretch(), null);
  });
});

describe("inspection", () => {
  const exact = (o = {}) => ({
    kind: "scalar", valid: true, value: 12.5, srcX: 3, srcY: 4, ifd: 1, raw: 12, rgb: null, rgba: null, ...o,
  });

  test("inspect posts a sequenced request and prefers the drawn GPU texel", async () => {
    const { client, worker } = await readyClient();
    const p = client.inspect(100, -200);
    const m = worker.last("inspect");
    assert.deepEqual([m.x, m.y], [100, -200]);
    const gpu = { value: 12.25, valid: true, ifd: 0, tx: 1, ty: 2, col: 5, row: 6 };
    worker.emit({ type: "inspected", seq: m.seq, x: 100, y: -200, gpu, exact: exact() });
    const r = await p;
    assert.equal(r.source, "gpu");
    assert.equal(r.kind, "scalar");
    assert.equal(r.value, 12.25);
    assert.equal(r.ifd, 0);
    assert.deepEqual(r.tile, { tx: 1, ty: 2, col: 5, row: 6 });
    assert.deepEqual([r.srcX, r.srcY, r.raw], [3, 4, 12]);
    assert.equal(r.exact.ifd, 1);
  });

  test("resident RGB cursor channels survive the public inspect API", async () => {
    const { client, worker } = await readyClient();
    const read = client.inspect(1, 2);
    const gpu = {value: NaN, valid: true, rgb: [12, 34, 56], rgba: [12, 34, 56, 255], scene: 1};
    worker.emit({type: "inspected", seq: worker.last("inspect").seq, x: 1, y: 2, gpu});
    const hit = await read;
    assert.deepEqual([hit.kind, hit.rgb, hit.rgba, hit.scene], ["rgb", gpu.rgb, gpu.rgba, 1]);
  });

  test("a derived texel carries its exact winner only in the active view", async () => {
    const { client, worker } = await readyClient();
    for (const fallback of [false, true]) {
      const read = client.inspect(1, 2);
      const gpu = { valid: true, value: 12.5, fallback };
      worker.emit({ type: "inspected", seq: worker.last("inspect").seq, x: 1, y: 2, gpu, exact: exact({ scene: 3 }) });
      assert.equal((await read).scene, fallback ? null : 3);
    }
  });

  test("engine readouts: nodata, RGB triples, and nothing resident", async () => {
    const { client, worker } = await readyClient();
    const a = client.inspect(1, 2), b = client.inspect(3, 4), c = client.inspect(5, 6);
    const [ma, mb, mc] = worker.posted.filter((m) => m.type === "inspect");
    // Replies may arrive out of order; each resolves its own request.
    worker.emit({ type: "inspected", seq: mc.seq, x: 5, y: 6, gpu: null, exact: null });
    worker.emit({ type: "inspected", seq: mb.seq, x: 3, y: 4, gpu: null,
      exact: exact({ kind: "rgb", value: NaN, rgb: [100, 200, NaN], rgba: [0, 0, 0, 0], valid: false }) });
    worker.emit({ type: "inspected", seq: ma.seq, x: 1, y: 2, gpu: null, exact: exact({ valid: false, value: NaN }) });
    const ra = await a;
    assert.equal(ra.source, "engine");
    assert.equal(ra.valid, false);
    assert.ok(Number.isNaN(ra.value));
    assert.equal(ra.tile, null);
    const rb = await b;
    assert.equal(rb.kind, "rgb");
    assert.deepEqual(rb.rgb, [100, 200, NaN]);
    assert.deepEqual(rb.rgba, [0, 0, 0, 0]);
    assert.equal(await c, null);
  });

  test("inspect resolves null before ready or for non-finite points; dispose rejects", async () => {
    const { client, worker } = makeClient();
    assert.equal(await client.inspect(0, 0), null);
    const p0 = client.init(new MockOffscreen());
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p0;
    assert.equal(await client.inspect(NaN, 0), null);
    assert.equal(worker.count("inspect"), 0);
    const p = client.inspect(0, 0);
    client.dispose();
    await assert.rejects(p, /disposed/);
    await assert.rejects(client.inspect(0, 0), /disposed/);
  });
});

describe("native mosaic", () => {
  const { sources, ...scalar } = BASE;
  const west = [-13e6, 4e6, -12.5e6, 4.5e6];

  test("mosaic posts nativeMosaic3857 with painter-ordered scene inputs", async () => {
    const { client, worker } = await readyClient();
    const mosaic = [
      "https://example.com/bottom.tif",
      { url: "https://example.com/mid.tif", band: 2, bounds3857: west },
      { inputs: [{ url: "https://example.com/red.tif" }, { url: "https://example.com/nir.tif", revision: 3 }] },
    ];
    assert.equal(client.render({ ...scalar, mosaic, slowMo: "paced" }), true);
    const m = worker.last("nativeMosaic3857");
    assert.equal(worker.count("nativeTiles3857"), 0);
    assert.deepEqual(m.scenes, [
      { inputs: [{ url: "https://example.com/bottom.tif" }] },
      { inputs: [{ url: "https://example.com/mid.tif", band: 2 }], bounds3857: west },
      { inputs: [{ url: "https://example.com/red.tif" }, { url: "https://example.com/nir.tif", revision: 3 }] },
    ]);
    assert.deepEqual(m.sources, ["https://example.com/bottom.tif", "https://example.com/mid.tif",
      "https://example.com/red.tif", "https://example.com/nir.tif"]);
    assert.equal(m.inputs, undefined);
    assert.deepEqual(m.irBytes, compileFormula("elev", { elev: 0 }));
    assert.equal(m.slowMo, "paced");
    assert.equal(client.mode, "native");
    // Styles stay zero-GET GPU updates, and a re-render keeps the scene list.
    client.setStyle({ vmax: 9 });
    assert.equal(worker.last("nativeStyle").style.vmax, 9);
    client.clearCache();
    assert.deepEqual(worker.last("nativeMosaic3857").scenes, m.scenes);
    assert.equal(worker.last("nativeMosaic3857").coldReload, true);
  });

  test("mosaic accepts RGB and rejects patches mode, other types and malformed scenes synchronously", async () => {
    const { client, worker } = await readyClient();
    const mosaic = ["https://example.com/a.tif"];
    client.render({ ...scalar, mosaic, rgb: ["b0", "b0", "b0"], env: {b0:0} });
    assert.equal(worker.last("nativeMosaic3857").rgbIrBytes.length, 3);
    assert.throws(() => client.render({ ...scalar, mosaic, mode: "patches" }), /native mode/);
    assert.throws(() => client.render({ ...scalar, mosaic, type: "viewport3857" }), /requires render type/);
    assert.throws(() => client.render({ ...BASE, type: "nativeMosaic3857" }), /requires `mosaic`/);
    assert.throws(() => client.render({ ...scalar, mosaic: [] }), /1\.\.1024 scenes/);
    assert.throws(() => client.render({ ...scalar, mosaic: [{ inputs: [] }] }), /scene 0/);
    assert.throws(() => client.render({ ...scalar, mosaic: [{ url: "a", bounds3857: [1, 0, 0, 1] }] }), /bounds3857/);
    assert.equal(worker.count("nativeMosaic3857"), 1);
    assert.equal(MAX_MOSAIC_SCENES, 1024);
    client.render({ ...scalar, mosaic: Array(1024).fill(mosaic[0]), viewportStats: "sampled", overview: false });
    const wide = worker.last("nativeMosaic3857");
    assert.equal(wide.scenes.length, 1024);
    assert.equal(wide.overview, false);
    assert.throws(() => normalizeMosaic(Array(1025).fill("https://example.com/a.tif")), /1\.\.1024/);
  });

  test("mosaic inspection reports the drawn scene", async () => {
    const { client, worker } = await readyClient();
    client.render({ ...scalar, mosaic: ["https://example.com/a.tif", "https://example.com/b.tif"] });
    const p = client.inspect(10, 20), q = client.inspect(30, 40);
    const [a, b] = worker.posted.filter((m) => m.type === "inspect");
    worker.emit({ type: "inspected", seq: a.seq, x: 10, y: 20,
      gpu: { value: 2, valid: true, ifd: 0, tx: 0, ty: 0, col: 1, row: 1, scene: 1 }, exact: null });
    worker.emit({ type: "inspected", seq: b.seq, x: 30, y: 40, gpu: null,
      exact: { kind: "scalar", valid: false, value: NaN, srcX: 0, srcY: 0, ifd: 0, raw: 0, rgb: null, rgba: null, scene: 0 } });
    assert.equal((await p).scene, 1);
    assert.equal((await q).scene, 0);
    client.render(BASE);
    const r = client.inspect(0, 0);
    const m = worker.last("inspect");
    worker.emit({ type: "inspected", seq: m.seq, x: 0, y: 0, gpu: null,
      exact: { kind: "scalar", valid: true, value: 1, srcX: 0, srcY: 0, ifd: 0, raw: 1, rgb: null, rgba: null } });
    assert.equal((await r).scene, null);
  });
});

describe("probe", () => {
  afterEach(() => mock.timers.reset());

  test("probe posts parsed URLs and resolves footprints", async () => {
    const { client, worker } = await readyClient();
    mock.timers.enable({ apis: ["setTimeout"] });
    client.scheduleRender(BASE, 50);
    const p = client.probe(" https://e.com/b4.tif , https://e.com/b8.tif ");
    const m = worker.last("probe");
    assert.deepEqual(m.sources, ["https://e.com/b4.tif", "https://e.com/b8.tif"]);
    worker.emit({ type: "probed", seq: m.seq, sources: m.sources, bytesMeta: 4096, httpGets: 2,
      bounds: [[-10, -20, 30, 40, 512, 256], null] });
    const r = await p;
    assert.deepEqual(r.bounds, [-10, -20, 30, 40]);
    assert.deepEqual(r.footprints[0], { bounds: [-10, -20, 30, 40], width: 512, height: 256 });
    assert.equal(r.footprints[1], null);
    assert.deepEqual([r.bytesMeta, r.httpGets], [4096, 2]);
    // A probe supersedes any pending debounced render.
    // Deterministic: advance mocked time well past the 50 ms debounce.
    mock.timers.tick(500);
    assert.equal(worker.count("nativeTiles3857"), 0);
  });

  test("probe rejects on worker errors, bad URLs, and before ready", async () => {
    const { client, worker } = await readyClient();
    const p = client.probe("https://e.com/x.tif");
    worker.emit({ type: "probeError", seq: worker.last("probe").seq, message: "HTTP 403 Forbidden" });
    await assert.rejects(p, /HTTP 403 Forbidden/);
    await assert.rejects(client.probe("ftp://e.com/x.tif"), /Only http\(s\)/);
    await assert.rejects(client.probe(""), /Paste a COG URL/);
    await assert.rejects(client.probe("x.tif"), /Not a valid URL/);
    assert.equal(worker.count("probe"), 1);
    const r = client.probe("x.tif", { base: "https://e.com/dir/" });
    assert.deepEqual(worker.last("probe").sources, ["https://e.com/dir/x.tif"]);
    worker.emit({ type: "probed", seq: worker.last("probe").seq, sources: [], bounds: [null], bytesMeta: 0, httpGets: 0 });
    assert.equal((await r).bounds, null);

    const fresh = makeClient();
    await assert.rejects(fresh.client.probe("https://e.com/x.tif"), /not ready/);
  });

  test("probe times out, cancels the worker query, and ignores late replies", async () => {
    mock.timers.enable({ apis: ["setTimeout"] });
    const { client, worker } = await readyClient();
    const p = client.probe("https://e.com/x.tif", { timeoutMs: 5000 });
    const seq = worker.last("probe").seq;
    mock.timers.tick(5000);
    await assert.rejects(p, /timed out after 5 s/);
    assert.deepEqual(worker.last("cancelProbe"), { type: "cancelProbe", seq });
    assert.equal(worker.count("cancel"), 0);
    worker.emit({ type: "probed", seq, sources: [], bounds: [], bytesMeta: 0, httpGets: 0 });
  });

  test("a superseded probe rejects at once", async () => {
    const { client, worker } = await readyClient();
    const p = client.probe("https://e.com/x.tif");
    client.render(BASE);
    worker.emit({ type: "probeError", seq: worker.last("probe").seq, superseded: true, message: "Probe superseded" });
    await assert.rejects(p, (e) => e.superseded === true && !e.cancelled && /superseded/.test(e.message));
    assert.equal(client.requestRender(BASE).status, "deduped");
  });

  test("a cancelled probe rejects with cancelled: true and not superseded", async () => {
    const { client, worker } = await readyClient();
    const p = client.probe("https://e.com/x.tif");
    worker.emit({ type: "probeError", seq: worker.last("probe").seq, superseded: false, cancelled: true, message: "Probe cancelled" });
    await assert.rejects(p, (e) => e.cancelled === true && !e.superseded && /cancel/i.test(e.message));
  });

  test("a probe timeout does not abort a newer render", async () => {
    mock.timers.enable({ apis: ["setTimeout"] });
    const { client, worker } = await readyClient();
    const p = client.probe("https://e.com/x.tif", { timeoutMs: 5000 });
    client.render(BASE);
    mock.timers.tick(5000);
    await assert.rejects(p, /timed out/);
    assert.equal(worker.count("cancel"), 0);
    assert.equal(client.requestRender(BASE).status, "deduped");
  });

  test("dispose rejects a pending probe", async () => {
    const { client } = await readyClient();
    const p = client.probe("https://e.com/x.tif", { timeoutMs: 0 });
    client.dispose();
    await assert.rejects(p, /disposed/);
  });
});

describe("failed init", () => {
  // A worker whose postMessage refuses the canvas transfer, as a browser does for a canvas
  // that already has a context or was transferred before (DataCloneError).
  class RefusingWorker extends MockWorker {
    postMessage(msg, transfer) {
      if (msg.type === "init") throw new DOMException("An OffscreenCanvas could not be cloned because it was detached.", "DataCloneError");
      super.postMessage(msg, transfer);
    }
  }

  test("a nontransferable canvas (DataCloneError) settles init once: failed, worker terminated, no waiter", async () => {
    const worker = new RefusingWorker(null);
    let factories = 0;
    const client = new RastergeistClient({ workerFactory: () => { factories++; return worker; } });
    const listeners = new Map();
    const prevDocument = globalThis.document;
    globalThis.document = {
      hidden: false,
      addEventListener(type, fn) { listeners.set(type, (listeners.get(type) ?? 0) + 1); },
      removeEventListener(type, fn) { listeners.set(type, listeners.get(type) - 1); },
    };
    const events = [];
    client.on("ready", (m) => events.push(m));
    let init;
    try {
      init = client.init(new MockHtmlCanvas());
    } finally {
      globalThis.document = prevDocument;
    }
    const err = await init.then(() => null, (e) => e);
    assert.ok(err, "init must reject, not hang");
    assert.equal(err.code, STARTUP_ERROR.CANVAS_TRANSFER);
    assert.equal(err.name, "StartupError");
    assert.equal(err.cause?.name, "DataCloneError");
    assert.match(err.message, /could not transfer the canvas/);
    assert.equal(factories, 1);
    assert.equal(worker.terminated, true, "the worker is not orphaned");
    assert.equal(worker.onmessage, null);
    assert.equal(worker.onerror, null);
    assert.equal(client._initWaiter, null, "no pending init waiter");
    assert.equal(client.failed, true);
    assert.equal(client.ready, false);
    assert.equal(listeners.get("visibilitychange"), 0, "the visibility listener is removed again");
    // A late message from the (terminated) worker changes nothing.
    worker.emit({ type: "ready", renderer: "webgl2" });
    assert.equal(client.ready, false);
    assert.deepEqual(events, []);
    await assert.rejects(client.init(new MockOffscreen()), (e) => e === err);
    client.dispose();
    assert.equal(client.disposed, true);
  });

  test("a canvas whose control cannot be transferred rejects and terminates the spawned worker", async () => {
    let factories = 0;
    const spawned = [];
    const client = new RastergeistClient({ workerFactory: () => { factories++; const w = new MockWorker(null); spawned.push(w); return w; } });
    const canvas = { transferControlToOffscreen() { throw new DOMException("Cannot transfer control from a canvas that has a rendering context.", "InvalidStateError"); } };
    const err = await client.init(canvas).then(() => null, (e) => e);
    assert.equal(err?.code, STARTUP_ERROR.CANVAS_TRANSFER);
    assert.equal(err.cause?.name, "InvalidStateError");
    assert.equal(factories, 1);
    assert.equal(spawned[0].terminated, true, "the worker spawned before the transfer is terminated");
    assert.equal(spawned[0].posted.length, 0);
    assert.equal(client.failed, false, "nothing started: init may be retried with another canvas");
    const { client: c2, worker } = makeClient();
    await assert.rejects(c2.init(null), TypeError);
    await assert.rejects(c2.init("canvas"), TypeError);
    assert.equal(worker.posted.length, 0);
  });

  test("a worker that fails to spawn leaves the canvas attached", async () => {
    const client = new RastergeistClient({ workerFactory: () => { throw new Error("worker blocked by CSP"); } });
    const canvas = new MockHtmlCanvas();
    await assert.rejects(client.init(canvas), /worker blocked by CSP/);
    assert.equal(canvas.transfers, 0, "canvas control is never transferred when the worker cannot start");
    assert.equal(client.failed, false);
  });

  test("a classified worker startup error rejects init with its stable code", async () => {
    for (const code of Object.values(STARTUP_ERROR)) {
      const { client, worker } = makeClient();
      const init = client.init(new MockOffscreen());
      worker.emit({ type: "error", message: `WASM init failed: ${code}`, fatal: true, startup: true, code });
      const err = await init.then(() => null, (e) => e);
      assert.equal(err?.code, code);
      assert.equal(err.name, "StartupError");
      assert.equal(worker.terminated, true);
      assert.equal(client.failed, true);
    }
    // An unclassified error keeps a plain Error.
    const { client, worker } = makeClient();
    const init = client.init(new MockOffscreen());
    worker.emit({ type: "error", message: "WebGL2 init failed: x" });
    const err = await init.then(() => null, (e) => e);
    assert.equal(err.code, undefined);
    assert.equal(err.name, "Error");
  });

  for (const [name, fail] of [
    ["error message", (w) => w.emit({ type: "error", message: "WebGL2 init failed: x" })],
    ["worker crash", (w) => w.fail("WebGL2 init failed: x")],
  ]) {
    test(`${name} is terminal and drops queued renders`, async () => {
      const { client, worker } = makeClient();
      const init = client.init(new MockOffscreen());
      assert.equal(client.requestRender(BASE).status, "queued");
      const scheduled = client.scheduleRender({ ...BASE, vmax: 2 }, 10_000);
      fail(worker);
      await assert.rejects(init, /WebGL2 init failed/);
      assert.equal((await scheduled).status, "error");
      assert.equal(client.failed, true);
      assert.equal(client.ready, false);
      assert.equal(worker.terminated, true);
      assert.equal(worker.count("nativeTiles3857"), 0);
      const later = client.requestRender(BASE);
      assert.equal(later.status, "error");
      assert.match(later.error.message, /WebGL2 init failed/);
      assert.equal((await client.scheduleRender(BASE)).status, "error");
      assert.equal(client.render(BASE), false);
      for (const p of [client.init(new MockOffscreen()), client.inspect(0, 0), client.probe("https://e.com/x.tif")]) {
        await assert.rejects(p, /WebGL2 init failed/);
      }
      client.dispose();
    });
  }
});

describe("inspect failures", () => {
  afterEach(() => mock.timers.reset());

  test("a worker error rejects pending inspections", async () => {
    const { client, worker } = await readyClient();
    const p = client.inspect(0, 0);
    worker.fail("crash");
    await assert.rejects(p, /crash/);
    assert.equal(client.failed, false);
  });

  test("a missing reply times out", async () => {
    mock.timers.enable({ apis: ["setTimeout"] });
    const { client, worker } = await readyClient();
    const p = client.inspect(0, 0);
    mock.timers.tick(5000);
    await assert.rejects(p, /timed out after 5000 ms/);
    worker.emit({ type: "inspected", seq: worker.last("inspect").seq, x: 0, y: 0, gpu: null, exact: null });
  });
});

describe("render mode and restyle acks", () => {
  const ack = (worker, applied) => {
    const { seq } = worker.last("nativeStyle");
    worker.emit({ type: "nativeStyled", applied, seq, qid: 1, viewportId: worker.posted.findLast((m) => m.viewportId).viewportId });
  };
  const fallback = (worker, viewportId) => {
    worker.emit({ type: "mode", mode: "patches", viewportId });
    worker.emit({ type: "fallback", reason: "budget", viewportId });
  };

  test("a style update during the native→patches fallback is not lost", async () => {
    const { client, worker } = await readyClient();
    const styled = [];
    client.on("styled", (m) => styled.push(m));
    client.render({ ...BASE, mode: "native" });
    client.setStyle({ vmin: 5, vmax: 9 }); // in flight while the worker falls back
    fallback(worker, client.renderId);
    ack(worker, false);
    assert.equal(client.mode, "patches");
    assert.equal(worker.count("viewport3857"), 1);
    const m = worker.last("viewport3857");
    assert.deepEqual([m.vmin, m.vmax], [5, 9]);
    assert.equal(styled.length, 0);
    // Later restyles stay in patches mode.
    client.setStyle({ vmax: 8 });
    assert.equal(worker.count("viewport3857"), 2);
    assert.equal(worker.count("nativeTiles3857"), 1);
  });

  test("the key takes a restyle once applied, and dedups correctly while it is in flight", async () => {
    const { client, worker } = await readyClient();
    client.render(BASE);
    client.setStyle({ vmax: 9 });
    assert.equal(client.requestRender({ ...BASE, vmax: 9 }).status, "deduped");
    ack(worker, true);
    assert.equal(client.requestRender({ ...BASE, vmax: 9 }).status, "deduped");
    client.setStyle({ vmax: 7 });
    ack(worker, false); // refused in native mode: no re-render, and the key keeps the old style
    assert.equal(worker.count("nativeTiles3857"), 1);
    assert.equal(client.requestRender({ ...BASE, vmax: 7 }).status, "submitted");
  });

  test("a refused restyle after cancel() renders nothing; stale mode reports are ignored", async () => {
    const { client, worker } = await readyClient();
    client.render(BASE);
    const stale = client.renderId;
    client.render({ ...BASE, bounds: [1, 1, 2, 2] });
    fallback(worker, stale);
    assert.equal(client.mode, "native");
    client.setStyle({ vmax: 9 });
    const { seq } = worker.last("nativeStyle");
    client.cancel();
    worker.emit({ type: "nativeStyled", applied: false, seq, qid: 0 });
    assert.equal(worker.count("nativeTiles3857"), 2);
  });
});

describe("custom COG helpers", () => {
  test("parseSourceUrls", () => {
    assert.deepEqual(parseSourceUrls(["https://a/x.tif", " http://b/y.tif "]), ["https://a/x.tif", "http://b/y.tif"]);
    assert.throws(() => parseSourceUrls(Array(MAX_SOURCES + 1).fill("https://a/x.tif").join(",")), /At most 16/);
  });

  test("fitCamera frames bounds, honours a left inset, and clamps", () => {
    const cam = fitCamera([0, 0, 900, 450], 100, 100);
    assert.equal(cam.res, 10);
    assert.deepEqual([cam.cx, cam.cy], [450, 225]);
    const inset = fitCamera([0, 0, 900, 450], 200, 100, { insetLeft: 100 });
    assert.equal(inset.res, 10);
    assert.equal(inset.cx, 450 - 50 * 10);
    assert.equal(fitCamera([0, 0, 1, 1], 100, 100).res, 2);
    assert.equal(fitCamera([-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT], 10, 10).res, 5000);
    assert.throws(() => fitCamera([0, 0, 0, 1], 10, 10), RangeError);
  });

  test("hash state carries cog= URLs", () => {
    const spaced = [new URL("https://e.com/a b.tif?x=1&y=2").href];
    assert.deepEqual(parseHashState(formatHashState({ scene: "custom", cog: spaced })).cog, spaced);
    const simple = ["https://e.com/a.tif", "https://e.com/b.tif"];
    const parsed = parseHashState(formatHashState({ scene: "custom", cog: simple }));
    assert.deepEqual(parsed.cog, simple);
    assert.equal(parseHashState("#scene=custom&cog=javascript:alert(1)").cog, null);
    assert.equal(parseHashState("#scene=tilted").cog, null);
  });
});

describe("revision-scoped messages, ready flush order and transport death", () => {
  test("a delayed nativeView of a superseded render cannot flip the mode back to native", async () => {
    const { client, worker } = await readyClient();
    const a = client.requestRender({ ...BASE, mode: "native" }).renderId;
    const b = client.requestRender({ ...BASE, bounds: [0, 0, 50, 50], mode: "patches" }).renderId;
    assert.notEqual(a, b);
    worker.emit({ type: "nativeView", viewportId: a, qid: 1 });
    assert.equal(client.mode, "patches");
    assert.equal(client.lastRenderOpts.mode, "patches");
  });

  test("a delayed error of a superseded render keeps the newer render's dedup key and rejects no waiters", async () => {
    const { client, worker } = await readyClient();
    const events = [];
    client.on("error", (m) => events.push(m));
    const a = client.requestRender({ ...BASE }).renderId;
    client.requestRender({ ...BASE, bounds: [0, 0, 50, 50] });
    worker.emit({ type: "error", viewportId: a, message: "stale" });
    assert.equal(client.requestRender({ ...BASE, bounds: [0, 0, 50, 50] }).status, "deduped");
    assert.deepEqual(events, [], "a superseded render's error is not surfaced");
    // The current render's own error still clears the key.
    worker.emit({ type: "error", viewportId: client.renderId, message: "real" });
    assert.equal(client.requestRender({ ...BASE, bounds: [0, 0, 50, 50] }).status, "submitted");
  });

  test("stale done/progress/styled/mode messages are dropped; worker-wide errors still surface", async () => {
    const { client, worker } = await readyClient();
    const seen = [];
    for (const e of ["done", "progress", "styled", "error"]) client.on(e, () => seen.push(e));
    const a = client.requestRender({ ...BASE, mode: "native" }).renderId;
    client.requestRender({ ...BASE, bounds: [0, 0, 50, 50], mode: "native" });
    worker.emit({ type: "done", viewportId: a, sketch: { valid: 1, invalid: 0, p2: 0, p98: 1, bins: [1] }, stats: {} });
    worker.emit({ type: "progress", viewportId: a });
    worker.emit({ type: "nativeStyled", viewportId: a, applied: true, bins: [1] });
    worker.emit({ type: "mode", mode: "patches", viewportId: a });
    assert.deepEqual(seen, []);
    assert.equal(client.mode, "native");
    assert.equal(client.sketch, null);
    worker.emit({ type: "error", message: "worker-wide" });
    assert.deepEqual(seen, ["error"]);
  });

  test("a setStyle() inside a ready listener is ordered after the queued initial render", async () => {
    const { client, worker } = makeClient();
    const p = client.init(new MockOffscreen());
    client.render({ ...BASE, mode: "native" });
    client.on("ready", () => client.setStyle({ vmax: 5 }));
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    const types = worker.posted.map((m) => m.type);
    assert.deepEqual(types, ["init", "nativeTiles3857", "nativeStyle"]);
  });

  test("a synchronous postMessage failure leaves no dedup key: the retry posts", async () => {
    const { client, worker } = await readyClient();
    const real = worker.postMessage.bind(worker);
    let fail = true;
    worker.postMessage = (msg, t) => { if (fail && msg.type === "nativeTiles3857") throw new Error("DataCloneError"); real(msg, t); };
    const before = client.renderId;
    assert.throws(() => client.requestRender({ ...BASE }), /DataCloneError/);
    assert.equal(client.renderId, before, "no render id was consumed");
    fail = false;
    assert.equal(client.requestRender({ ...BASE }).status, "submitted");
  });

  test("a post-ready worker error settles pixel, inspect and probe waiters", async () => {
    const { client, worker } = await readyClient();
    const probe = client.probe?.(["https://example.com/a.tif"]);
    const inspect = client.inspect(1, 2, { timeoutMs: 0 });
    const outcomes = [probe, inspect].filter(Boolean).map((p) => p.then(() => "resolved", (e) => e.message));
    worker.fail("boom");
    const results = await Promise.all(outcomes);
    for (const r of results) assert.match(r, /boom/);
    assert.equal(client._probeWaiters.size, 0);
    assert.equal(client._inspectWaiters.size, 0);
  });
});

test("warm series and streaming series preserve request identity and scene labels", async () => {
  const {client,worker} = await readyClient();
  const scenes = [{id:"acquisition", datetime:"2020-01-01", url:"https://example.test/a"}];
  const samples = [{scene:0,status:"ok",value:1,valid:true,id:"acquisition"}];
  for (const fetch of [false,true]) {
    const delivered = [];
    const pending = client.inspectSeries(1,2,{scenes,fetch,onSample:s => delivered.push(s)});
    const req = worker.last("inspectSeries");
    assert.equal(req.fetch,fetch);
    assert.equal(req.scenes[0].id,scenes[0].id);
    worker.emit({type:"seriesSample",seq:req.seq,sample:samples[0]});
    const result = {samples, x:1,y:2,httpGets:Number(fetch),bytesFetched:Number(fetch)*23,fromCache:Number(!fetch),ms:2};
    worker.emit({type:"inspectedSeries",seq:req.seq,result});
    assert.deepEqual(await pending,result);
    assert.deepEqual(delivered,samples);
  }
  client.dispose();
});

test("composite options compile the key and participate in render deduplication", async () => {
  const {client,worker} = await readyClient();
  const opts = {mosaic:["https://t/a","https://t/b"],formula:"b0",env:{b0:0},bounds:[0,0,2,2],width:2,height:2};
  client.requestRender({...opts,composite:"min"});
  assert.deepEqual(worker.last("nativeMosaic3857").composite,{op:1});
  client.requestRender({...opts,composite:{op:"best",key:"b0",maximize:false}});
  const composite = worker.last("nativeMosaic3857").composite;
  assert.deepEqual(composite,{op:5,keyIr:compileFormula("b0",opts.env),maximize:false});
  client.dispose();
});

test("order statistic renders preserve q through canonicalization and deduplication", async () => {
  const {client, worker} = await readyClient();
  const opts = {mosaic:["https://t/a","https://t/b"],formula:"b0",env:{b0:0},
    bounds:[0,0,2,2],width:2,height:2};
  client.requestRender({...opts,composite:"median"});
  assert.deepEqual(worker.last("nativeMosaic3857").composite, {op:6});
  for (const q of [0, 0.25, 0.9, 1]) {
    const composite = {op:"percentile", q};
    assert.equal(client.requestRender({...opts, composite}).status, "submitted");
    assert.deepEqual(worker.last("nativeMosaic3857").composite, {op:7,q:Math.fround(q)});
  }
  for (const q of [NaN, -0.01, Infinity, 1.01, "0.5"]) {
    assert.throws(() => client.requestRender({...opts, composite:{op:"percentile", q}}), /Percentile q/);
  }
  client.dispose();
});

test("RGB series uses the unstyled first channel for every RGB spelling", async () => {
  const { client, worker } = await readyClient();
  const env = { b0: 0 }, red = compileFormula("b0 + 4", env), b = compileFormula("b0", env);
  for (const rgb of [{ rgb: true, formula: "b0 + 4, b0, b0" }, { rgb: ["b0 + 4", "b0", "b0"] },
    { rgbIrBytes: [red, b, b] }]) {
    client.render({ sources: ["https://t/a"], env, ...rgb });
    const pending = client.inspectSeries(1, 2, { fetch: false });
    const req = worker.last("inspectSeries");
    if (req) worker.emit({ type: "inspectedSeries", seq: req.seq, result: { samples: [] } });
    await pending;
    assert.deepEqual(req.irBytes, red);
  }
  client.dispose();
});

test("series uses the submitted expression even after caller edits", async () => {
  const { client, worker } = await readyClient();
  const rgb = ["b0 + 5", "b0", "b0"];
  client.render({ sources: ["https://t/a"], rgb, env: { b0: 0 } });
  rgb[0] = "b0 + 99";
  const pending = client.inspectSeries(0, 0);
  const req = worker.last("inspectSeries");
  worker.emit({ type: "inspectedSeries", seq: req.seq, result: { samples: [] } });
  await pending;
  assert.deepEqual(req.irBytes, compileFormula("b0 + 5", { b0: 0 }));
  client.dispose();
});

test("diskCache options validate, forward in init, and clearDiskCache awaits worker ack", async () => {
  assert.throws(() => makeClient({ diskCache: "bogus" }), RangeError);
  assert.throws(() => makeClient({ diskCacheBytes: 0 }), RangeError);
  assert.throws(() => makeClient({ diskCacheBytes: -1 }), RangeError);
  assert.throws(() => makeClient({ diskCacheBytes: 0.5 }), RangeError);
  assert.throws(() => makeClient({ diskCacheBytes: 1.5 }), RangeError);
  assert.throws(() => makeClient({ diskCacheBytes: NaN }), RangeError);

  // Invalid diskCache / diskCacheBytes in init() reject before transferring canvas or spawning worker
  {
    let spawned = 0;
    const worker = new MockWorker(null);
    const client = new RastergeistClient({
      workerFactory: (url) => { spawned++; worker.url = url; return worker; },
    });
    const canvas = new MockHtmlCanvas();
    await assert.rejects(client.init(canvas, { diskCache: "bogus" }), RangeError);
    await assert.rejects(client.init(canvas, { diskCacheBytes: 0.5 }), RangeError);
    await assert.rejects(client.init(canvas, { diskCacheBytes: 0 }), RangeError);
    assert.equal(canvas.transfers, 0, "canvas must not be transferred on invalid init diskCache options");
    assert.equal(spawned, 0, "worker must not be spawned on invalid init diskCache options");
    // Subsequent valid init() succeeds cleanly without being stranded
    const p = client.init(canvas, { diskCache: "idb", diskCacheBytes: 1024 });
    assert.equal(canvas.transfers, 1);
    assert.equal(spawned, 1);
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    assert.equal(client.ready, true);
    client.dispose();
  }

  const { client, worker } = makeClient({ diskCache: "idb", diskCacheBytes: 64 << 20 });
  const initPromise = client.init(new MockOffscreen());
  assert.equal(worker.posted[0].diskCache, "idb");
  assert.equal(worker.posted[0].diskCacheBytes, 64 << 20);
  worker.emit({ type: "ready", renderer: "webgl2" });
  await initPromise;

  const clearing = client.clearDiskCache();
  const clearMsg = worker.last("clearDiskCache");
  assert.ok(clearMsg && typeof clearMsg.seq === "number");
  worker.emit({ type: "diskCacheCleared", seq: clearMsg.seq });
  await clearing;

  const failingClear = client.clearDiskCache();
  const failClearMsg = worker.last("clearDiskCache");
  worker.emit({ type: "diskCacheCleared", seq: failClearMsg.seq, error: "IDB clearAll failed" });
  await assert.rejects(failingClear, /IDB clearAll failed/);

  // Per-source cache: "off" is preserved through normalizeMosaic.
  client.render({
    mosaic: [{ url: "https://t/a.tif", cache: "off" }, { inputs: [{ url: "https://t/b.tif" }], cache: "off" }],
    formula: "b0",
    env: { b0: 0 },
    bounds: [0, 0, 2, 2],
    width: 2,
    height: 2,
  });
  const mosaicMsg = worker.last("nativeMosaic3857");
  assert.equal(mosaicMsg.scenes[0].inputs[0].cache, "off");
  assert.equal(mosaicMsg.scenes[1].inputs[0].cache, "off");

  client.dispose();
  await assert.rejects(client.clearDiskCache(), /disposed/);
});

// ---- Sweep #5: one explicit render record, `_render = { id, phase, ... }` ----
describe("explicit render phase", () => {
  const RENDER_EVENTS = ["progress", "firstPaint", "done", "sketch", "provisionalStretch", "styled"];
  const record = (client) => {
    const seen = [];
    for (const ev of RENDER_EVENTS) client.on(ev, () => seen.push(ev));
    client.on("error", () => seen.push("error"));
    client.on("cancelled", () => seen.push("cancelled"));
    return seen;
  };
  const sketch = { valid: 4, invalid: 0, min: 0, max: 1, mean: 0.5, stddev: 0.1, p2: 0.1, p50: 0.5, p98: 0.9, bins: [1, 2, 1] };
  /** Everything a worker may still report for a render it has not seen the cancel of yet. */
  const lateBurst = (worker, viewportId) => {
    worker.emit({ type: "progress", viewportId, fragsEmitted: 1 });
    worker.emit({ type: "provisionalStretch", viewportId, p02: 0.1, p98: 0.9 });
    worker.emit({ type: "firstPaint", viewportId, firstPaintMs: 3, firstEmitMs: 1 });
    worker.emit({ type: "done", viewportId, sketch, stats: {}, elapsedMs: 5 });
  };

  test("the scattered render ids are gone: one record holds id and phase", async () => {
    const { client } = await readyClient();
    for (const gone of ["_renderSeq", "_paintClosedId", "_clearedId"]) assert.ok(!(gone in client), gone);
    assert.deepEqual(Object.keys(client._render).sort(), ["id", "mode", "painted", "phase"]);
    assert.equal(client.renderId, 0);
  });

  test("phases: queued -> live -> done, then cancelled / cleared / failed", async () => {
    const { client, worker } = makeClient();
    const p = client.init(new MockOffscreen());
    client.on("error", () => {});
    assert.equal(client.requestRender(BASE).status, "queued");
    assert.deepEqual([client._render.id, client._render.phase], [1, "queued"]);
    worker.emit({ type: "ready", renderer: "webgl2" });
    await p;
    assert.equal(client._render.phase, "live", "posted on ready");
    worker.emit({ type: "progress", viewportId: 1, fragsEmitted: 1 });
    assert.equal(client._render.phase, "live");
    worker.emit({ type: "done", viewportId: 1, stats: {} });
    assert.equal(client._render.phase, "done");
    // A worker replay of the completed render (tab shown, context restored) streams again.
    worker.emit({ type: "progress", viewportId: 1, fragsEmitted: 1 });
    assert.equal(client._render.phase, "live");
    client.cancel();
    assert.equal(client._render.phase, "cancelled");
    client.render({ ...BASE, forceReplay: true });
    assert.deepEqual([client._render.id, client._render.phase], [2, "live"]);
    client.cancel({ clear: true });
    assert.equal(client._render.phase, "cleared");
    client.render({ ...BASE, forceReplay: true });
    worker.emit({ type: "error", viewportId: 3, message: "engine failed" });
    assert.equal(client._render.phase, "failed");
    // A worker-wide error names no render and fails none.
    client.render({ ...BASE, forceReplay: true });
    worker.emit({ type: "error", message: "restyle threw" });
    assert.equal(client._render.phase, "live");
  });

  test("cancel() fences every render-scoped report, not just firstPaint", async () => {
    const { client, worker } = await readyClient();
    const seen = record(client);
    client.render(BASE);
    const id = client.renderId;
    client.cancel();
    // The worker posted all of this before it saw the cancel.
    lateBurst(worker, id);
    worker.emit({ type: "cancelled", cleared: false });
    lateBurst(worker, id);
    assert.deepEqual(seen, ["cancelled"]);
    assert.equal(client.sketch, null, "a cancelled render's sketch is never adopted");
    // Unstamped reports are attributed to the latest render: fenced too.
    worker.emit({ type: "progress", fragsEmitted: 1 });
    worker.emit({ type: "done", stats: {} });
    assert.deepEqual(seen, ["cancelled"]);
    // Its error still surfaces (and it stays cancelled).
    worker.emit({ type: "error", viewportId: id, message: "aborted fetch" });
    assert.deepEqual(seen, ["cancelled", "error"]);
    assert.equal(client._render.phase, "cancelled");
    // The next render reports normally.
    client.render({ ...BASE, forceReplay: true });
    seen.length = 0;
    lateBurst(worker, client.renderId);
    assert.deepEqual(seen, ["progress", "provisionalStretch", "firstPaint", "done", "sketch"]);
    assert.equal(client.sketch.valid, 4);
  });

  test("cancel({ clear: true }) fences the same reports and drops the sketch, even after done", async () => {
    const { client, worker } = await readyClient();
    client.render(BASE);
    const id = client.renderId;
    worker.emit({ type: "done", viewportId: id, sketch, stats: {} });
    assert.equal(client.sketch.valid, 4);
    const seen = record(client);
    client.cancel({ clear: true });
    assert.equal(client.sketch, null);
    lateBurst(worker, id);
    // A late restyle ack must not resurrect the blanked render's histogram either.
    worker.emit({ type: "nativeStyled", applied: true, viewportId: id, bins: [9, 9, 9], rows: 0, uploads: 0, gets: 0 });
    assert.deepEqual(seen, ["styled"]);
    assert.equal(client.sketch, null);
  });

  test("firstPaint on a failed render transitions it back to live and delivers once", async () => {
    const { client, worker } = await readyClient();
    const seen = record(client);
    client.render(BASE);
    const id = client.renderId;
    worker.emit({ type: "error", viewportId: id, message: "Native mosaic unavailable: budget" });
    assert.equal(client._render.phase, "failed");
    // A replay (or warm paint) arrives: firstPaint transitions phase back to live and delivers once.
    worker.emit({ type: "firstPaint", viewportId: id, firstPaintMs: 3, firstEmitMs: 1 });
    assert.equal(client._render.phase, "live");
    worker.emit({ type: "firstPaint", viewportId: id, firstPaintMs: 4, firstEmitMs: 1 });
    worker.emit({ type: "progress", viewportId: id, fragsEmitted: 2 });
    worker.emit({ type: "done", viewportId: id, sketch, stats: {} });
    assert.deepEqual(seen, ["error", "firstPaint", "progress", "done", "sketch"]);
    assert.equal(client._render.phase, "done");
  });

  test("one first paint per render, also when it follows done", async () => {
    const { client, worker } = await readyClient();
    const seen = record(client);
    client.render(BASE);
    const id = client.renderId;
    worker.emit({ type: "done", viewportId: id, stats: {} });
    worker.emit({ type: "firstPaint", viewportId: id, firstPaintMs: 3, firstEmitMs: 1 });
    worker.emit({ type: "firstPaint", viewportId: id, firstPaintMs: 9, firstEmitMs: 1 });
    assert.deepEqual(seen, ["done", "firstPaint"]);
    assert.equal(client._render.phase, "done", "a first paint does not reopen a completed render");
  });
});

describe("fallback scope", () => {
  const fallback = (worker, viewportId, scope) => {
    worker.emit({ type: "mode", mode: "patches", viewportId, ...(scope && { scope }) });
    worker.emit({ type: "fallback", reason: "budget", viewportId, ...(scope && { scope }) });
  };

  test("a per-query GPU budget miss does not latch patches for later renders", async () => {
    const { client, worker } = await readyClient();
    client.render({ ...BASE, gpuBytes: 1024 });
    fallback(worker, client.renderId, "query");
    assert.equal(client.mode, "patches", "this render runs as patches");
    assert.equal(client.lastRenderOpts.mode, "native", "re-renders are not pinned to patches");
    // The next render (a roomier budget, another view) tries native again.
    client.render({ ...BASE, bounds: [0, 0, 50, 50] });
    assert.equal(worker.count("nativeTiles3857"), 2);
    assert.equal(worker.count("viewport3857"), 0);
    assert.equal(client.mode, "native");
  });

  test("a restyle of a per-query fallback re-renders instead of posting a GPU restyle", async () => {
    const { client, worker } = await readyClient();
    client.render(BASE);
    fallback(worker, client.renderId, "query");
    client.setStyle({ vmin: 5, vmax: 9 });
    assert.equal(worker.count("nativeStyle"), 0, "patches have no GPU restyle");
    assert.equal(worker.count("nativeTiles3857"), 2);
    assert.deepEqual([worker.last("nativeTiles3857").vmin, worker.last("nativeTiles3857").vmax], [5, 9]);
  });

  test("a device-wide fallback latches patches; an unscoped one (older worker) does too", async () => {
    for (const scope of ["device", undefined]) {
      const { client, worker } = await readyClient();
      client.render(BASE);
      fallback(worker, client.renderId, scope);
      assert.equal(client.mode, "patches");
      assert.equal(client.lastRenderOpts.mode, "patches");
      client.render({ ...BASE, bounds: [0, 0, 50, 50] });
      assert.equal(worker.count("nativeTiles3857"), 1, String(scope));
      assert.equal(worker.count("viewport3857"), 1, String(scope));
      assert.equal(client.mode, "patches");
    }
  });

  test("a fallback about a superseded render changes nothing", async () => {
    const { client, worker } = await readyClient();
    client.render(BASE);
    const stale = client.renderId;
    client.render({ ...BASE, forceReplay: true });
    fallback(worker, stale, "device");
    assert.equal(client.mode, "native");
    assert.equal(client.lastRenderOpts.mode, "native");
  });
});

test("zonalStats checks capabilities, aborts, times out and ignores late results", async () => {
  const {client,worker} = makeClient();
  const init = client.init(new MockOffscreen(),{analysis:true});
  assert.equal(worker.last("init").analysis,true);
  worker.emit({type:"ready",profile:"analysis",features:["zonal-stats","contours","stencils"],capabilities:{zonalStats:true,contours:true,stencils:true}});
  await init;
  const opts = {inputs:[{url:"a"}],geometry:{type:"Polygon",coordinates:[[[0,0],[1,0],[1,1],[0,0]]]}};
  await assert.rejects(client.zonalStats({...opts,geometry:{type:"Polygon",coordinates:[]}}),/polygon/i);
  for (const coordinates of [Array(4097).fill(opts.geometry.coordinates[0]), [Array(65537).fill([0,0])]]) {
    await assert.rejects(client.zonalStats({...opts,geometry:{type:"Polygon",coordinates}}), /polygon ring size/i);
  }
  assert.equal(worker.count("analysis"),0);
  await assert.rejects(client.zonalStats({...opts,quantiles:[NaN]}),/quantile/i);
  const controller = new AbortController();
  const p = client.zonalStats({...opts,signal:controller.signal});
  const {seq,crs,ifd,weighting,irBytes} = worker.last("analysis");
  assert.deepEqual([crs,ifd,weighting,irBytes],[1,0,0,compileFormula("b0",{b0:0})]);
  controller.abort();
  await assert.rejects(p,{name:"AbortError"});
  assert.equal(worker.last("cancelAnalysis").seq,seq);
  worker.emit({type:"analysisResult",seq,result:{}});
  await assert.rejects(client.zonalStats({...opts,timeoutMs:5}),/timed out/);
  const pending = client.zonalStats(opts);
  client.dispose();
  await assert.rejects(pending,/disposed/);
  const disabled = await readyClient();
  await assert.rejects(disabled.client.zonalStats(opts),/WASM lacks zonal-stats/);
  assert.equal(disabled.client.supportsContours, false);
  for (const name of ["contours", "isobands", "polygonize"]) {
    await assert.rejects(disabled.client[name](opts), /WASM lacks contours/);
  }
  assert.equal(disabled.worker.count("analysis"),0);
  disabled.client.dispose();
});

describe("aggregate mosaic binding limit (#271)", () => {
  const scene = (n) => ({ inputs: Array.from({ length: n }, (_, b) => ({ url: "https://example.com/a.tif", band: b })) });
  const over = (n, w) => Array.from({ length: n }, () => scene(w));
  const MOSAIC = { formula: "b0", env: { b0: 0 }, bounds: [0, 0, 100, 100], width: 10, height: 10, vmin: 0, vmax: 1 };

  test("render/requestRender throw synchronously without posting or retiring the active view", async () => {
    const { client, worker } = await readyClient();
    assert.equal(client.requestRender(BASE).status, "submitted");
    const posted = worker.posted.length;
    for (const mosaic of [over(513, 8), over(257, 16)]) {
      assert.throws(() => client.requestRender({ ...MOSAIC, mosaic }), /Too many mosaic inputs/);
      assert.throws(() => client.render({ ...MOSAIC, mosaic }), /Too many mosaic inputs/);
    }
    assert.equal(worker.posted.length, posted);
    assert.equal(client.requestRender(BASE).status, "deduped", "the active view is untouched");
  });

  test("scheduleRender resolves an error result and inspectSeries rejects", async () => {
    const { client, worker } = await readyClient();
    const result = await client.scheduleRender({ ...MOSAIC, mosaic: over(513, 8) }, 0);
    assert.equal(result.status, "error");
    assert.match(String(result.error?.message ?? result.error), /Too many mosaic inputs/);
    const posted = worker.posted.length;
    await assert.rejects(client.inspectSeries(1, 2, { scenes: over(257, 16) }), /Too many mosaic inputs/);
    assert.equal(worker.posted.length, posted);
  });
});

// ---------------------------------------------------------------------------------------------
// Access scopes and share-link redaction (#264)
// ---------------------------------------------------------------------------------------------

describe("RequestContext binding", () => {
  test("routes reach the worker; closing mid-flight fences replies, waiters, dedup and the worker tree", async () => {
    const { createRequestContext, RequestContextClosedError } = await import("../rastergeist.js");
    const requests = createRequestContext({ routes: [
      { id: "tenant", match: "https://private.example/", cachePartition: "acct-1" },
      { id: "open", match: /^https:\/\/open\.example\//, access: "public" },
    ] });
    const { client, worker } = await readyClient({ requests });
    assert.equal(client.requests, requests);
    const init = worker.last("init");
    assert.equal(init.scope.scopeId, requests.scopeId);
    assert.deepEqual(init.scope.routes.map((r) => [r.id, r.access, r.cachePartition]),
      [["tenant", "protected", "acct-1"], ["open", "public", null]]);
    assert.doesNotThrow(() => structuredClone(init.scope), "the scope is structured-clonable");

    const events = [];
    client.on("done", (m) => events.push(m));
    client.render({ ...BASE, sources: ["https://private.example/a.tif"] });
    const { viewportId } = worker.last("nativeTiles3857") ?? worker.posted.at(-1);
    const probe = client.probe(["https://private.example/a.tif"]);
    const scheduled = client.scheduleRender({ ...BASE, vmax: 2 });
    await requests.close();
    assert.equal(worker.last("closeScope")?.scopeId, requests.scopeId, "the worker tree is fenced first");
    assert.ok(worker.terminated, "the worker tree is retired");
    assert.ok(client.disposed);
    await assert.rejects(probe, RequestContextClosedError);
    assert.equal((await scheduled).status, "disposed");
    // A late reply from the retired worker paints nothing and satisfies no waiter.
    worker.emit({ type: "done", viewportId, qid: 1 });
    assert.equal(events.length, 0);
    const posted = worker.posted.length;
    assert.ok(!client.render(BASE));
    assert.equal(worker.posted.length, posted, "no new work after close");
    // A client bound to a scope that closes before init never starts a worker.
    const early = createRequestContext();
    const { client: later, worker: unused } = makeClient({ requests: early });
    await early.close();
    await assert.rejects(later.init(new MockOffscreen()), RequestContextClosedError);
    assert.equal(unused.posted.length, 0);
    assert.throws(() => new RastergeistClient({ requests }), RequestContextClosedError);
    assert.throws(() => new RastergeistClient({ requests: {} }), TypeError);
  });

  test("reentrant close() shares one promise, bumps generation once, and waits for teardown", async () => {
    const { createRequestContext } = await import("../rastergeist.js");
    const ctx = createRequestContext();
    const gen0 = ctx.wire().generation;
    let reentrant;
    let releaseTeardown;
    let teardownDone = false;
    ctx.signal.addEventListener("abort", () => { reentrant = ctx.close(); });
    ctx.onClose(() => new Promise((resolve) => {
      releaseTeardown = () => { teardownDone = true; resolve(); };
    }));
    const outer = ctx.close();
    assert.equal(reentrant, outer, "reentrant call returns the same promise");
    assert.equal(ctx.close(), outer);
    assert.equal(ctx.wire().generation, gen0 + 1, "generation increments once");
    let settled = false;
    outer.then(() => { settled = true; });
    await new Promise((r) => setTimeout(r, 5));
    assert.equal(settled, false, "close() waits for async teardown");
    releaseTeardown();
    await outer;
    assert.ok(teardownDone);
  });

  test("init transfers a broker port: hooks run on this thread, keyed by worker incarnation, closed on dispose", async () => {
    const { createRequestContext } = await import("../rastergeist.js");
    const signed = [];
    const requests = createRequestContext({ routes: [{ id: "tenant", origin: "https://private.example", kinds: ["raster"],
      transformRequest: (r) => { signed.push(r.range); return { url: `${r.url}?sig=${r.range.replace(/\W/g, "")}` }; } }] });
    const { client, worker } = await readyClient({ requests });
    const init = worker.last("init");
    assert.ok(init.requestPort instanceof MessagePort);
    assert.equal(init.workerGen, 1);
    assert.ok(worker.transfers[0].includes(init.requestPort), "the port is transferred, not cloned");
    assert.doesNotThrow(() => structuredClone(init.scope), "no hook function crosses to the worker");
    assert.equal(init.scope.routes[0].hooked, true);
    const port = init.requestPort;
    const replies = [];
    port.onmessage = ({ data }) => replies.push(data);
    const ask = (workerGen, requestId) => port.postMessage({ type: "prepare", routeId: "tenant",
      key: { scopeId: requests.scopeId, workerGen, requestId, fetchId: "9", attempt: 0 },
      request: { kind: "raster", url: "https://private.example/a.tif", method: "GET", mode: "range", range: "bytes=0-9" } });
    ask(1, 1);
    ask(2, 2); // another worker incarnation: ignored
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.deepEqual(replies.map((m) => [m.type, m.requestId, m.prepared?.url]), [["prepared", 1, "https://private.example/a.tif?sig=bytes09"]]);
    assert.deepEqual(signed, ["bytes=0-9"]);
    client.dispose();
    ask(1, 3);
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(replies.length, 1, "a disposed client's broker answers nothing");
    port.close();
  });

  test("header packs installed through a scoped client carry its scope id", async () => {
    const { createRequestContext } = await import("../rastergeist.js");
    const requests = createRequestContext();
    const { client, worker } = await readyClient({ requests });
    client.installHeaderPack(new Uint8Array(8));
    assert.equal(worker.last("installHeaderPack").scopeId, requests.scopeId);
  });

  test("a header pack read under scope A never installs through scope B's client", async () => {
    const { createRequestContext } = await import("../rastergeist.js");
    const { RastergeistLayer } = await import("../maplibre/rastergeist-layer.js");
    const scopeA = createRequestContext();
    const scopeB = createRequestContext();
    const { client, worker } = await readyClient({ requests: scopeB });
    // HeaderPackClient({ requests: scopeA, install: client.installHeaderPack.bind(client) })
    // passes scope A as the third argument.
    const install = client.installHeaderPack.bind(client);
    const before = worker.posted.filter((m) => m.type === "installHeaderPack").length;
    assert.throws(() => install(new Uint8Array(8), "verified", { scopeId: scopeA.scopeId }), /another access scope/);
    assert.throws(() => install(new Uint8Array(8), "verified", { scopeId: undefined }), /another access scope/);
    assert.equal(worker.posted.filter((m) => m.type === "installHeaderPack").length, before, "nothing posted");
    install(new Uint8Array(8), "verified", { scopeId: scopeB.scopeId });
    assert.equal(worker.last("installHeaderPack").scopeId, scopeB.scopeId);
    // The MapLibre layer frontend applies the same check.
    const posted = [];
    const layer = { _requests: scopeB, _post: (m) => posted.push(m) };
    assert.throws(() => RastergeistLayer.prototype.installHeaderPack.call(layer, new Uint8Array(8), "verified", { scopeId: scopeA.scopeId }), /another access scope/);
    assert.equal(posted.length, 0);
    RastergeistLayer.prototype.installHeaderPack.call(layer, new Uint8Array(8), "verified", { scopeId: scopeB.scopeId });
    assert.equal(posted[0].scopeId, scopeB.scopeId);
  });
});

describe("share-link redaction", () => {
  const SENTINEL = "SENTINELshare264";
  test("signed and protected URLs never serialize; ordinary query parameters survive", async () => {
    const { createRequestContext, isUnshareableUrl, redactUrl } = await import("../rastergeist.js");
    const requests = createRequestContext({ routes: [{ id: "tenant", match: "https://private.example/" }] });
    const cog = [
      "https://open.example/a.tif?tile=3&style=dark",
      `https://bucket.s3.amazonaws.com/b.tif?X-Amz-Signature=${SENTINEL}&X-Amz-Credential=c`,
      `https://acct.blob.core.windows.net/c/d.tif?sv=2024&sig=${SENTINEL}`,
      `https://user:${SENTINEL}@open.example/e.tif`,
      "https://private.example/f.tif?versionId=7",
    ];
    const hash = formatHashState({ scene: `https://bucket.example/x.json?token=${SENTINEL}`, cog }, { requests });
    assert.ok(!hash.includes(SENTINEL), hash);
    assert.ok(!hash.includes("private.example"), hash);
    const parsed = parseHashState(hash);
    assert.deepEqual(parsed.cog, ["https://open.example/a.tif?tile=3&style=dark"]);
    assert.equal(parsed.scene, null);
    // Without a context only URL-borne credentials are dropped.
    assert.deepEqual(parseHashState(formatHashState({ cog })).cog,
      ["https://open.example/a.tif?tile=3&style=dark", "https://private.example/f.tif?versionId=7"]);
    assert.equal(isUnshareableUrl(cog[1]), true);
    assert.equal(isUnshareableUrl(cog[4], requests), true);
    assert.equal(redactUrl(`https://u:p@h.example/p/q.tif?sig=${SENTINEL}#f`), "https://h.example/p/q.tif");
  });

  test("signed relative and protocol-relative scene URLs never serialize", async () => {
    const { createRequestContext } = await import("../rastergeist.js");
    for (const scene of [`/data/a.tif?sig=${SENTINEL}`, `//test.invalid/data/a.tif?sig=${SENTINEL}`, `data/a.tif?X-Amz-Signature=${SENTINEL}`]) {
      const hash = formatHashState({ scene, mode: "patches" });
      assert.ok(!hash.includes(SENTINEL), hash);
      assert.equal(parseHashState(hash).scene, null);
    }
    const requests = createRequestContext({ routes: [{ id: "p", match: "https://test.invalid/" }] });
    assert.equal(parseHashState(formatHashState({ scene: "//test.invalid/data/a.tif" }, { requests })).scene, null,
      "protocol-relative references resolve before route protection");
    assert.equal(parseHashState(formatHashState({ scene: "s2-sf" })).scene, "s2-sf");
    assert.equal(parseHashState(formatHashState({ scene: "/data/a.tif?v=2" })).scene, "/data/a.tif?v=2");
  });
});

describe("createRequestContext", () => {
  test("routes validate, classify URLs and keep secrets out of partitions and logical identity", async () => {
    const { createRequestContext, RequestContextClosedError } = await import("../rastergeist.js");
    for (const routes of [[{ id: "", match: "https://a.example/" }], [{ id: "signed", match: "https://a.example/" }],
      [{ id: "a", match: "https://a.example/?sig=x" }], [{ id: "a", match: () => true }],
      [{ id: "a", match: "https://a.example/", access: "public", cachePartition: "p" }],
      [{ id: "a", match: "https://a.example/", cachePartition: "Bearer abc=" }],
      [{ id: "a", match: "https://a.example/" }, { id: "a", match: "https://b.example/" }]]) {
      assert.throws(() => createRequestContext({ routes }), TypeError, JSON.stringify(routes, (_, v) => typeof v === "function" ? "fn" : v));
    }
    const ctx = createRequestContext({ routes: [
      { id: "tenant", match: "https://private.example/", cachePartition: "acct-1" },
      { id: "open", match: "https://open.example/", access: "public" },
    ] });
    const managed = ctx.resolve("https://private.example/k.tif?X-Amz-Signature=s&versionId=4#f");
    assert.deepEqual({ ...managed, scopeId: undefined, generation: undefined }, { scopeId: undefined, generation: undefined,
      routeId: "tenant", access: "protected", partition: "acct-1", logicalUrl: "https://private.example/k.tif?versionId=4", managed: true });
    assert.equal(ctx.resolve("https://open.example/a.tif?tile=1").access, "public");
    assert.deepEqual(ctx.resolve("https://open.example/a.tif?sig=raw"), { scopeId: ctx.scopeId, generation: 1,
      routeId: "open", access: "protected", partition: null, logicalUrl: "https://open.example/a.tif", managed: false });
    assert.equal(ctx.resolve("https://elsewhere.example/a.tif?token=t").routeId, "signed");
    assert.equal(ctx.resolve("https://elsewhere.example/a.tif").access, "public");
    assert.notEqual(createRequestContext().scopeId, ctx.scopeId);
    const slow = new Promise((resolve) => setTimeout(resolve, 5, "late"));
    const guarded = ctx.guard(slow);
    const closing = ctx.close();
    assert.equal(ctx.close(), closing, "close() is idempotent");
    await assert.rejects(guarded, RequestContextClosedError);
    assert.ok(ctx.signal.aborted && ctx.closed && ctx.generation === 2);
    assert.throws(() => ctx.resolve("https://open.example/a.tif"), RequestContextClosedError);
    await closing;
  });
});
