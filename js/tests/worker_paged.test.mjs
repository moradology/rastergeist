// The built worker and its WASM engine with `pagedNative` (issue #68 PR 2), on the worker tests'
// mock GL: single views arrive as Manifest v4, live in the page pool and draw once per frame;
// Rust's residency ledger and the worker's GL ledger agree to the byte through pans, hidden-page
// trims, context losses and a failed pool allocation; a worker that opts out is untouched.
// Run: node --test js/tests/worker_paged.test.mjs   (after scripts/build-pages.sh)
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { gpu } from "./gl_mock.mjs";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const haveDist = existsSync(workerUrl) && existsSync(new URL("../wasm/rg_wasm.wasm", workerUrl));
const skip = !haveDist && "run scripts/build-pages.sh first";

// seam_3857.tif: 64 x 64 texels in 32 x 32 tiles with a 2x overview, top-left corner (1000, 2000).
const query = (compileFormula, edits = {}) => ({ type: "nativeTiles3857", sources: ["https://test.invalid/seam.tif"],
  irBytes: compileFormula("b0", { b0: 0 }), bounds: [1000, 1936, 1064, 2000], width: 192, height: 192, dpr: 1,
  arenaBytes: 1 << 24, bandRows: 4, vmin: 0, vmax: 255, rampKind: 0, resample: 1, mesh: false, ...edits });

// `contextOnce`: the canvas hands out its context once and then throws, as Firefox does.
async function worker(t, { pagedNative, fault = {}, testHooks = true, contextOnce = false } = {}) {
  const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", workerUrl));
  const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
  const g = gpu(fault), events = [], frames = new Map();
  let serial = 0;
  const scope = { location: workerUrl, postMessage: (e) => events.push(structuredClone(e)) };
  const canvas = new EventTarget();
  // The drawing buffer is GPU memory too: count it like the browser would.
  let w = 1, h = 1, drawable = 0;
  const resized = () => {
    g.bytes += 8 * w * h - drawable;
    drawable = 8 * w * h;
    g.peak = Math.max(g.peak, g.bytes);
  };
  Object.defineProperties(canvas, {
    width: { get: () => w, set: (n) => { w = n; resized(); } },
    height: { get: () => h, set: (n) => { h = n; resized(); } },
  });
  let contexts = 0;
  canvas.getContext = () => {
    if (contextOnce && contexts++) throw new DOMException("Cannot update created context", "InvalidStateError");
    return g.gl;
  };
  const saved = {};
  for (const [key, value] of Object.entries({ self: scope,
    requestAnimationFrame(fn) { frames.set(++serial, fn); return serial; },
    cancelAnimationFrame(id) { frames.delete(id); } })) {
    saved[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { value, configurable: true });
  }
  const lose = () => {
    g.bytes -= drawable;
    drawable = 0;
    canvas.dispatchEvent(new Event("webglcontextlost", { cancelable: true }));
  };
  t.after(() => {
    lose();
    for (const [key, d] of Object.entries(saved)) {
      if (d) Object.defineProperty(globalThis, key, d);
      else delete globalThis[key];
    }
  });
  t.mock.method(performance, "now", () => g.now);
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (!options?.headers?.Range) return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    const [, a, b] = options.headers.Range.match(/bytes=(\d+)-(\d+)/);
    const start = +a, end = Math.min(+b + 1, tiff.length);
    return new Response(tiff.subarray(start, end), { status: 206,
      headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` } });
  });
  await import(workerUrl.href + "?paged=" + encodeURIComponent(t.name));
  const send = (msg) => scope.onmessage({ data: msg });
  const frame = () => {
    const copy = [...frames.values()];
    frames.clear();
    g.now += 16;
    for (const fn of copy) fn(g.now);
  };
  const count = (type) => events.filter((e) => e.type === type).length;
  const errors = () => events.filter((e) => e.type === "error" || e.type === "renderError");
  const until = async (predicate, { failing = false } = {}) => {
    for (let i = 0; i < 500 && !predicate(); i++) { await flush(); frame(); }
    assert.ok(predicate(), JSON.stringify(events.slice(-3)));
    if (!failing) assert.deepEqual(errors(), []);
  };
  // Run a query to its `done`.
  const render = async (q) => {
    const done = count("done");
    await send(q);
    await until(() => count("done") > done);
    return events.findLast((e) => e.type === "done");
  };
  const counters = async () => {
    await send({ type: "readPixels" });
    return events.at(-1).counters;
  };
  const init = { type: "init", canvas, deviceProfile: {}, testHooks };
  if (pagedNative !== undefined) init.pagedNative = pagedNative;
  await send(init);
  const textures = () => [...g.live].filter((o) => o.kind === "Texture");
  return { g, events, send, frame, count, errors, until, render, counters, lose, textures,
    ready: events.find((e) => e.type === "ready"),
    restore: () => canvas.dispatchEvent(new Event("webglcontextrestored")) };
}

// Host and ledger agree: every byte Rust believes this context holds is one the GL ledger counted
// (and the mock context actually allocated), and both sides count the same resident pages.
function assertParity(h, p, what) {
  assert.equal(p.pagedLedger.gpuBytes, p.gpuBytes - p.panCacheBytes, `${what}: the residency ledger's bytes equal the GL ledger's excluding evictable pan cache`);
  assert.equal(p.gpuBytes, h.g.bytes, `${what}: the GL ledger counts exactly what the context holds`);
  assert.equal(p.paged.divergences, 0, `${what}: no command named something the host does not hold`);
  assert.equal(p.paged.pool?.used ?? 0, p.pagedLedger.resident, `${what}: resident pages`);
  assert.equal(p.pagedLedger.overflows, 0, what);
}

test("production worker streams typed strips without querying unpack state", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t, { testHooks: false });
  const gl = h.g.gl, get = gl.getParameter;
  gl.getParameter = key => {
    if ([gl.UNPACK_ALIGNMENT, gl.UNPACK_ROW_LENGTH, gl.PIXEL_UNPACK_BUFFER_BINDING].includes(key)) {
      throw Error("unexpected unpack query");
    }
    return get(key);
  };
  const done = await h.render(query(compileFormula));
  assert.ok(done.proof.strips > 1);
  assert.equal(get(gl.UNPACK_ALIGNMENT), 1);
  assert.equal(get(gl.UNPACK_ROW_LENGTH), 0);
  assert.equal(get(gl.PIXEL_UNPACK_BUFFER_BINDING), null);
});

for (const state of ["UNPACK_ALIGNMENT", "UNPACK_ROW_LENGTH", "PIXEL_UNPACK_BUFFER"]) {
  test("debug worker detects leaked " + state + " before a strip upload", { skip }, async t => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t);
    const gl = h.g.gl;
    const post = self.postMessage;
    self.postMessage = message => {
      post(message);
      if (message.type !== "nativeView") return;
      if (state === "PIXEL_UNPACK_BUFFER") gl.bindBuffer(gl[state], gl.createBuffer());
      else gl.pixelStorei(gl[state], 8);
    };
    await h.send(query(compileFormula));
    await h.until(() => h.errors().length, { failing: true });
    assert.match(h.errors()[0].message, /lost private unpack state/);
    assert.equal(h.count("done"), 0);
  });
}

test("loss during the debug unpack check defers to context restoration", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const fault = {}, h = await worker(t, { fault });
  const gl = h.g.gl, get = gl.getParameter;
  gl.getParameter = key => {
    if (key !== gl.UNPACK_ALIGNMENT) return get(key);
    fault.lost = true;
    return null;
  };
  await h.send(query(compileFormula));
  await h.until(() => fault.lost);
  assert.equal(h.count("done"), 0);
  h.lose();
  gl.getParameter = get;
  fault.lost = false;
  h.restore();
  await h.until(() => h.count("done"));
  assertParity(h, await h.counters(), "restored after unpack check");
});

test("a paged worker streams a single view into the pool, draws it once per frame and stays in byte lockstep",
  { skip }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t, { pagedNative: { pageSize: 16 } });
    assert.equal(h.ready.capabilities.pagedNative, true);
    const q = query(compileFormula);
    const done = await h.render(q);
    const p = await h.counters();
    assertParity(h, p, "cold view");
    assert.ok(done.headerGets > 0 && done.headerGets <= done.httpGets);
    assert.equal(p.paged.mappedBytes, p.pagedLedger.mapped * 16 * 16 * 4);
    assert.equal(p.paged.residentBytes, p.pagedLedger.resident * 16 * 16 * 4);
    assert.equal(p.resident, 0, "no per-tile texture");
    assert.deepEqual(p.paged.pool, { pageSize: 16, atlas: 1, layers: 20, slots: 20, used: 20, parked: 0, rgba: false });
    assert.deepEqual([p.pagedLedger.mapped, p.pagedLedger.complete, p.pagedLedger.streaming, p.pagedLedger.truncated], [20, 20, 0, 0]);
    assert.equal(p.pagedLedger.poolBytes, 20 * 16 * 16 * 4);
    assert.ok(done.proof.strips >= 5, "four fine tiles and the root");
    assert.equal(p.lookupBytes, 4 * 24 + 4 * 32 + 6 * 2, "the scene mesh is the only CPU copy: no texel mirror");
    // The pool, the page table, the LUT and the pan cache ring: four textures, whatever the tiles.
    assert.deepEqual(h.textures().map((o) => o.depth ?? 1).sort((a, b) => a - b), [1, 1, 1, 20]);

    // A repaint of the settled view is one instanced draw (or none: the pan cache re-presents).
    const frameDraws = async (message) => {
      const before = h.g.draws;
      await h.send(message);
      h.frame();
      return h.g.draws - before;
    };
    assert.equal(await frameDraws({ type: "camera", bounds: q.bounds }), 1, "a re-sent camera repaints: one draw");
    // Pans shift the ring and shade only the exposed strips: still at most one draw per piece.
    const blits = (await h.counters()).panBlits;
    let most = 0;
    for (let i = 1; i <= 8; i++) {
      const dx = i / 3;
      most = Math.max(most, await frameDraws({ type: "camera", bounds: [q.bounds[0] + dx, q.bounds[1], q.bounds[2] + dx, q.bounds[3]] }));
    }
    const panned = await h.counters();
    assert.ok(panned.panBlits > blits, "the pan cache serves a paged view");
    assert.ok(most <= 2, `a pan frame shades its edge strip with at most two draws (${most})`);
    assertParity(h, panned, "after pans");

    // A warm resubmission streams nothing: every page is resident and complete.
    const uploads = h.g.segments;
    const warm = await h.render({ ...q, bounds: [1000.25, 1936, 1064.25, 2000] });
    assert.equal(h.g.segments, uploads, "no strip segment was uploaded again");
    assert.equal(warm.fragsEmitted, 0);
    assertParity(h, await h.counters(), "warm view");

    // Zoom in: the same pool serves the new view (its pages are already there).
    await h.render({ ...q, bounds: [1016, 1952, 1048, 1984] });
    const zoomed = await h.counters();
    assertParity(h, zoomed, "zoomed view");
    assert.equal(zoomed.paged.pools, 1, "the pool was created once");
    t.diagnostic(`paged worker: ${zoomed.paged.manifests} manifests, ${zoomed.paged.commands} commands, ` +
      `${zoomed.paged.maps} maps, ${zoomed.paged.stripSegments} segments, page table ${zoomed.paged.pageTable.bytes} B, ` +
      `${zoomed.paged.ptFlushBytes} B flushed in ${zoomed.paged.ptFlushes} flushes`);
  });

test("changing the sampler replans its mip demand while a range edit only redraws", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  await h.render(query(compileFormula, { width: 36, height: 36, resample: 0 }));
  const manifests = () => h.count("nativeView");
  assert.equal(manifests(), 1);
  await h.send({ type: "nativeStyle", style: { vmin: 2 } });
  assert.equal(manifests(), 1);
  await h.send({ type: "nativeStyle", style: { resample: 1 } });
  await h.until(() => h.count("done") === 2);
  assert.equal(manifests(), 2);
  const proof = await h.counters();
  assert.equal(proof.paged.pools, 1);
  assertParity(h, proof, "after changing the sampler");
});

test("hidden pages, context losses and replacement engines all restart the pool from POOL, in lockstep",
  { skip }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t);
    const q = query(compileFormula);
    await h.render(q);
    const first = await h.counters();
    assertParity(h, first, "first view");
    // 32-texel tiles: the ledger chooses 128-texel pages by itself.
    assert.equal(first.paged.pool.pageSize, 128);

    // A hidden page drops everything on both sides; showing it again streams from POOL.
    await h.send({ type: "visibility", hidden: true });
    assert.equal(h.textures().filter((o) => o.depth).length, 0, "the pool is released with the tiles");
    let done = h.count("done");
    await h.send({ type: "visibility", hidden: false });
    await h.until(() => h.count("done") > done);
    const shown = await h.counters();
    assertParity(h, shown, "after the hidden-page trim");
    assert.equal(shown.paged.pools, 2);

    for (let cycle = 1; cycle <= 3; cycle++) {
      done = h.count("done");
      h.lose();
      assert.equal(h.g.live.size, 0, "context loss leaks nothing, pool included");
      assert.equal(h.g.bytes, 0);
      h.restore();
      await h.until(() => h.count("done") > done);
      const p = await h.counters();
      assertParity(h, p, `restore ${cycle}`);
      assert.equal(p.paged.pools, 1, "the new renderer's first manifest carried POOL");
      assert.equal(p.paged.pool.used, 2);
    }

    // A replacement engine starts with an empty ledger and a fresh sequence.
    await h.render({ ...q, replaceEngine: true });
    assertParity(h, await h.counters(), "replacement engine");
  });

test("a pool the GPU refuses fails the run, empties both sides, and the next view recovers",
  { skip }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t, { pagedNative: { pageSize: 16 } });
    const q = query(compileFormula);
    h.g.failPool = true;
    await h.send(q);
    await h.until(() => h.errors().length > 0, { failing: true });
    assert.match(h.errors()[0].message, /page pool/);
    assert.equal(h.textures().filter((o) => o.depth).length, 0, "nothing of the failed pool survives");
    h.g.failPool = false;
    h.events.length = 0;
    await h.render(q);
    const p = await h.counters();
    assertParity(h, p, "after the failed allocation");
    assert.equal(p.paged.pool.used, 20);
  });

test("a worker that opts out renders screen patches without allocating a page pool", { skip }, async (t) => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t, { pagedNative: false });
  assert.equal(h.ready.capabilities.pagedNative, false, "nobody asked for the pool: it is not even probed");
  const done = await h.render(query(compileFormula));
  assert.ok(h.events.some(e => e.type === "mode" && e.mode === "patches"));
  assert.ok(done.proof.warpPx > 0, "the fallback evaluated data");
  assert.ok(!h.events.some(e => e.type === "nativeView"));
  assert.equal(h.textures().filter((o) => o.depth).length, 0);
  assert.equal(h.g.calls.texStorage3D ?? 0, 0, "no array texture was ever created");
  assert.equal(h.g.segments, 0);
});

// Issue #60: `firstEmitMs` is the engine's first emit, which precedes any draw and may be rows the
// camera does not show. `firstPaintMs` is the first presented frame holding visible rows.
test("firstPaintMs waits for the frame that shows the first visible rows; firstEmitMs stays the worker's first emit",
  { skip }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t, { pagedNative: { pageSize: 16 } });
    h.g.uploadCost = 2; // every strip upload spends the paced frame budget: one strip per frame
    const paced = { slowMo: "paced", coldReload: true, paceWatchdogMs: 60_000 };
    const run = async (edits) => {
      const from = h.events.length;
      const done = await h.render(query(compileFormula, { ...paced, ...edits }));
      h.frame(); // the settled frame: a first paint that follows `done` has arrived by now
      const events = h.events.slice(from).filter((e) => e.viewportId === edits.viewportId);
      return { done, events, paints: events.filter((e) => e.type === "firstPaint"),
        progress: events.filter((e) => e.type === "progress") };
    };

    // The camera shows the raster's bottom 8 rows; every tile streams from its top row.
    const low = await run({ bounds: [1000, 1936, 1064, 1944], width: 192, height: 24, viewportId: 1 });
    t.diagnostic(`bottom rows: firstEmit ${low.done.firstEmitMs} ms, firstPaint ${low.paints[0]?.firstPaintMs} ms, done ${low.done.elapsedMs} ms`);
    assert.equal(low.paints.length, 1, "one firstPaint per render");
    const [paint] = low.paints;
    assert.equal(paint.firstEmitMs, low.done.firstEmitMs);
    const hidden = low.progress.filter((e) => e.firstEmitMs !== null && e.firstPaintMs === null);
    assert.ok(hidden.length >= 2, `strips above the viewport were emitted, uploaded and drawn first (${hidden.length})`);
    assert.ok(paint.firstPaintMs >= paint.firstEmitMs + 2 * 16,
      `whole frames of off-screen rows precede the first paint: ${paint.firstEmitMs} -> ${paint.firstPaintMs}`);
    assert.ok(paint.firstPaintMs <= low.done.elapsedMs + 16);
    assert.ok(low.done.firstPaintMs === null || low.done.firstPaintMs === paint.firstPaintMs);

    // The whole raster in view: the first uploaded strip is visible, so its frame is the paint.
    const full = await run({ viewportId: 2 });
    assert.equal(full.paints.length, 1);
    assert.ok(full.paints[0].firstPaintMs - full.paints[0].firstEmitMs <= 16 + 2,
      `the frame after the first emit: ${full.paints[0].firstEmitMs} -> ${full.paints[0].firstPaintMs}`);
    assert.ok(full.progress.filter((e) => e.firstEmitMs !== null && e.firstPaintMs === null).length <= 1);

    // A warm view uploads nothing: nothing new was painted, and nothing claims a first paint.
    const warm = await run({ viewportId: 3, coldReload: false, slowMo: "paced" });
    assert.deepEqual([warm.done.fragsEmitted, warm.done.firstEmitMs, warm.done.firstPaintMs, warm.paints.length], [0, null, null, 0]);
  });

// Run a paced render (one strip per frame) up to its first uploaded strip, presenting no frame.
async function firstUpload(h, q) {
  await h.send(q);
  const uploaded = () => h.events.some((e) => e.type === "progress" && e.viewportId === q.viewportId && e.firstEmitMs !== null);
  for (let i = 0; i < 500 && !uploaded(); i++) await flush();
  assert.ok(uploaded(), "the first strip was uploaded");
  assert.deepEqual(h.errors(), []);
}
const paintsOf = (h, viewportId) => h.events.filter((e) => e.type === "firstPaint" && e.viewportId === viewportId);

test("a cancelled or superseded render never reports a first paint; one that completes before its frame still does",
  { skip }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t, { pagedNative: { pageSize: 16 } });
    h.g.uploadCost = 2;
    const paced = { slowMo: "paced", coldReload: true, paceWatchdogMs: 60_000 };

    // Cancelled between its first upload and the frame that would have shown it.
    await firstUpload(h, query(compileFormula, { ...paced, viewportId: 1 }));
    await h.send({ type: "cancel" });
    for (let i = 0; i < 5; i++) { await flush(); h.frame(); }
    assert.equal(h.count("cancelled"), 1);
    assert.deepEqual(paintsOf(h, 1), [], "nothing follows `cancelled`");

    // Superseded between its first upload and its frame: only the replacement paints.
    await firstUpload(h, query(compileFormula, { ...paced, viewportId: 2 }));
    await h.render(query(compileFormula, { ...paced, viewportId: 3 }));
    h.frame();
    assert.deepEqual(paintsOf(h, 2), []);
    assert.equal(paintsOf(h, 3).length, 1);

    // Cancelled with a cleared display.
    await firstUpload(h, query(compileFormula, { ...paced, viewportId: 4 }));
    await h.send({ type: "cancel", clear: true });
    for (let i = 0; i < 5; i++) { await flush(); h.frame(); }
    assert.deepEqual(paintsOf(h, 4), [], "a cleared display paints nothing of the cancelled run");

    // Unpaced, the whole render completes in the turn of its first upload: `done` carries no
    // first paint yet and the frame that follows reports it.
    h.g.uploadCost = 0;
    const q = query(compileFormula, { coldReload: true, viewportId: 5 });
    await h.send(q);
    for (let i = 0; i < 500 && !h.events.some((e) => e.type === "done" && e.viewportId === 5); i++) await flush();
    const done = h.events.find((e) => e.type === "done" && e.viewportId === 5);
    assert.ok(done, "completed without a frame");
    assert.deepEqual([done.firstPaintMs, paintsOf(h, 5).length], [null, 0]);
    h.frame();
    assert.equal(paintsOf(h, 5).length, 1, "the post-done frame is the first paint");
    h.frame();
    assert.equal(paintsOf(h, 5).length, 1, "reported once");
    // Cancelling a completed render that never painted closes it too.
    await h.send(query(compileFormula, { coldReload: true, viewportId: 6 }));
    for (let i = 0; i < 500 && !h.events.some((e) => e.type === "done" && e.viewportId === 6); i++) await flush();
    await h.send({ type: "cancel" });
    for (let i = 0; i < 3; i++) { await flush(); h.frame(); }
    assert.deepEqual(paintsOf(h, 6), []);
  });

test("rows uploaded while the camera looked away count when it returns, without a new query", { skip }, async (t) => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t, { pagedNative: { pageSize: 16 } });
  h.g.uploadCost = 2;
  const q = query(compileFormula, { slowMo: "paced", coldReload: true, paceWatchdogMs: 60_000, viewportId: 1 });
  await firstUpload(h, q);
  // The camera leaves before the frame that would have shown the first strip, and stays away
  // while every other strip is uploaded and drawn.
  await h.send({ type: "camera", bounds: [5000, 1936, 5064, 2000] });
  await h.until(() => h.count("done") > 0);
  for (let i = 0; i < 3; i++) h.frame();
  const done = h.events.find((e) => e.type === "done");
  assert.ok(done.fragsEmitted > 2);
  assert.deepEqual([done.firstPaintMs, paintsOf(h, 1).length], [null, 0], "frames that show none of its rows are not its paint");
  // Back over the raster: no strip is uploaded again, the retained coverage decides.
  const uploads = (await h.counters()).strips;
  await h.send({ type: "camera", bounds: q.bounds });
  h.frame();
  assert.equal(paintsOf(h, 1).length, 1, "the first frame back shows its rows");
  assert.equal((await h.counters()).strips, uploads, "nothing was re-uploaded");
  assert.equal(h.count("done"), 1, "and no new query ran");
});

test("a screen patch counts as painted only where the camera shows it", { skip }, async (t) => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t, { pagedNative: false });
  const q = query(compileFormula, { coldReload: true, viewportId: 1 });
  // The camera is elsewhere from before the first fragment until after completion.
  await h.send(q);
  await h.send({ type: "camera", bounds: [5000, 1936, 5064, 2000] });
  await h.until(() => h.count("done") > 0);
  h.frame();
  assert.ok(h.events.some((e) => e.type === "mode" && e.mode === "patches"));
  const done = h.events.find((e) => e.type === "done");
  assert.ok(done.fragsEmitted > 0);
  assert.deepEqual([done.firstPaintMs, paintsOf(h, 1).length], [null, 0], "patches presented off-camera are not a paint");
  await h.send({ type: "camera", bounds: q.bounds });
  h.frame();
  assert.equal(paintsOf(h, 1).length, 1);

  // In view from the start: the first presented patch is the paint.
  const seen = await h.render(query(compileFormula, { coldReload: true, viewportId: 2 }));
  h.frame();
  assert.equal(paintsOf(h, 2).length, 1);
  assert.ok(paintsOf(h, 2)[0].firstPaintMs <= seen.elapsedMs + 16);
});

test("sampled standalone worker automatically batches a wide stack", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t, { pagedNative: { pageSize: 256 } });
  const scenes = Array.from({ length: 200 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  const opts = query(compileFormula, { type: "nativeMosaic3857", scenes, viewportStats: "sampled",
    sources: scenes.map(s => s.url) });
  await h.render(opts);
  assert.equal(h.count("nativeView"), Math.ceil(scenes.length / 16));
  const counters = await h.counters();
  await h.send({ type: "nativeStyle", style: { rampKind: 1 } });
  assert.equal(h.events.findLast(e => e.type === "nativeStyled").gets, 0);
  assert.equal(h.count("replayStarted"), 0);
  assertParity(h, counters, "automatic overview");
  assert.equal(counters.pagedLedger.resident, 0);
});

test("completed overview batches only report firstPaint over uploaded coverage", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  h.g.uploadCost = 2;
  const scenes = [1, 2].map(i => ({ url: `https://test.invalid/${i}.tif` }));
  await firstUpload(h, query(compileFormula, { type: "nativeMosaic3857", scenes, viewportId: 1,
    viewportStats: "sampled", bounds: [1000, 1936, 1200, 2000], overview: { maxBatchScenes: 1 }, sources: scenes.map(s => s.url),
    slowMo: "paced", paceWatchdogMs: 60_000 }));
  await h.send({ type: "camera", bounds: [1100, 1936, 1164, 2000] });
  await h.until(() => h.count("done"));
  h.frame();
  assert.equal(h.count("nativeView"), 2);
  assert.equal(paintsOf(h, 1).length, 0);
  await h.send({ type: "camera", bounds: [1000, 1936, 1064, 2000] });
  h.frame();
  assert.equal(paintsOf(h, 1).length, 1);
});

test("overview firstPaint arrives during the first batch on cold and replacement views", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  h.g.uploadCost = 2;
  const scenes = Array.from({ length: 3 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  for (const viewportId of [1, 2]) {
    const from = h.events.length;
    const done = await h.render(query(compileFormula, { type: "nativeMosaic3857", scenes, viewportId,
      viewportStats: "sampled", overview: { maxBatchScenes: 1 }, sources: scenes.map(s => s.url),
      slowMo: "paced", paceWatchdogMs: 60_000 }));
    const events = h.events.slice(from);
    const [paint] = paintsOf(h, viewportId);
    assert.equal(paintsOf(h, viewportId).length, 1);
    assert.equal(events.slice(0, events.indexOf(paint)).filter(e => e.type === "nativeView").length, 1);
    assert.ok(paint.firstPaintMs >= paint.firstEmitMs && paint.firstPaintMs < done.elapsedMs);
  }
});

test("standalone overview releases scratch, restyles and replays after context loss", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  const scenes = Array.from({ length: 7 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  const opts = query(compileFormula, { type: "nativeMosaic3857", scenes, viewportStats: "sampled",
    overview: { maxBatchScenes: 3 }, sources: scenes.map(s => s.url) });
  const done = await h.render(opts);
  assert.equal(h.count("nativeView"), 3);
  assert.equal(done.sketch, null);
  const first = await h.counters();
  assertParity(h, first, "published overview");
  assert.equal(first.pagedLedger.resident, 0);
  assert.equal(first.panCacheBytes, 0);
  const requests = fetch.mock.callCount();
  await h.send({ type: "nativeStyle", seq: 1, style: { vmin: 1, vmax: 200 } });
  const ack = h.events.findLast(e => e.type === "nativeStyled");
  assert.equal(ack.qid, done.qid);
  assert.deepEqual([ack.applied, ack.gets, ack.uploads, ack.rows, ack.replaying], [true, 0, 0, 0, undefined]);
  assert.equal(h.count("replayStarted"), 0);
  assert.equal(h.count("nativeView"), 3);
  assert.equal(fetch.mock.callCount(), requests);

  // Even a downgrade needs new pixels after the page pools are released.
  await h.send({ type: "nativeStyle", seq: 2, style: { resample: 0 } });
  await h.until(() => h.count("done") === 2);
  assert.equal(h.events.findLast(e => e.type === "nativeStyled").replaying, true);
  assert.equal(h.count("replayStarted"), 1);
  assert.equal(h.count("nativeView"), 6);
  assertParity(h, await h.counters(), "restyled overview");

  // Interrupt another replacement at its first manifest. Only the replay
  // may report Done after restoration.
  await h.send({ ...opts, viewportId: 3 });
  await h.until(() => h.count("nativeView") > 6);
  const interrupted = h.events.findLast(e => e.type === "nativeView").qid;
  assert.equal(h.count("done"), 2);
  h.lose();
  h.restore();
  await h.until(() => h.count("done") === 3);
  assert.notEqual(h.events.findLast(e => e.type === "done").qid, interrupted);
  assertParity(h, await h.counters(), "restored overview");
});

test("opaque to nonzero partial alpha restyles Overview without replay", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  const scenes = Array.from({ length: 2 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  const paletteBytes = new Uint8Array(1024).fill(255);
  const done = await h.render(query(compileFormula, { type: "nativeMosaic3857", scenes,
    viewportStats: "sampled", sources: scenes.map(s => s.url), overview: { maxBatchScenes: 1 }, paletteBytes, discrete: false }));
  const requests = fetch.mock.callCount();
  const partial = paletteBytes.map((v, i) => i % 4 === 3 ? 160 : v);
  await h.send({ type: "nativeStyle", style: { paletteBytes: partial } });
  const ack = h.events.findLast(e => e.type === "nativeStyled");
  assert.equal(ack.qid, done.qid);
  assert.deepEqual([ack.applied, ack.replaying, ack.gets, ack.uploads, ack.rows], [true, undefined, 0, 0, 0]);
  await new Promise(resolve => setTimeout(resolve, 0)); // Include deferred replans.
  await h.send({ type: "rendererState" });
  const state = h.events.findLast(e => e.type === "rendererState");
  assert.equal(state.planned.lutOpaque, true);
  assert.equal(state.lutAlphaOpaque, false);
  assert.equal(h.count("replayStarted"), 0);
  assert.equal(h.count("nativeView"), 2);
  assert.equal(fetch.mock.callCount(), requests);
  assertParity(h, await h.counters(), "partial alpha");
});

test("Overview keeps the active query mid-stream and replays changes to stencil visibility", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  const scenes = Array.from({ length: 4 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  const paletteBytes = new Uint8Array(1024).fill(255);
  paletteBytes[3] = 0;
  await h.send(query(compileFormula, { type: "nativeMosaic3857", scenes, viewportStats: "sampled",
    overview: { maxBatchScenes: 1 }, sources: scenes.map(s => s.url), paletteBytes, discrete: false, resample: 0 }));
  await h.until(() => h.count("nativeView") >= 2);
  assert.equal(h.count("done"), 0);
  async function edit(style, replay) {
    const done = h.count("done"), started = h.count("replayStarted");
    await h.send({ type: "nativeStyle", style });
    const ack = h.events.findLast(e => e.type === "nativeStyled");
    assert.equal(Boolean(ack.replaying), replay);
    if (replay) await h.until(() => h.count("done") > done);
    else assert.equal(ack.gets, 0);
    assert.equal(h.count("replayStarted"), started + Number(replay));
  }
  const changed = paletteBytes.slice();
  changed[7] = 128;
  await edit({ paletteBytes: changed }, false);
  await h.until(() => h.count("done") === 1);
  assert.equal(h.count("nativeView"), 4);
  await edit({ vmin: 1 }, true);
  const moved = changed.slice();
  moved[3] = 255;
  moved[7] = 0;
  await edit({ paletteBytes: moved }, true);
  await edit({ discrete: true }, true);
  await edit({ vmin: 3 }, false);
  await edit({ discrete: false, resample: 1 }, true);
});

test("optional sample failure publishes the replacement, image failure preserves it", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  const scenes = Array.from({ length: 2 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  const opts = query(compileFormula, { type: "nativeMosaic3857", scenes, viewportStats: "sampled",
    overview: { maxBatchScenes: 1 }, sources: scenes.map(s => s.url) });
  const inspect = async seq => {
    await h.send({ type: "inspect", x: 1020.5, y: 1979.5, seq });
    const hit = h.events.findLast(e => e.type === "inspected" && e.seq === seq);
    assert.ok(hit?.exact?.valid);
    return hit.exact.value;
  };
  await h.render(opts);
  assert.equal(await inspect(1), 61);
  const first = await h.counters();
  assertParity(h, first, "initial overview");
  const image = h.textures().find(tex => tex.w === opts.width && tex.h === opts.height);
  assert.ok(image);
  const gl = h.g.gl, readPixels = gl.readPixels;
  gl.readPixels = () => {
    gl.readPixels = readPixels;
    h.g.errors = 0x0502; // GL_INVALID_OPERATION
  };
  const done = await h.render({ ...opts, viewportId: 2, irBytes: compileFormula("b0+10", { b0: 0 }) });
  const failure = h.events.find(e => e.type === "statsError");
  assert.match(failure.message, /Overview sample failed/);
  assert.equal(failure.qid, done.qid);
  assert.ok(h.events.indexOf(failure) > h.events.indexOf(done));
  assert.ok(!h.textures().includes(image));
  assert.equal(await inspect(2), 71);
  const replacement = h.textures().find(tex => tex.w === opts.width && tex.h === opts.height);
  const draw = gl.scissor;
  gl.scissor = (...args) => {
    if (gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING)) throw Error("image draw failed");
    draw(...args);
  };
  await h.send({ ...opts, viewportId: 3 });
  await h.until(() => h.errors().length > 0, { failing: true });
  assert.match(h.errors()[0].message, /image draw failed/);
  assert.equal(h.count("done"), 2);
  assert.ok(h.textures().includes(replacement));
  assert.equal(await inspect(3), 71);
  const retained = await h.counters();
  assert.equal(retained.gpuBytes, first.gpuBytes);
  assertParity(h, retained, "failed replacement");
});

test("cancelled Overview stats skip readback and clear retires the publication", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  const scenes = Array.from({ length: 7 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  const opts = query(compileFormula, { type: "nativeMosaic3857", scenes, viewportStats: "sampled",
    viewportId: 1, overview: { maxBatchScenes: 1 }, sources: scenes.map(s => s.url) });
  await h.send(opts);
  await h.until(() => h.count("nativeView") > 0);
  assert.equal(h.count("done"), 0);
  const reads = h.g.calls.readPixels;
  await h.send({ type: "cancelViewportStats", viewportId: 1 });
  await h.until(() => h.count("done") === 1);
  assert.equal(h.g.calls.readPixels, reads);
  assert.equal(h.count("statsError"), 0);
  const image = h.textures().find(tex => tex.w === opts.width && tex.h === opts.height);
  assert.ok(image);
  await h.send({ type: "cancel", clear: true });
  h.frame();
  assert.ok(!h.textures().includes(image));
  await h.render({ ...opts, viewportId: 2 });
  assertParity(h, await h.counters(), "after clear");
});

test("Overview display failure restores GL state and retries only once", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/one.tif" }];
  const opts = query(compileFormula, { type: "nativeMosaic3857", scenes, viewportStats: "sampled",
    overview: { maxBatchScenes: 1 }, sources: scenes.map(s => s.url) });
  await h.render(opts);
  const gl = h.g.gl;
  gl.enable(gl.SCISSOR_TEST);
  gl.drawArrays = () => { throw Error("display failed"); };
  await h.send({ type: "camera", bounds: opts.bounds });
  h.frame();
  assert.equal(gl.isEnabled(gl.BLEND), false);
  assert.equal(gl.isEnabled(gl.SCISSOR_TEST), true);
  assert.equal(gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING), null);
  assert.equal(h.count("renderError"), 1);
  h.frame();
  h.frame();
  assert.equal(h.count("renderError"), 2);
});

test("a sliced Overview install failure redraws the previous publication", { skip }, async t => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const h = await worker(t);
  const scenes = Array.from({ length: 4 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
  const opts = query(compileFormula, { type: "nativeMosaic3857", scenes, viewportStats: "sampled",
    overview: { maxBatchScenes: 2 }, sources: scenes.map(s => s.url) });
  await h.render(opts);
  const image = h.textures().find(tex => tex.w === opts.width && tex.h === opts.height);
  assert.ok(image);
  const gl = h.g.gl, bufferData = gl.bufferData, draw = gl.drawArrays;
  let meshes = 0, restored = false;
  h.g.bufferCost = 20; // force a yield between scenes
  gl.bufferData = (target, ...args) => {
    if (target === gl.ELEMENT_ARRAY_BUFFER && ++meshes === 4) throw Error("install failed");
    bufferData(target, ...args);
  };
  gl.drawArrays = (...args) => {
    if (h.count("error") && gl.getParameter(gl.TEXTURE_BINDING_2D) === image) restored = true;
    draw(...args);
  };
  await h.send({ ...opts, viewportId: 2 });
  await h.until(() => h.count("error") > 0, { failing: true });
  assert.match(h.errors()[0].message, /install failed/);
  h.frame();
  assert.ok(restored);
  assert.equal(h.count("done"), 1);
});

// ==========================================================================================
// Allocation failures: every non-NO_ERROR texStorage / page-table outcome rolls back (#269)
// ==========================================================================================

const poolUrl = new URL("gl/page_pool.js", workerUrl);
// 16-texel RGBA8 pages, one page per layer, 8 layers: 8 * 16 * 16 * 4 = 8192 pool + 64 page table bytes.
const GEOMETRY = [1, 4 | (1 << 16), 8, 2, 1];

async function pagePool(extra = {}) {
  const { PagePool, poolGeometry } = await import(poolUrl);
  const g = gpu(extra);
  const ledger = { bytes: 0, calls: [] };
  const pool = new PagePool(g.gl, (delta) => { ledger.bytes += delta; ledger.calls.push(delta); });
  return { g, ledger, pool, fault: extra, geometry: poolGeometry(GEOMETRY) };
}
const liveTextures = (g) => [...g.live].filter((o) => o.kind === "Texture");

test("PagePool.create: NO_ERROR bills the pool and the page table and publishes every slot", { skip }, async () => {
  const { g, ledger, pool, geometry } = await pagePool();
  pool.create(geometry);
  assert.equal(ledger.bytes, 8256);
  assert.equal(pool.slotCount, 8);
  assert.equal(pool.bytes, 8256);
  assert.equal(g.bytes, 8256);
});

for (const [name, code] of [["OUT_OF_MEMORY", 0x505], ["INVALID_VALUE", 0x501], ["INVALID_OPERATION", 0x502], ["INVALID_ENUM", 0x500]]) {
  test(`PagePool.create: ${name} rolls back to zero and a fitting query then recovers`, { skip }, async () => {
    const { g, ledger, pool, geometry } = await pagePool();
    g.failPool = code;
    assert.throws(() => pool.create(geometry), (error) => {
      assert.equal(error.name, "GpuAllocationError"); // dist imports programs.js with a cache-busting query
      assert.equal(error.glError, code);
      assert.equal(error.operation, "texStorage3D");
      assert.deepEqual([error.width, error.height, error.layers, error.format], [16, 16, 8, "RGBA8"]);
      assert.equal(error.bytes, 8192);
      assert.equal(error.contextLost, false);
      assert.ok("MAX_TEXTURE_SIZE" in error.limits && "MAX_ARRAY_TEXTURE_LAYERS" in error.limits);
      return true;
    });
    assert.equal(pool.slotCount, 0, "no slot was published");
    assert.equal(ledger.bytes, 0, "no ledger byte leaked");
    assert.equal(pool.bytes, 0);
    assert.equal(liveTextures(g).length, 0, "the partial texture was deleted");
    assert.equal(g.gl.getError(), 0, "the failure was consumed at the boundary");
    g.failPool = false;
    pool.create(geometry);
    assert.equal(ledger.bytes, 8256);
    assert.equal(pool.slotCount, 8);
  });
}

test("PagePool.create: a page-table failure after the pool deletes the pool and returns the ledger to zero", { skip }, async () => {
  for (const code of [0x505, 0x501, 0x502]) {
    const { g, ledger, pool, geometry } = await pagePool();
    const storage2D = g.gl.texStorage2D;
    g.gl.texStorage2D = (...args) => { g.failTexture = code; storage2D(...args); g.failTexture = false; };
    assert.throws(() => pool.create(geometry), (e) => e.name === "GpuAllocationError" && e.operation === "texStorage2D" && e.glError === code);
    assert.equal(pool.slotCount, 0);
    assert.equal(ledger.bytes, 0, `ledger after page-table error 0x${code.toString(16)}`);
    assert.equal(ledger.calls.reduce((a, b) => a + b, 0), 0);
    assert.equal(liveTextures(g).length, 0, "neither texture survives");
    g.gl.texStorage2D = storage2D;
    pool.create(geometry);
    assert.equal(ledger.bytes, 8256);
  }
});

test("PagePool.create: context loss mid-allocation is rejected as a lost-context allocation error", { skip }, async () => {
  const { g, ledger, pool, fault, geometry } = await pagePool();
  g.loseOnPool = true;
  assert.throws(() => pool.create(geometry), (e) => e.name === "GpuAllocationError" && e.contextLost === true);
  assert.equal(pool.slotCount, 0);
  assert.equal(ledger.bytes, 0);
  g.loseOnPool = false;
  // The restored context starts clean: the same geometry fits again.
  fault.lost = false;
  pool.create(geometry);
  assert.equal(ledger.bytes, 8256);
});

test("PagePool.create: an error already pending on a shared context is not charged to the allocation", { skip }, async () => {
  const { g, ledger, pool, geometry } = await pagePool();
  g.errors = 0x502; // MapLibre's own earlier mistake
  pool.create(geometry);
  assert.equal(pool.slotCount, 8, "a foreign error does not fail a healthy allocation");
  assert.equal(ledger.bytes, 8256);
});

test("PagePool.create: the allocation boundary adds no getError per strip or texel", { skip }, async () => {
  const { g, pool, geometry } = await pagePool();
  let reads = 0;
  const getError = g.gl.getError;
  g.gl.getError = () => { reads++; return getError(); };
  pool.create(geometry);
  const atCreate = reads;
  assert.ok(atCreate <= 8, `bounded error reads at the boundary (${atCreate})`);
  pool.freePages();
  assert.equal(reads, atCreate, "freePages reads no GL error");
});

for (const [name, code] of [["INVALID_VALUE", 0x501], ["INVALID_OPERATION", 0x502]]) {
  test(`a worker's pool refused with ${name} fails the run and the next view recovers`, { skip }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t, { pagedNative: { pageSize: 16 } });
    const q = query(compileFormula);
    h.g.failPool = code;
    await h.send(q);
    await h.until(() => h.errors().length > 0, { failing: true });
    assert.match(h.errors()[0].message, /page pool/);
    assert.equal(h.textures().filter((o) => o.depth).length, 0, "nothing of the failed pool survives");
    h.g.failPool = false;
    h.events.length = 0;
    await h.render(q);
    const p = await h.counters();
    assertParity(h, p, `after ${name}`);
    assert.equal(p.paged.pool.used, 20);
  });
}

test("testContextLoss reports a missing WEBGL_lose_context instead of throwing", { skip }, async (t) => {
  const h = await worker(t, { pagedNative: { pageSize: 16 } });
  await h.send({ type: "testContextLoss" });
  const event = h.events.findLast((e) => e.type === "contextLossUnavailable");
  assert.match(event.reason, /WEBGL_lose_context/);
  assert.deepEqual(h.errors(), []);
});

test("testContextLoss uses WEBGL_lose_context when the extension exists", { skip }, async (t) => {
  const h = await worker(t, { pagedNative: { pageSize: 16 }, fault: { loseContext: true } });
  await h.send({ type: "testContextLoss" });
  assert.ok(!h.events.some((e) => e.type === "contextLossUnavailable"));
  assert.equal(h.g.gl.isContextLost(), true);
});

test("a restored context draws again when the canvas refuses a second getContext (Firefox)", { skip }, async (t) => {
  const { compileFormula } = await import(new URL("expr.js", workerUrl));
  const fault = {};
  const h = await worker(t, { pagedNative: { pageSize: 16 }, fault, contextOnce: true });
  await h.render(query(compileFormula));
  for (let round = 1; round <= 2; round++) {
    const done = h.count("done");
    fault.lost = true;
    h.lose();
    fault.lost = false;
    h.restore();
    await h.until(() => h.count("done") > done);
    assert.equal(h.count("restored"), round);
    assert.ok(!h.events.some((e) => e.type === "context" && e.state === "failed"));
    assertParity(h, await h.counters(), `after restore ${round}`);
  }
});
