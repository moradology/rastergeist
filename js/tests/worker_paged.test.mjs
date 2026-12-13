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

async function worker(t, { pagedNative, fault = {}, testHooks = true } = {}) {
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
  canvas.getContext = () => g.gl;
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
