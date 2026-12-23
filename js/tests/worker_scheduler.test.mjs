// Worker responsiveness architecture (Track 15, pillar 2): the frame-slice
// scheduler, deadlock-free upload backpressure and network deadlines.
// Unit tests drive js/host/scheduler.js with injected clocks; integration tests
// run the real Pages worker + WASM engine against the deterministic GL mock.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush, setTimeout as sleep } from "node:timers/promises";
import {
  CreditPool, FetchTimeoutError, FrameSlice, PaceGate, deadline, macrotask,
} from "../host/scheduler.js";
import { DecodePool } from "../host/decode_pool.js";
import { compileFormula } from "../../dist/host/expr.js";
import { serveDecoder } from "../host/decode_worker.js";
import { gpu } from "./gl_mock.mjs";

// ---------------------------------------------------------------------------
// Unit: scheduler primitives
// ---------------------------------------------------------------------------

test("FrameSlice charges work, yields on a real macrotask and resets per turn", async () => {
  let t = 0;
  const posted = [];
  const slice = new FrameSlice({ budgetMs: 6, now: () => t, post: (fn) => posted.push(fn) });
  assert.equal(slice.exhausted, false);
  slice.charge(4);
  assert.equal(slice.exhausted, false);
  assert.equal(posted.length, 1, "the first charge arms one turn boundary");
  slice.measure(() => { t += 3; });
  assert.equal(slice.exhausted, true);
  assert.throws(() => slice.measure(() => { t += 2; throw Error("boom"); }), /boom/);
  assert.equal(slice.spentMs, 9, "work that throws is still charged");
  const a = slice.turn(), b = slice.turn();
  assert.equal(posted.length, 1, "callers share one boundary");
  let resumed = 0;
  a.then(() => resumed++);
  b.then(() => resumed++);
  await flush();
  assert.equal(resumed, 0, "a turn never ends inside the same task");
  posted.shift()();
  await Promise.resolve();
  assert.equal(resumed, 2);
  assert.equal(slice.spentMs, 0);
  assert.equal(slice.exhausted, false);
  assert.equal(slice.maxTurnMs, 9);
  assert.equal(slice.yields, 2);
  // A known task entry (message handler, rAF callback) starts a fresh turn at once.
  slice.charge(7);
  assert.equal(slice.exhausted, true);
  slice.newTurn();
  assert.equal(slice.exhausted, false);
});

test("macrotask runs after pending microtasks and is not starved by them", async () => {
  const order = [];
  macrotask(() => order.push("macro"));
  await Promise.resolve();
  order.push("micro");
  await new Promise((resolve) => macrotask(resolve));
  assert.deepEqual(order, ["micro", "macro"]);
});

test("PaceGate opens on a frame, on its watchdog, and on retirement", async () => {
  const timers = [];
  let fired = 0;
  const gate = new PaceGate({
    watchdogMs: 100,
    onWatchdog: () => fired++,
    setTimer: (fn, ms) => timers.push({ fn, ms }) && timers.length,
    clearTimer: (id) => { timers[id - 1].cleared = true; },
  });
  assert.equal(gate.closed, false);
  await gate.wait();
  gate.close();
  let woke = 0;
  gate.wait().then(() => woke++);
  assert.equal(gate.open("frame"), true);
  await Promise.resolve();
  assert.equal(woke, 1);
  assert.equal(timers[0].cleared, true, "a frame disarms the watchdog");
  // A throttled frame clock: only the watchdog can open the gate.
  gate.close();
  gate.wait().then(() => woke++);
  assert.equal(timers[1].ms, 100);
  timers[1].fn();
  await Promise.resolve();
  assert.equal(woke, 2);
  assert.equal(fired, 1);
  gate.close();
  gate.open("retire");
  assert.deepEqual(gate.releases, { frame: 1, watchdog: 1, retire: 1 });
  assert.equal(gate.open("frame"), false, "opening an open gate is a no-op");
});

test("deadline rejects with an actionable TimeoutError and aborts the request", async () => {
  const ctrl = new AbortController();
  const never = new Promise(() => {});
  await assert.rejects(
    deadline(never, 5, "headers", "https://cog.example/a.tif", (e) => ctrl.abort(e)),
    (e) => e instanceof FetchTimeoutError && e.name === "TimeoutError" && e.phase === "headers" &&
      /5 ms waiting for response headers from https:\/\/cog\.example/.test(e.message),
  );
  assert.equal(ctrl.signal.aborted, true);
  assert.equal(await deadline(Promise.resolve(7), 5, "body", "x"), 7);
  assert.equal(await deadline(Promise.resolve(8), 0, "body", "x"), 8, "0 disables the deadline");
  await assert.rejects(deadline(sleep(50), 5, "body", "https://cog.example/a.tif"), /stalled: no response bytes for 5 ms/);
});

test("CreditPool rejects malformed slab byteLength without corrupting conservation and leaves jumbo path unaffected", async (t) => {
  assert.throws(() => new CreditPool([new ArrayBuffer(32)], 64), /invalid slab/);
  const credits = new CreditPool([new ArrayBuffer(64), new ArrayBuffer(64)], 64);
  const s0 = credits.take();
  const s1 = credits.take();
  assert.equal(credits.size, 0);
  assert.equal(credits.outstanding, 2);
  assert.equal(credits.conserved(2), true);

  let woke = 0;
  const waiting = credits.wait().then(() => { woke++; });

  // Malformed slab sizes (too small, too large, zero-length) are rejected without changing credits or waking waiters.
  for (const bad of [new ArrayBuffer(1), new ArrayBuffer(63), new ArrayBuffer(65), new ArrayBuffer(0)]) {
    assert.throws(() => credits.put(bad), /invalid slab return/);
  }
  await flush();
  assert.equal(woke, 0, "malformed slab return must not wake waiters");
  assert.equal(credits.size, 0);
  assert.equal(credits.outstanding, 2);
  assert.equal(credits.conserved(2), true);

  // Returning valid 64-byte slabs restores credits and wakes waiters normally.
  credits.put(structuredClone(s0, { transfer: [s0] }));
  await waiting;
  assert.equal(woke, 1);
  credits.put(structuredClone(s1, { transfer: [s1] }));
  assert.equal(credits.size, 2);
  assert.equal(credits.outstanding, 0);
  assert.equal(credits.conserved(2), true);

  // Jumbo strips bypass CreditPool credit returns while normal slabs still validate against slabBytes.
  const sent = [], consumed = [];
  const port = { postMessage: (m) => sent.push(m) };
  const pool = new DecodePool({
    cap: 1,
    epoch: 1,
    slabs: 1,
    slabBytes: 64,
    spawn: () => port,
    activate: () => true,
    lost: () => {},
    consume: async (m) => consumed.push({ jumbo: Boolean(m.jumbo), byteLen: m.byteLen }),
  });
  t.after(() => pool.shrink());
  await pool.start();
  port.onmessage({ data: { type: "ready", epoch: 1 } });
  await flush();
  const laneCredits = new CreditPool([new ArrayBuffer(64)], 64);
  const normalSlab = laneCredits.take();
  pool.dispatch({ worker: 0, fetchId: 1n, epoch: 1, tables: [], blob: new Uint8Array(41) }, { url: "https://example.test" });
  port.onmessage({
    data: { type: "strip", worker: 0, epoch: 1, fetchId: 1n, rowStart: 0, rows: 1, byteLen: 128, slab: new ArrayBuffer(128), jumbo: true },
  });
  port.onmessage({
    data: { type: "strip", worker: 0, epoch: 1, fetchId: 1n, rowStart: 1, rows: 1, byteLen: 64, slab: normalSlab },
  });
  await flush();
  await pool.lanes.get(0).queue;
  assert.deepEqual(consumed, [{ jumbo: true, byteLen: 128 }, { jumbo: false, byteLen: 64 }]);
  const creditMsgs = sent.filter((m) => m.type === "credit");
  assert.equal(creditMsgs.length, 1, "only the normal slab returns a credit");
  laneCredits.put(creditMsgs[0].slabs[0]);
  assert.equal(laneCredits.size, 1);
  assert.equal(laneCredits.conserved(1), true);
});

// ---------------------------------------------------------------------------
// Integration: the real worker and engine
// ---------------------------------------------------------------------------

const base = new URL("../../dist/host/worker.js", import.meta.url);
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", base));
const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
// Spy on the renderer module instance the (versioned) worker imports.
const [, rendererPath] = (await readFile(base, "utf8")).match(/import \{ NativeRenderer \} from "([^"]+)"/);
const { NativeRenderer } = await import(new URL(rendererPath, base));
const bounds = [1016, 1952, 1048, 1984];
const query = { type: "nativeTiles3857", sources: ["https://test.invalid/seam.tif"],
  irBytes: compileFormula("b0", { b0: 0 }), bounds, width: 192, height: 192,
  arenaBytes: 1 << 24, bandRows: 4, vmin: 0, vmax: 255, rampKind: 0, resample: 1, mesh: false };

/**
 * Boot the worker with a mock GL, frame clock and range server.
 * `heavyMs` makes every CPU-budgeted engine call (rg_poll with a nonzero
 * work budget, rg_ingest_bytes) advance the clock, simulating expensive decoding;
 * `serve(start, end, signal)` may replace the default 206 response.
 */
async function worker(t, { heavyMs = 0, serve, singleViewport = false, deviceProfile = { deviceMemory: 8 }, gpuOptions, decodeWorkers } = {}) {
  const g = gpu(gpuOptions), events = [], frames = new Map();
  let serial = 0;
  const scope = { location: base, postMessage: (e) => events.push(structuredClone(e)) };
  const canvas = new EventTarget();
  let w = 1, h = 1;
  Object.defineProperties(canvas, {
    width: { get: () => w, set: (n) => { w = n; } },
    height: { get: () => h, set: (n) => { h = n; } },
  });
  canvas.getContext = () => g.gl;
  const saved = {};
  for (const [key, value] of Object.entries({ self: scope,
    requestAnimationFrame(fn) { frames.set(++serial, fn); return serial; },
    cancelAnimationFrame(id) { frames.delete(id); },
  })) {
    saved[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { value, configurable: true });
  }
  t.after(async () => {
    canvas.dispatchEvent(new Event("webglcontextlost", { cancelable: true }));
    // Let retired timers and readers observe the new generation before teardown.
    await sleep(5);
    for (const [key, descriptor] of Object.entries(saved)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
  t.mock.method(performance, "now", () => g.now);
  if (heavyMs) {
    const instantiate = WebAssembly.instantiateStreaming;
    t.mock.method(WebAssembly, "instantiateStreaming", async (...args) => {
      const { instance, module } = await instantiate(...args);
      const ex = { ...instance.exports };
      ex.rg_poll = (handle, budgetBytes, budgetWork, ...rest) => {
        if (budgetWork > 0n) g.now += heavyMs;
        return instance.exports.rg_poll(handle, budgetBytes, budgetWork, ...rest);
      };
      ex.rg_ingest_bytes = (...a) => {
        g.now += heavyMs;
        return instance.exports.rg_ingest_bytes(...a);
      };
      return { instance: { exports: ex }, module };
    });
  }
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (!options?.headers?.Range) return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    const [, a, b] = options.headers.Range.match(/bytes=(\d+)-(\d+)/);
    const start = +a, end = Math.min(+b + 1, tiff.length);
    const custom = serve?.(start, end, options.signal, url, options.headers.Range, options.headers["If-Match"]);
    if (custom) return custom;
    return new Response(tiff.subarray(start, end), {
      status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` },
    });
  });
  await import(base.href + "?scheduler=" + encodeURIComponent(t.name));
  const send = (msg) => scope.onmessage({ data: msg });
  const frame = (period = 16) => {
    const copy = [...frames.values()];
    frames.clear();
    g.now += period;
    for (const fn of copy) fn(g.now);
  };
  const count = (type) => events.filter((e) => e.type === type).length;
  await send({ type: "init", canvas, singleViewport, deviceProfile, decodeWorkers, testHooks: true });
  return { g, events, frames, send, frame, count };
}

// Serve a range: headers immediately, one body chunk, then hold the rest until
// `release()` (or forever). Aborts error the body like a real fetch.
function heldBody(start, end, signal, held) {
  const body = tiff.subarray(start, end);
  const stream = new ReadableStream({
    start(c) {
      c.enqueue(body.subarray(0, Math.min(256, body.length)));
      held.push(() => { c.enqueue(body.subarray(256)); c.close(); });
      signal.addEventListener("abort", () => c.error(signal.reason), { once: true });
    },
  });
  return new Response(stream, { status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` } });
}

test("pumpOnce yields on its wall-clock slice under heavy work and camera input interleaves", async (t) => {
  // Every decoding poll and ingest costs 2.5 ms of wall clock.
  const h = await worker(t, { heavyMs: 2.5 });
  const draws = [];
  const draw = NativeRenderer.prototype.draw;
  t.mock.method(NativeRenderer.prototype, "draw", function (b, ...rest) {
    draws.push({ bounds: [...b], done: h.count("done") });
    return draw.call(this, b, ...rest);
  });
  await h.send({ ...query, sliceMs: 6 });
  const moved = bounds.map((v, i) => v + (i % 2 ? 0 : 2));
  let sentCamera = false;
  for (let i = 0; i < 500 && !h.count("done"); i++) {
    await flush();
    if (!sentCamera && h.count("sliceYield")) {
      // Between slices the thread is free: the camera message is handled now.
      await h.send({ type: "camera", bounds: moved });
      sentCamera = true;
    }
    h.frame();
  }
  assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
  assert.equal(h.count("done"), 1);
  const done = h.events.find((e) => e.type === "done");
  assert.ok(done.proof.sliceYields > 0, "heavy work must yield");
  // A turn may exceed the slice by at most the one unit of work that crossed it.
  assert.ok(done.proof.maxTurnMs <= 6 + 2.5, `turn ran ${done.proof.maxTurnMs} ms`);
  const panned = draws.findIndex((d) => d.bounds[0] === moved[0]);
  assert.ok(sentCamera && panned >= 0, "the camera move was drawn");
  assert.equal(draws[panned].done, 0, "the camera frame was drawn while the query was still streaming");
  // Slicing changes timing, never results: the unsliced run counts the same 1023 centers.
  assert.equal(done.sketch.valid, 1023);
});

test("upload backpressure recovers when native.draw throws", async (t) => {
  const h = await worker(t);
  h.g.uploadCost = 2; // every strip upload spends the paced 0.25 ms frame budget
  let throws = 3;
  const draw = NativeRenderer.prototype.draw;
  t.mock.method(NativeRenderer.prototype, "draw", function (...args) {
    if (throws-- > 0) throw Error("simulated draw failure");
    return draw.apply(this, args);
  });
  await h.send({ ...query, slowMo: "paced", coldReload: true, paceWatchdogMs: 60_000 });
  for (let i = 0; i < 500 && !h.count("done"); i++) { await flush(); h.frame(); }
  assert.equal(h.count("done"), 1, "ingestion never parks behind a failed frame");
  assert.equal(h.count("renderError"), 3);
  assert.match(h.events.find((e) => e.type === "renderError").message, /simulated draw failure/);
  assert.equal(h.count("paceWatchdog"), 0, "frames, not the watchdog, released the gate");
  assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
  // The frame loop is still alive: a later camera move schedules and draws a frame.
  await h.send({ type: "camera", bounds });
  assert.equal(h.frames.size, 1);
  h.frame();
  assert.equal(h.frames.size, 0);
});

test("a throttled worker rAF cannot park ingestion: the pace-gate watchdog releases it", async (t) => {
  const h = await worker(t);
  h.g.uploadCost = 2;
  await h.send({ ...query, slowMo: "paced", coldReload: true, paceWatchdogMs: 5 });
  // Never run a display frame (occluded tab / throttled OffscreenCanvas rAF).
  for (let i = 0; i < 400 && !h.count("done"); i++) await sleep(1);
  assert.equal(h.count("done"), 1);
  assert.ok(h.count("paceWatchdog") >= 2, `watchdog releases: ${h.count("paceWatchdog")}`);
  assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
});

test("a server that never sends headers fails the query with an actionable timeout", async (t) => {
  let metadata = true;
  const h = await worker(t, {
    serve(start, end, signal) {
      if (metadata) { metadata = false; return null; }
      return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    },
  });
  await h.send({ ...query, slowMo: "paced", fetchTimeouts: { headerMs: 20 } });
  for (let i = 0; i < 200 && !h.count("error"); i++) await sleep(2);
  const error = h.events.find((e) => e.type === "error");
  assert.ok(error, "the stalled request must fail the query");
  assert.match(error.message, /seam\.tif: timed out after 20 ms waiting for response headers from https:\/\/test\.invalid/);
  assert.equal(h.count("done"), 0);
});

test("a stalled body times out, but time parked on backpressure is never charged to the network", async (t) => {
  // Part 1: the body stops after its first chunk.
  const stalled = [];
  const h = await worker(t, { serve: (s, e, signal) => (s > 0 ? heldBody(s, e, signal, stalled) : null) });
  await h.send({ ...query, slowMo: "paced", fetchTimeouts: { idleMs: 25 } });
  for (let i = 0; i < 200 && !h.count("error"); i++) { await sleep(2); h.frame(); }
  assert.match(h.events.find((e) => e.type === "error")?.message ?? "", /stalled: no response bytes for 25 ms/);
});

test("healthy backpressure longer than the idle timeout does not trip it", async (t) => {
  const h = await worker(t);
  h.g.uploadCost = 2;
  // The gate is held ~50 ms per strip (no frames, slow watchdog) against a 20 ms idle limit.
  await h.send({ ...query, bandRows: 32, slowMo: "paced", coldReload: true, paceWatchdogMs: 50,
    fetchTimeouts: { idleMs: 20 } });
  for (let i = 0; i < 1000 && !h.count("done") && !h.count("error"); i++) await sleep(2);
  assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
  assert.equal(h.count("done"), 1);
  assert.ok(h.count("paceWatchdog") >= 1);
});

test("streaming and panning reallocate the drawing buffer a bounded number of times", async (t) => {
  const h = await worker(t);
  h.g.uploadCost = 0.5;
  await h.send({ ...query });
  for (let i = 0; i < 500 && !h.count("done"); i++) { await flush(); h.frame(); }
  for (let i = 0; i < 40; i++) {
    await h.send({ type: "camera", bounds: bounds.map((v, j) => v + (j % 2 ? 0 : i * 0.05)) });
    h.frame();
  }
  assert.equal(h.count("done"), 1);
  await h.send({ type: "readPixels" });
  const { counters } = h.events.at(-1);
  // 1x1 placeholder -> full drawable once; tile uploads moving the free
  // budget by a few bytes must not reallocate it again.
  assert.ok(counters.resizes <= 2, `resizes ${counters.resizes}`);
});

test("a stale-generation frame callback neither clears the new frame request nor releases its gate", async (t) => {
  const h = await worker(t);
  await h.send({ ...query, slowMo: "paced", coldReload: true, paceWatchdogMs: 60_000 });
  await flush();
  const stale = [...h.frames.values()];
  assert.ok(stale.length, "the first run requested a frame");
  // Hide and show: a new generation resubmits and requests its own frame.
  await h.send({ type: "visibility", hidden: true });
  await h.send({ type: "visibility", hidden: false });
  await flush();
  assert.equal(h.frames.size, 1, "the new generation has exactly one frame pending");
  for (const fn of stale) fn(h.g.now);
  // The new generation's request is still recorded, so another draw request
  // does not schedule a duplicate frame.
  await h.send({ type: "camera", bounds });
  assert.equal(h.frames.size, 1);
  assert.equal(h.count("renderError"), 0);
  h.frame();
  assert.equal(h.frames.size, 0, "one frame ran; the clock is idle, not parked");
  await h.send({ type: "camera", bounds });
  assert.equal(h.frames.size, 1, "and the next request schedules again");
  assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
});

test("a superseded probe is answered, and a stale probe cancel leaves the newer render alone", async (t) => {
  const h = await worker(t);
  await h.send({ type: "probe", seq: 7, sources: query.sources });
  await h.send({ ...query, viewportId: 1 });
  assert.deepEqual(h.events.filter((e) => e.type === "probeError").map((e) => [e.seq, e.superseded]), [[7, true]]);
  await h.send({ type: "cancelProbe", seq: 7 });
  for (let i = 0; i < 500 && !h.count("done"); i++) { await flush(); h.frame(); }
  assert.equal(h.count("done"), 1);
  assert.equal(h.count("cancelled"), 0);
});

test("nativeStyle is always answered, and a patches fallback owns the mode", async (t) => {
  const h = await worker(t);
  const acks = () => h.events.filter((e) => e.type === "nativeStyled").map((e) => [e.seq, e.applied, e.viewportId]);
  await h.send({ type: "nativeStyle", seq: 1, style: { vmin: 1 } });
  await h.send({ ...query, viewportId: 1 });
  await h.send({ type: "nativeStyle", seq: 2, style: { vmin: 2 } });
  await h.send({ ...query, viewportId: 2, gpuBytes: 1024 }); // too small for native: falls back
  await h.send({ type: "nativeStyle", seq: 3, style: { vmin: 3 } });
  assert.deepEqual(acks(), [[1, false, undefined], [2, true, 1], [3, false, 2]]);
  // A GPU budget too small for this query is a per-query miss, not a device-wide fallback.
  assert.deepEqual(h.events.filter((e) => e.type === "mode"), [{ type: "mode", mode: "patches", viewportId: 2, scope: "query" }]);
  assert.equal(h.count("fallback"), 1);
});

test("streaming paints are grouped by default while servicing the upload gate", async (t) => {
  const h = await worker(t);
  h.g.uploadCost = 2;
  const draws = t.mock.method(NativeRenderer.prototype, "draw");
  await h.send({ ...query, slowMo: "paced", coldReload: true, paceWatchdogMs: 60_000 });
  let ticks = 0;
  while (ticks++ < 500 && !h.count("done")) { await flush(); h.frame(8); }
  const done = h.events.find(m => m.type === "done");
  assert.ok(done);
  assert.equal(h.count("paceWatchdog"), 0);
  assert.equal(h.count("renderError"), 0);
  const drawsAtDone = draws.mock.callCount();
  assert.ok(drawsAtDone >= 2 && drawsAtDone < done.proof.strips, `expected progressive grouped paints, got ${drawsAtDone}/${done.proof.strips}`);
  h.frame(8);
  assert.ok(draws.mock.callCount() >= drawsAtDone);
});

test("single viewport batches streaming paints, skips pan cache, and reports painted bounds", async (t) => {
  const h = await worker(t, { singleViewport: true });
  h.g.uploadCost = 2;
  const draws = t.mock.method(NativeRenderer.prototype, "draw");
  await h.send({ ...query, slowMo: "paced", coldReload: true, paceWatchdogMs: 60_000 });
  let ticks = 0;
  while (ticks++ < 500 && !h.count("done")) { await flush(); h.frame(8); }
  const done = h.events.find(m => m.type === "done");
  assert.ok(done);
  assert.equal(done.proof.panCacheBytes, 0);
  assert.equal(h.count("paceWatchdog"), 0);
  assert.equal(h.count("renderError"), 0);
  const drawsAtDone = draws.mock.callCount();
  assert.ok(drawsAtDone >= 2 && drawsAtDone < done.proof.strips, `expected progressive grouped paints, got ${drawsAtDone}/${done.proof.strips}`);
  h.frame(8);
  assert.ok(draws.mock.callCount() >= drawsAtDone);
  for (const shift of [1, 2]) {
    const next = bounds.map((v, i) => i % 2 ? v : v + shift);
    await h.send({ type: "camera", bounds: next });
    h.frame(8);
    assert.deepEqual(h.events.findLast(m => m.type === "manifestLabels").bounds, next);
  }
  // Same-bounds camera repaint still reports painted bounds immediately.
  const same = bounds.map((v, i) => i % 2 ? v : v + 2);
  const labelCount = h.count("manifestLabels");
  await h.send({ type: "camera", bounds: same });
  h.frame(8);
  assert.equal(h.count("manifestLabels"), labelCount + 1);
  assert.deepEqual(h.events.findLast(m => m.type === "manifestLabels").bounds, same);
  // Clearing the frame posts cleared: true after the blank draw runs on the animation frame.
  await h.send({ type: "cancel", clear: true });
  assert.equal(h.events.findLast(m => m.type === "manifestLabels").cleared, undefined);
  h.frame(8);
  assert.equal(h.events.findLast(m => m.type === "manifestLabels").cleared, true);
});

test("multi-scene desktop mosaics prime decode workers while 1-4 scene views skip startup", async (t) => {
  const h = await worker(t, {
    deviceProfile: { deviceMemory: 8, hardwareConcurrency: 8 },
    gpuOptions: { size: 16384 },
  });
  const makeScenes = (n) =>
    Array.from({ length: n }, (_, i) => ({
      url: `https://test.invalid/seam-${i}.tif`,
      bounds3857: bounds,
    }));
  const baseMosaic = {
    type: "nativeMosaic3857",
    irBytes: compileFormula("b0", { b0: 0 }),
    bounds,
    width: 192,
    height: 192,
    arenaBytes: 16 << 20,
    bandRows: 4,
    vmin: 0,
    vmax: 255,
    rampKind: 0,
    resample: 1,
    mesh: false,
  };

  // Small 4-scene mosaic must NOT spawn decode workers.
  await h.send({ ...baseMosaic, viewportId: 1, scenes: makeScenes(4) });
  for (let i = 0; i < 200 && h.count("done") < 1; i++) { await flush(); h.frame(); }
  assert.equal(h.count("done"), 1);
  assert.equal(h.count("requestDecodePort"), 0, "4-scene mosaic must not start decode workers");

  // Multi-scene (>4) desktop mosaic primes decode workers early and never blocks if none answer.
  await h.send({ ...baseMosaic, viewportId: 2, scenes: makeScenes(6), coldReload: true });
  for (let i = 0; i < 300 && h.count("done") < 2; i++) { await flush(); h.frame(); }
  assert.equal(h.count("done"), 2);
  assert.equal(h.count("requestDecodePort"), 1, "6-scene desktop mosaic must prime decode workers");
});

test("cold desktop mosaic offloads decode across 2 workers with identical HTTP ranges", async (t) => {
  let baseline;
  for (const decodeWorkers of [0, undefined]) {
    await t.test(decodeWorkers === 0 ? "0-workers" : "auto-workers", async (t) => {
      const ranges = [], strips = [];
      let release;
      const headers = new Promise((resolve) => { release = resolve; });
      if (decodeWorkers === 0) release();
      let ready = 0;
      const h = await worker(t, {
        deviceProfile: { deviceMemory: 8, hardwareConcurrency: 8 },
        gpuOptions: { size: 16384 },
        decodeWorkers,
        serve(start, end, _signal, url, range, ifMatch) {
          assert.equal(ifMatch, undefined);
          ranges.push([String(url), range, end - start]);
          return headers.then(() => {
            const response = new Response(tiff.subarray(start, end), {
              status: 206, headers: { ETag: '"scene"', "Content-Length": String(end - start) },
            });
            // The short metadata probe exposes its EOF, block GETs hide the range.
            if (start === 0) response.headers.set("Content-Range", `bytes 0-${end - 1}/${tiff.length}`);
            return Object.defineProperty(response, "type", { value: "cors" });
          });
        },
      });
      // Use 8 scenes (below progressive Wave 1 threshold) so both 0-worker and
      // auto-worker modes plan all scenes together with identical header-slot
      // contention while still offloading across both decode workers.
      const scenes = Array.from({ length: 8 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
      await h.send({ ...query, type: "nativeMosaic3857", scenes, slowMo: "paced", coldReload: true });
      let ports = 0;
      for (let i = 0; i < 1000 && !h.count("done") && !h.count("error"); i++) {
        for (const { token } of h.events.filter((e) => e.type === "requestDecodePort").slice(ports)) {
          const { port1, port2 } = new MessageChannel();
          t.after(() => { port1.close(); port2.close(); });
          port1.on("message", (m) => {
            if (m.type === "ready" && ++ready === 2) release();
            if (m.type === "strip") strips.push(m.worker);
          });
          serveDecoder(port2);
          await h.send({ type: "decodePorts", token, ports: [port1] });
          ports++;
        }
        await flush();
        h.frame();
      }
      assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
      const done = h.events.find((e) => e.type === "done");
      release();
      assert.ok(done);
      assert.equal(done.proof.decodePool.K, decodeWorkers === 0 ? 0 : 2);
      assert.equal(ports, decodeWorkers === 0 ? 0 : 2);
      assert.ok(ranges.length > scenes.length);
      if (decodeWorkers !== 0) {
        assert.equal(new Set(strips).size, 2, "both decode workers must emit remote strips");
        assert.deepEqual(ranges.sort(), baseline, "HTTP ranges must match 0-worker baseline");
      } else {
        baseline = ranges.sort();
      }
    });
  }
});

test("ungated 64-scene desktop mosaic preserves exact HTTP ranges with decode workers", async (t) => {
  let baseline;
  for (const decodeWorkers of [0, undefined]) {
    await t.test(decodeWorkers === 0 ? "ungated-0-workers" : "ungated-auto-workers", async (t) => {
      const ranges = [];
      const h = await worker(t, {
        deviceProfile: { deviceMemory: 8, hardwareConcurrency: 8 },
        gpuOptions: { size: 16384 },
        decodeWorkers,
        serve(start, end, _signal, url, range) {
          ranges.push([String(url), range, end - start]);
          return null;
        },
      });
      const scenes = Array.from({ length: 64 }, (_, i) => ({ url: `https://test.invalid/${i}.tif` }));
      await h.send({ ...query, type: "nativeMosaic3857", scenes, slowMo: "paced", coldReload: true });
      let ports = 0;
      for (let i = 0; i < 1000 && !h.count("done") && !h.count("error"); i++) {
        for (const { token } of h.events.filter((e) => e.type === "requestDecodePort").slice(ports)) {
          const { port1, port2 } = new MessageChannel();
          t.after(() => { port1.close(); port2.close(); });
          serveDecoder(port2);
          await h.send({ type: "decodePorts", token, ports: [port1] });
          ports++;
        }
        await flush();
        h.frame();
      }
      assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
      const done = h.events.find((e) => e.type === "done");
      assert.ok(done);
      assert.ok(ranges.length >= scenes.length);
      if (decodeWorkers !== 0) {
        assert.deepEqual(ranges.sort(), baseline, "ungated HTTP ranges must match 0-worker baseline");
      } else {
        baseline = ranges.sort();
      }
    });
  }
});

test("a pooled read that ends while its Cancel waits behind the upload gate does not strand later renders", async (t) => {
  let ready = 0, ports = 0, waiting = 0, ended = 0, lanes, release;
  const bothReady = new Promise((resolve) => { lanes = resolve; });
  const bodies = new Promise((resolve) => { release = resolve; });
  const h = await worker(t, {
    deviceProfile: { deviceMemory: 8, hardwareConcurrency: 8 },
    gpuOptions: { size: 16384 },
    async serve(start, end, _signal, url) {
      await bothReady;
      // Of the first mosaic, only scene 7 is delivered. The other block reads wait.
      if (start > 0 && /\/old[0-6]\./.test(url)) { waiting++; await bodies; }
      return new Response(tiff.subarray(start, end), {
        status: 206, headers: { ETag: '"scene"', "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` },
      });
    },
  });
  h.g.uploadCost = 5; // one strip closes the upload gate until the next frame
  const step = async () => {
    for (const { token } of h.events.filter((e) => e.type === "requestDecodePort").slice(ports)) {
      const { port1, port2 } = new MessageChannel();
      t.after(() => { port1.close(); port2.close(); });
      port1.on("message", (m) => {
        if (m.type === "ready" && ++ready === 2) lanes();
        if (m.type === "end") ended++;
      });
      serveDecoder(port2);
      await h.send({ type: "decodePorts", token, ports: [port1] });
      ports++;
    }
    await flush();
  };
  const render = (name, viewportId) => h.send({ ...query, type: "nativeMosaic3857", viewportId,
    scenes: Array.from({ length: 8 }, (_, i) => ({ url: `https://test.invalid/${name}${i}.tif` })),
    slowMo: "paced" });
  await render("old", 1);
  for (let i = 0, seen = 0; i < 1000; i++) {
    await step();
    if (waiting === 7 && h.g.segments > seen) break;
    seen = h.g.segments;
    h.frame();
  }
  assert.equal(waiting, 7, "seven pooled reads are in flight");
  // No frame runs: the new render's gate is closed, so its Cancels stay queued past every `end`.
  await render("new", 2);
  const before = ended;
  release();
  for (let i = 0; i < 1000 && ended < before + 7; i++) await step();
  assert.ok(ended >= before + 7, "the workers finished the superseded reads");
  for (let i = 0; i < 20; i++) await step();
  for (let i = 0; i < 1000 && !h.count("done"); i++) { await step(); h.frame(); }
  assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
  assert.equal(h.count("done"), 1, "the new render completes");
});

test("a pinned block resumes at the decoder cursor after a partial body", async t => {
  const requests = [];
  let suffix;
  const h = await worker(t, {
    serve(start, end, _signal, _url, _range, ifMatch) {
      requests.push({ start, end, ifMatch });
      let body = tiff.subarray(start, end);
      if (start > 0 && !suffix) {
        const chunk = body.subarray(0, 257);
        suffix = { start: start + chunk.length, end, ifMatch: '"one"' };
        body = new ReadableStream({
          start(c) { c.enqueue(chunk); },
          pull(c) { c.error(new TypeError("connection reset")); },
        });
      }
      return new Response(body, { status: 206, headers: {
        ETag: '"one"', "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}`,
      } });
    },
  });
  await h.send({ ...query, slowMo: "paced" });
  for (let i = 0; i < 300 && !h.count("done") && !h.count("error"); i++) { await flush(); h.frame(); }
  assert.deepEqual(h.events.filter(e => e.type === "error"), []);
  assert.equal(h.count("done"), 1);
  assert.ok(suffix);
  assert.deepEqual(requests.filter(r => r.start === suffix.start), [suffix]);
  assert.equal(requests.filter(r => r.start === suffix.start - 257).length, 1);
});
