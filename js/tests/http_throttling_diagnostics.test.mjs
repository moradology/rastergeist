// HTTP throttling, range policy and typed diagnostics (#266): bounded 429/503 retries with
// Retry-After and shared per-origin cooldowns, strict/compatible range handling, pre-classification
// of 401/403/429/503, and redacted `requestError` events on the client and the MapLibre layer.
// The unit sections inject time and need nothing built; the worker sections need dist/ (build-pages.sh).
// Run: node --test js/tests/http_throttling_diagnostics.test.mjs

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test, { describe } from "node:test";
import { setImmediate as flush, setTimeout as sleep } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { serveDecoder } from "../host/decode_worker.js";
import { OriginCooldowns, MAX_ATTEMPTS, parseRetryAfter, rangeReader, responseHeaders } from "../host/fetch_timing.mjs";
import { RequestAuthError, authorizedFetch, createRequestContext, normalizeHttp } from "../host/request_context.js";
import { RequestAgent } from "../host/request_broker.js";
import { RequestHttpError, requestErrorFor } from "../host/redact.js";
import { RastergeistClient } from "../rastergeist.js";
import { RastergeistLayer } from "../maplibre/rastergeist-layer.js";
import { gpu } from "./gl_mock.mjs";
import { FakeMap, FakeWorker, MockWebGL2, maplibreMatrix } from "./maplibre_harness.mjs";

const base = new URL("../../dist/host/worker.js", import.meta.url);
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", base));
const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
const bounds = [1016, 1952, 1048, 1984];
const query = { irBytes: compileFormula("b0", { b0: 0 }), bounds, width: 192, height: 192,
  arenaBytes: 16 << 20, bandRows: 4, vmin: 0, vmax: 255, rampKind: 0, resample: 1, mesh: false };
const ORIGIN = "https://test.invalid";
const SECRET = "SENTINEL-265-worker";

/** A mock method + exact-range signer (AWS/GCS style). */
const sign = ({ method, url, range = "", reason }) =>
  `${method}:${new URL(url).pathname}:${range}:${reason}`.replace(/[^A-Za-z0-9]/g, "_");

/**
 * Boot the worker with a mock GL, frame clock and range server. `serve(call)` may return a
 * Response; `call` carries the url, method, lower-cased headers, credentials, redirect and cache.
 */
async function worker(t, { serve, decodeWorkers, scope, requestPort } = {}) {
  const g = gpu({ size: 16384 }), events = [], frames = new Map();
  let serial = 0;
  const self = { location: base, postMessage: (e) => events.push(e) };
  const canvas = new EventTarget();
  let w = 1, h = 1;
  Object.defineProperties(canvas, {
    width: { get: () => w, set: (n) => { w = n; } },
    height: { get: () => h, set: (n) => { h = n; } },
  });
  canvas.getContext = () => g.gl;
  const saved = {};
  for (const [key, value] of Object.entries({ self,
    requestAnimationFrame(fn) { frames.set(++serial, fn); return serial; },
    cancelAnimationFrame(id) { frames.delete(id); },
  })) {
    saved[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { value, configurable: true });
  }
  t.after(async () => {
    canvas.dispatchEvent(new Event("webglcontextlost", { cancelable: true }));
    await sleep(5);
    for (const [key, descriptor] of Object.entries(saved)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
  t.mock.method(performance, "now", () => g.now);
  t.mock.method(performance, "addEventListener", () => {});
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, options = {}) => {
    const headers = Object.fromEntries(Object.entries(options.headers ?? {}).map(([k, v]) => [k.toLowerCase(), v]));
    if (!headers.range && /\.wasm(\?|$)/.test(String(url))) return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    const call = { url: String(url), method: options.method ?? "GET", headers, credentials: options.credentials,
      redirect: options.redirect, cache: options.cache, realm: options.realm };
    calls.push(call);
    const custom = await serve?.(call, options.signal);
    if (custom) return custom;
    const [, a, b] = headers.range.match(/bytes=(\d+)-(\d+)/);
    const start = +a, end = Math.min(+b + 1, tiff.length);
    return new Response(tiff.subarray(start, end), {
      status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}`, ETag: '"scene"' },
    });
  });
  await import(base.href + "?hooks=" + encodeURIComponent(t.name) + Math.random());
  const send = (msg) => self.onmessage({ data: msg });
  const frame = (period = 16) => {
    const copy = [...frames.values()];
    frames.clear();
    g.now += period;
    for (const fn of copy) fn(g.now);
    return copy.length;
  };
  const count = (type) => events.filter((e) => e.type === type).length;
  await send({ type: "init", canvas, deviceProfile: { deviceMemory: 8, hardwareConcurrency: 8 }, decodeWorkers, testHooks: true,
    ...(scope ? { scope, requestPort, workerGen: 1 } : {}) });
  return { events, calls, send, frame, count };
}

/** Render an 8-scene mosaic, answering decoder port requests with real decode workers. */
async function renderMosaic(t, h, { decoderFetch } = {}) {
  const scenes = Array.from({ length: 8 }, (_, i) => ({ url: `${ORIGIN}/scene-${i}.tif` }));
  await h.send({ ...query, type: "nativeMosaic3857", scenes, slowMo: "paced", coldReload: true });
  const strips = [];
  let ports = 0;
  let idle = 0;
  for (let i = 0; i < 4000 && !h.count("done") && !h.count("error"); i++) {
    const before = ports;
    for (const { token } of h.events.filter((e) => e.type === "requestDecodePort").slice(ports)) {
      const { port1, port2 } = new MessageChannel();
      t.after(() => { port1.close(); port2.close(); });
      port1.on("message", (m) => { if (m.type === "strip") strips.push(m.worker); });
      // The decoder realm's own fetch: tagged so the server can tell planner and decoder apart.
      serveDecoder(port2, { fetch: (url, init) => (decoderFetch?.(), globalThis.fetch(url, { ...init, realm: "decoder" })) });
      await h.send({ type: "decodePorts", token, ports: [port1] });
      ports++;
    }
    const ran = h.frame();
    idle = ran || ports > before ? 0 : idle + 1;
    // Yield a real timer tick once microtasks/rAFs go idle so setTimeout backoffs cannot starve the loop.
    await (idle < 8 ? flush() : sleep(1));
  }
  return { done: h.events.find((e) => e.type === "done"), errors: h.events.filter((e) => e.type === "error"), strips, ports };
}

const rangeKey = (c) => `${new URL(c.url).pathname} ${c.headers.range}`;

// ============================================================================================
// 1. Unit: Retry-After, backoff, budget, cooldowns, cancellation (injected time)
// ============================================================================================

const POLICY = normalizeHttp({}, "r");
const NOW = Date.parse("2026-12-16T00:00:00Z");
const R = (status, headers = {}) => new Response(status === 206 ? "x" : null, { status, headers });

/** `authorizedFetch` over a scripted server with an injected clock and recorded sleeps. */
function rig({ script, http = POLICY, secure = false, ...extra }) {
  const calls = [], sleeps = [], prepared = [];
  const queue = [...script];
  const run = (over = {}) => authorizedFetch({
    request: { kind: "raster", url: "https://a.test/x.tif", method: "GET", mode: "range", range: "bytes=0-9" },
    engineHeaders: { Range: "bytes=0-9" }, secure, http, now: () => NOW, rng: () => 0.5,
    fetch: async (url, init) => { calls.push({ url, init }); const next = queue.shift(); return typeof next === "function" ? next() : next; },
    sleep: async (ms, signal) => { sleeps.push(ms); signal?.throwIfAborted(); },
    ...(secure ? {
      prepare: async (r) => { prepared.push({ attempt: r.attempt, reason: r.reason }); return { url: r.url, headers: null, credentials: "omit", expiresAtMs: null, gen: "1" }; },
      refresh: async () => "retry",
    } : {}),
    ...extra, ...over,
  });
  return { run, calls, sleeps, prepared };
}

describe("1. transient throttling (unit)", () => {
  test("Retry-After parsing: seconds, HTTP-date, past date, invalid and hidden", () => {
    assert.equal(parseRetryAfter("3", NOW), 3000);
    assert.equal(parseRetryAfter(" 0 ", NOW), 0);
    assert.equal(parseRetryAfter(new Date(NOW + 4000).toUTCString(), NOW), 4000);
    assert.equal(parseRetryAfter(new Date(NOW - 4000).toUTCString(), NOW), 0);
    for (const bad of ["soon", "-1", "1.5", "", "Wed, 99 Dec 2026 00:00:00 GMT", "12345678901"]) assert.equal(parseRetryAfter(bad, NOW), null, bad);
    assert.equal(parseRetryAfter(null, NOW), null, "a header CORS does not expose");
  });

  test("route policy defaults and validation", () => {
    assert.deepEqual({ ...normalizeHttp(undefined, "p") }, { maxTransientRetries: 2, maxWaitMs: 8000, rangeMode: "compatible", crossOriginIfMatch: false });
    assert.equal(normalizeHttp({}, "p", false).rangeMode, "compatible", "a public route stays compatible");
    assert.equal(normalizeHttp({ maxTransientRetries: 0, maxWaitMs: 0, rangeMode: "compatible", crossOriginIfMatch: true }, "p").crossOriginIfMatch, true);
    for (const bad of [{ maxTransientRetries: 3 }, { maxTransientRetries: 1.5 }, { maxWaitMs: -1 }, { maxWaitMs: Infinity }, { rangeMode: "lax" }, { crossOriginIfMatch: "yes" }, null]) {
      assert.throws(() => normalizeHttp(bad, "p"), TypeError, JSON.stringify(bad));
    }
    const ctx = createRequestContext({ routes: [
      { id: "prot", origin: "https://p.test" },
      { id: "pub", origin: "https://q.test", access: "public", http: { maxTransientRetries: 1 } },
    ] });
    const [prot, pub] = ctx.wire().routes;
    assert.equal(prot.http.rangeMode, "compatible");
    assert.deepEqual([pub.http.maxTransientRetries, pub.http.rangeMode], [1, "compatible"]);
    assert.throws(() => createRequestContext({ routes: [{ id: "bad", origin: "https://p.test", http: { maxTransientRetries: 9 } }] }), TypeError);
  });

  test("429 then 206: honors seconds, re-signs after the sleep, and discards the throttled attempt", async () => {
    const discards = [];
    const h = rig({ secure: true, script: [R(429, { "Retry-After": "2" }), R(206)] });
    const resp = await h.run({ onDiscard: (why) => discards.push(why) });
    assert.equal(resp.status, 206);
    assert.deepEqual(h.sleeps, [2000]);
    assert.deepEqual(h.prepared, [{ attempt: 0, reason: "initial" }, { attempt: 1, reason: "retry" }], "transformRequest runs again after the sleep");
    assert.deepEqual(discards, ["throttle"], "the discarded attempt never feeds RTT or throughput estimators");
  });

  test("503 then 206 with an HTTP-date Retry-After", async () => {
    const h = rig({ script: [R(503, { "Retry-After": new Date(NOW + 3000).toUTCString() }), R(206)] });
    assert.equal((await h.run()).status, 206);
    assert.deepEqual(h.sleeps, [3000]);
  });

  test("invalid and hidden Retry-After fall back to capped exponential backoff with full jitter", async () => {
    const h = rig({ script: [R(503, { "Retry-After": "soon" }), R(429), R(206)] });
    assert.equal((await h.run()).status, 206);
    assert.deepEqual(h.sleeps, [125, 250], "floor(rng * min(cap, 250 * 2^n))");
    const capped = rig({ script: [R(503), R(206)], http: normalizeHttp({ maxWaitMs: 40 }, "r") });
    await capped.run();
    assert.deepEqual(capped.sleeps, [20], "backoff never exceeds the remaining wait");
  });

  test("a Retry-After beyond the remaining wait fails with retryAfterMs instead of being shortened", async () => {
    const big = rig({ script: [R(429, { "Retry-After": "60" }), R(206)] });
    await assert.rejects(big.run(), (e) => e.name === "RequestHttpError" && e.code === "rate-limited" && e.status === 429 && e.retryAfterMs === 60000 && e.attempt === 1);
    assert.deepEqual([big.calls.length, big.sleeps], [1, []], "no sleep, no second attempt");
    const sum = rig({ script: [R(503, { "Retry-After": "5" }), R(503, { "Retry-After": "5" }), R(206)] });
    await assert.rejects(sum.run(), (e) => e.code === "unavailable" && e.retryAfterMs === 5000 && e.attempt === 2);
    assert.deepEqual(sum.sleeps, [5000], "the total wait is bounded by maxWaitMs, not per retry");
  });

  test("retries are bounded by the route policy", async () => {
    const h = rig({ script: [R(503), R(503), R(503), R(206)] });
    await assert.rejects(h.run(), (e) => e.code === "unavailable" && e.status === 503 && e.attempt === 3);
    assert.equal(h.calls.length, 3, "1 attempt + 2 retries");
    const one = rig({ script: [R(429), R(429), R(206)], http: normalizeHttp({ maxTransientRetries: 1 }, "r") });
    await assert.rejects(one.run(), (e) => e.code === "rate-limited" && e.attempt === 2);
    const none = rig({ script: [R(429), R(206)], http: normalizeHttp({ maxTransientRetries: 0 }, "r") });
    await assert.rejects(none.run(), (e) => e.code === "rate-limited" && e.attempt === 1);
    assert.deepEqual([none.calls.length, none.sleeps], [1, []]);
  });

  test("one logical read spends at most four physical attempts across refresh, throttling and resume", async () => {
    assert.equal(MAX_ATTEMPTS, 4);
    const h = rig({ secure: true, script: [R(401), R(429), R(503), R(503), R(206)] });
    await assert.rejects(h.run(), (e) => e.code === "unavailable" && e.attempt === 4);
    assert.equal(h.calls.length, 4, "401, 429, 503, 503: never a fifth");
    const used = rig({ script: [R(429), R(206)] });
    await assert.rejects(used.run({ budget: { used: 3, max: 4 } }), (e) => e.code === "rate-limited" && e.attempt === 4);
    assert.deepEqual(used.sleeps, []);
    const spent = rig({ script: [R(206)] });
    await assert.rejects(spent.run({ budget: { used: 4, max: 4 }, request: { kind: "raster", url: "https://a.test/x", method: "GET", mode: "range", reason: "resume" } }),
      (e) => e.code === "truncated" && e.phase === "resume");
    assert.equal(spent.calls.length, 0, "an exhausted budget never touches the network");
  });

  test("never retried: 404, 412, 416, POST, speculative reads and changed pins", async () => {
    for (const status of [404, 412, 416, 200, 500]) {
      const h = rig({ script: [R(status), R(206)] });
      assert.equal((await h.run()).status, status);
      assert.deepEqual([h.calls.length, h.sleeps], [1, []], String(status));
    }
    const post = rig({ script: [R(503), R(206)] });
    await assert.rejects(post.run({ request: { kind: "stac-search", url: "https://a.test/search", method: "POST", mode: "json", body: "{}" }, init: { body: "{}" } }),
      (e) => e.code === "unavailable" && e.attempt === 1);
    assert.equal(post.calls.length, 1);
    const spec = rig({ script: [R(503), R(206)] });
    await assert.rejects(spec.run({ http: null }), (e) => e.code === "unavailable");
    assert.equal(spec.calls.length, 1, "speculative / unconfigured reads keep one attempt");
    const head = rig({ script: [R(503), R(200)] });
    assert.equal((await head.run({ request: { kind: "raster", url: "https://a.test/x", method: "HEAD", mode: "head" } })).status, 200);
  });

  test("a sleeping retry is cancellable and leaves no further attempt", async () => {
    const calls = [];
    const ctrl = new AbortController();
    const started = performance.now();
    const pending = authorizedFetch({
      request: { kind: "raster", url: "https://a.test/x", method: "GET", mode: "range" }, secure: false,
      http: normalizeHttp({ maxWaitMs: 60000 }, "r"), signal: ctrl.signal,
      fetch: async () => { calls.push(1); return R(429, { "Retry-After": "30" }); },
    });
    await sleep(15);
    ctrl.abort(new DOMException("cancelled", "AbortError"));
    await assert.rejects(pending, (e) => e.name === "AbortError");
    assert.ok(performance.now() - started < 2000, "did not wait out Retry-After");
    assert.equal(calls.length, 1);
  });

  test("a 429/503 cooldown is shared per origin: followers wait, other origins do not", async () => {
    let clock = NOW;
    const cooldowns = new OriginCooldowns(() => clock);
    const gates = [];
    const sleeps = [];
    const sleepFn = (ms) => { sleeps.push(ms); return new Promise((resolve) => gates.push(resolve)); };
    const first = [R(429, { "Retry-After": "2" }), R(206)];
    const mk = (url, script) => authorizedFetch({
      request: { kind: "raster", url, method: "GET", mode: "range" }, secure: false, http: POLICY, cooldowns,
      now: () => clock, sleep: sleepFn, fetch: async () => script.shift(),
    });
    const a1 = mk("https://a.test/1", first);
    await flush();
    assert.deepEqual(sleeps, [2000]);
    const a2Script = [R(206)];
    const a2 = mk("https://a.test/2", a2Script);
    const b1 = await mk("https://b.test/1", [R(206)]);
    assert.equal(b1.status, 206, "another origin is not stalled");
    await flush();
    assert.deepEqual(sleeps, [2000, 2000], "a follower on the same origin waits out the cooldown first");
    assert.equal(a2Script.length, 1, "...without sending a request");
    clock += 2000;
    gates.splice(0).forEach((open) => open());
    assert.equal((await a1).status, 206);
    assert.equal((await a2).status, 206);
  });

  test("a cooldown longer than the remaining wait fails fast with retryAfterMs", async () => {
    const cooldowns = new OriginCooldowns(() => NOW);
    cooldowns.note("https://a.test", NOW + 30000, 503);
    const h = rig({ script: [R(206)], cooldowns });
    await assert.rejects(h.run(), (e) => e.code === "unavailable" && e.retryAfterMs === 30000);
    assert.equal(h.calls.length, 0);
  });

  /** A controlled clock whose sleeps advance it. */
  const clocked = () => {
    const c = { t: NOW, sleeps: [] };
    c.now = () => c.t;
    c.sleep = async (ms, signal) => { c.sleeps.push(ms); c.t += ms; signal?.throwIfAborted(); };
    return c;
  };
  const RESUME = { kind: "raster", url: "https://a.test/x.tif", method: "GET", mode: "range", range: "bytes=5-9", reason: "resume" };

  test("the initial read and its suffix resume share one retry count and one wait allowance", async () => {
    const http = normalizeHttp({ maxTransientRetries: 1, maxWaitMs: 1500 }, "r");
    const c = clocked();
    const budget = { used: 0, max: MAX_ATTEMPTS };
    const h = rig({ script: [R(429, { "Retry-After": "1" }), R(206), R(503), R(206)], http, budget,
      cooldowns: new OriginCooldowns(c.now), now: c.now, sleep: c.sleep });
    assert.equal((await h.run()).status, 206);
    assert.deepEqual([c.sleeps, budget.used, budget.transient, budget.waited], [[1000], 2, 1, 1000]);
    await assert.rejects(h.run({ request: RESUME }), (e) => e.code === "unavailable" && e.status === 503 && e.attempt === 3);
    assert.equal(h.calls.length, 3, "the initial 429 spent the only retry: the resume's 503 is final");
    assert.deepEqual(c.sleeps, [1000], "and no further wait");

    // With retries left, the resume still has only the remaining 500 ms of the 1500 ms allowance.
    const two = normalizeHttp({ maxTransientRetries: 2, maxWaitMs: 1500 }, "r");
    const c2 = clocked();
    const b2 = { used: 0, max: MAX_ATTEMPTS };
    const h2 = rig({ script: [R(429, { "Retry-After": "1" }), R(206), R(503, { "Retry-After": "1" }), R(206)], http: two, budget: b2,
      now: c2.now, sleep: c2.sleep });
    assert.equal((await h2.run()).status, 206);
    await assert.rejects(h2.run({ request: RESUME }), (e) => e.code === "unavailable" && e.retryAfterMs === 1000 && e.attempt === 3);
    assert.deepEqual([c2.sleeps, h2.calls.length], [[1000], 3], "a 1 s Retry-After exceeds the 500 ms left: fail, never shorten");
    const c3 = clocked();
    const h3 = rig({ script: [R(429, { "Retry-After": "1" }), R(206), R(503), R(206)], http: two, budget: { used: 0, max: MAX_ATTEMPTS },
      now: c3.now, sleep: c3.sleep });
    await h3.run();
    assert.equal((await h3.run({ request: RESUME })).status, 206);
    assert.deepEqual(c3.sleeps, [1000, 250], "the resume's backoff is capped by the shared remaining wait");
  });

  test("the initial read and its suffix resume share one refresh", async () => {
    let refreshes = 0;
    const budget = { used: 0, max: MAX_ATTEMPTS };
    const h = rig({ secure: true, script: [R(401), R(206), R(401), R(206)], budget, refresh: async () => { refreshes++; return "retry"; } });
    assert.equal((await h.run()).status, 206);
    await assert.rejects(h.run({ request: RESUME }), (e) => e.name === "RequestAuthError" && e.status === 401 && e.attempt === 3);
    assert.deepEqual([refreshes, h.calls.length], [1, 3]);
  });

  test("an exhausted wait allowance fails instead of spinning zero-delay retries", async () => {
    const zero = rig({ script: [R(503), R(503), R(206)], http: normalizeHttp({ maxWaitMs: 0 }, "r") });
    await assert.rejects(zero.run(), (e) => e.code === "unavailable" && e.attempt === 1);
    assert.deepEqual([zero.calls.length, zero.sleeps], [1, []]);
    const spent = rig({ script: [R(503, { "Retry-After": "1" }), R(503), R(206)], http: normalizeHttp({ maxWaitMs: 1000 }, "r") });
    await assert.rejects(spent.run(), (e) => e.code === "unavailable" && e.attempt === 2);
    assert.deepEqual([spent.calls.length, spent.sleeps], [2, [1000]]);
    const now = rig({ script: [R(503, { "Retry-After": "0" }), R(206)], http: normalizeHttp({ maxWaitMs: 0 }, "r") });
    assert.equal((await now.run()).status, 206, "an explicit Retry-After: 0 still retries");
  });

  test("a sleeping follower rechecks the cooldown after every wake: an extension is waited out or fails fast", async () => {
    let clock = NOW;
    const cooldowns = new OriginCooldowns(() => clock);
    const gates = [], sleeps = [], calls = [];
    const sleepFn = (ms) => { sleeps.push(ms); return new Promise((resolve) => gates.push(resolve)); };
    const wake = async (ms) => { clock += ms; gates.splice(0).forEach((open) => open()); await flush(); };
    const mk = (http) => authorizedFetch({
      request: { kind: "raster", url: "https://a.test/x", method: "GET", mode: "range" }, secure: false, http, cooldowns,
      now: () => clock, sleep: sleepFn, fetch: async () => { calls.push(1); return R(206); },
    });
    cooldowns.note("https://a.test", NOW + 1000, 429);
    const follower = mk(POLICY);
    await flush();
    assert.deepEqual(sleeps, [1000]);
    cooldowns.note("https://a.test", NOW + 3000, 503); // another read was throttled meanwhile
    await wake(1000);
    assert.deepEqual(sleeps, [1000, 2000], "woke, saw the extension and slept again");
    assert.equal(calls.length, 0, "never dispatched early");
    await wake(2000);
    assert.equal((await follower).status, 206);
    assert.equal(calls.length, 1);

    cooldowns.note("https://a.test", clock + 1000, 429);
    const tight = mk(normalizeHttp({ maxWaitMs: 1500 }, "r"));
    const failed = assert.rejects(tight, (e) => e.code === "rate-limited" && e.status === 429 && e.retryAfterMs === 4000);
    await flush();
    assert.deepEqual(sleeps.slice(2), [1000]);
    cooldowns.note("https://a.test", clock + 5000, 429);
    await wake(1000);
    await failed;
    assert.deepEqual([sleeps.length, calls.length], [3, 1], "the extended deadline exceeds the 500 ms left: fail at once");
  });

  test("a 429/503 records its cooldown before failing: a Retry-After: 60 or exhausted retries still pause followers", async () => {
    const c = clocked();
    const cooldowns = new OriginCooldowns(c.now);
    const leader = rig({ script: [R(429, { "Retry-After": "60" })], cooldowns, now: c.now, sleep: c.sleep });
    await assert.rejects(leader.run(), (e) => e.code === "rate-limited" && e.retryAfterMs === 60000);
    assert.deepEqual(cooldowns.remaining("https://a.test"), { ms: 60000, status: 429 }, "recorded although the leader could not wait");
    const follower = rig({ script: [R(206)], cooldowns, now: c.now, sleep: c.sleep });
    await assert.rejects(follower.run(), (e) => e.code === "rate-limited" && e.status === 429 && e.retryAfterMs === 60000);
    assert.deepEqual([follower.calls.length, c.sleeps], [0, []], "the follower never piles on");

    c.t += 60000;
    const busy = rig({ script: [R(503), R(503), R(503)], cooldowns, now: c.now, sleep: c.sleep });
    await assert.rejects(busy.run(), (e) => e.code === "unavailable" && e.attempt === 3);
    assert.deepEqual(c.sleeps, [125, 250]);
    assert.deepEqual(cooldowns.remaining("https://a.test"), { ms: 500, status: 503 }, "the final 503's backoff is recorded too");
  });

  test("one RequestContext shares cooldowns between caller-thread reads and every attached planner", async (t) => {
    const ctx = createRequestContext({ routes: [
      { id: "a", origin: "https://a.test", access: "public", http: { maxWaitMs: 1000 } },
      { id: "b", origin: "https://b.test", access: "public", http: { maxWaitMs: 1000 } },
    ] });
    const agents = [];
    t.after(() => { for (const a of agents) a.close(); return ctx.close(); });
    const attach = (workerGen) => {
      const { port } = ctx.openBroker({ workerGen });
      const agent = new RequestAgent({ scope: ctx.wire(), port, workerGen });
      agents.push(agent);
      return agent;
    };
    const p1 = attach(1);
    let calls = 0;
    const read = ctx.fetcher("parquet-range", async () => { calls++; return R(429, { "Retry-After": "60" }); });
    await assert.rejects(read("https://a.test/x.parquet", { headers: { Range: "bytes=0-9" } }), (e) => e.network?.code === "rate-limited");
    await sleep(20);
    assert.ok(p1.cooldowns.remaining("https://a.test").ms > 59000, "an attached planner hears a caller-thread cooldown");
    const p2 = attach(2);
    await sleep(20);
    assert.ok(p2.cooldowns.remaining("https://a.test").ms > 59000, "a planner attached later starts with it");

    // A planner (or one of its decoders) is throttled: the caller thread and the other planner pause too.
    p1.serveDecoder({ op: "cooldown", origin: "https://b.test", until: Date.now() + 60000, status: 503 }, () => {}, {});
    await sleep(20);
    assert.equal(p2.cooldowns.remaining("https://b.test").status, 503);
    await assert.rejects(read("https://b.test/y.parquet", { headers: { Range: "bytes=0-9" } }),
      (e) => e.network?.code === "unavailable" && e.network.retryAfterMs > 59000);
    assert.equal(calls, 1, "the caller-thread read waited on the planner's cooldown instead of piling on");
  });
});

// ============================================================================================
// 2. Unit: pre-Rust classification, range policy and typed diagnostics
// ============================================================================================

function interruptedPart(extra = {}) {
  let sent = false;
  const body = new ReadableStream({
    pull(controller) {
      if (!sent) { sent = true; controller.enqueue(new Uint8Array([1, 2, 3, 4])); } else controller.error(new TypeError("network error"));
    },
  });
  return new Response(body, { status: 206, headers: { "Content-Range": "bytes 0-9/100", "Content-Length": "10", ETag: '"v1"', ...extra } });
}

async function drainReader(resumeResponse) {
  const response = interruptedPart();
  const initial = responseHeaders(response, 7n, 0n, 9n);
  const changed = [];
  const read = rangeReader(response, initial, new AbortController().signal, {
    read: (reader) => reader.read(), resume: async () => resumeResponse, changed: (h) => changed.push(h),
  });
  const out = [];
  for (;;) { const part = await read(); if (part.done) break; out.push(part.value.byteLength); }
  return { out, changed };
}

describe("2. classification before the engine hears of a response (unit)", () => {
  for (const [status, code] of [[503, "unavailable"], [403, "forbidden"], [401, "unauthorized"], [429, "rate-limited"]]) {
    test(`a ${status} without a validator on a pinned object is ${code}, never a source change`, async () => {
      const changed = [];
      const response = interruptedPart();
      const initial = responseHeaders(response, 7n, 0n, 9n);
      const read = rangeReader(response, initial, new AbortController().signal, {
        read: (reader) => reader.read(), changed: (h) => changed.push(h),
        resume: async () => new Response("denied", { status, headers: { "Retry-After": "7" } }),
      });
      assert.equal((await read()).value.byteLength, 4);
      await assert.rejects(read(), (e) => e.name === "RequestHttpError" && e.code === code && e.status === status &&
        e.phase === "resume" && e.retryAfterMs === 7000);
      assert.deepEqual(changed, [], "the engine is never told the object changed");
    });
  }

  test("a changed validator on the resume is source-changed; a 200 or 416 is range-ignored / range-unavailable", async () => {
    for (const [resume, code] of [
      [() => new Response("x", { status: 206, headers: { "Content-Range": "bytes 4-9/100", ETag: '"v2"', "Content-Length": "6" } }), "source-changed"],
      [() => new Response("x", { status: 412 }), "source-changed"],
      [() => new Response("x", { status: 200 }), "range-ignored"],
      [() => new Response(null, { status: 416 }), "range-unavailable"],
    ]) {
      const response = interruptedPart();
      const initial = responseHeaders(response, 7n, 0n, 9n);
      const read = rangeReader(response, initial, new AbortController().signal, { read: (r) => r.read(), resume: async () => resume(), changed() {} });
      await read();
      await assert.rejects(read(), (e) => e.code === code && e.phase === "resume", code);
    }
  });

  test("a good resume continues the body", async () => {
    const tail = new Response(new Uint8Array(6), { status: 206, headers: { "Content-Range": "bytes 4-9/100", ETag: '"v1"', "Content-Length": "6" } });
    assert.deepEqual((await drainReader(tail)).out, [4, 6]);
  });

  test("strict range mode refuses a 206 whose Content-Range CORS hid; compatible accepts the full body", () => {
    const hidden = { status: 206, type: "cors", headers: new Headers({ ETag: '"a"' }) };
    assert.equal(responseHeaders(hidden, 1n, 0n, 9n).crEnd, 9n);
    assert.throws(() => responseHeaders(hidden, 1n, 0n, 9n, { strictRange: true }),
      (e) => e.name === "RequestHttpError" && e.code === "range-invalid" && e.status === 206);
    assert.throws(() => responseHeaders({ status: 206, type: "basic", headers: new Headers({ "Content-Range": "bytes 5-2/9" }) }, 1n, 0n, 9n),
      (e) => e.code === "range-invalid");
  });

  test("requestErrorFor: opaque TypeError is network-or-cors with no guessed status; everything is redacted", () => {
    const ctx = { requestId: "rq1", kind: "raster", phase: "headers", method: "GET", attempt: 1, origin: "https://a.test", sourceRef: "[protected]" };
    const net = requestErrorFor(new TypeError("Failed to fetch https://a.test/x.tif?X-Amz-Signature=SECRET"), ctx);
    assert.equal(net.code, "network-or-cors");
    assert.ok(!("status" in net) && !("retryAfterMs" in net));
    assert.ok(!JSON.stringify(net).includes("SECRET") && !JSON.stringify(net).includes("x.tif"));
    assert.deepEqual(Object.keys(net).sort(), ["attempt", "code", "kind", "message", "method", "name", "origin", "phase", "requestId", "sourceRef"]);
    const forbidden = requestErrorFor(Object.assign(new RequestAuthError(403), { attempt: 2 }), ctx);
    assert.deepEqual([forbidden.code, forbidden.status, forbidden.attempt], ["forbidden", 403, 2]);
    const timeout = requestErrorFor(Object.assign(new Error("slow"), { name: "TimeoutError", phase: "body" }), ctx);
    assert.deepEqual([timeout.code, timeout.phase], ["timeout", "body"]);
    const prov = requestErrorFor(Object.assign(new Error("boom"), { name: "RequestRejectedError", code: "provider-timeout" }), ctx);
    assert.deepEqual([prov.code, prov.phase], ["provider", "prepare"]);
    assert.equal(requestErrorFor(new DOMException("x", "AbortError"), ctx), null, "cancellations are not network errors");
    assert.equal(requestErrorFor(new Error("decode failed"), ctx), null);
    const resumed = requestErrorFor(new RequestHttpError("unavailable", { status: 503, retryAfterMs: 9000, attempt: 3 }), { ...ctx, phase: "resume" });
    assert.deepEqual([resumed.phase, resumed.retryAfterMs, resumed.attempt], ["resume", 9000, 3]);
  });

  test("catalog reads: the scope fetcher attaches error.network", async () => {
    const ctx = createRequestContext({ routes: [{ id: "stac", origin: "https://stac.test", kinds: ["stac-search"], access: "public" }] });
    const down = ctx.fetcher("stac-search", async () => { throw new TypeError("Failed to fetch"); });
    await assert.rejects(down("https://stac.test/search", { method: "POST", body: "{}" }),
      (e) => e.network?.code === "network-or-cors" && e.network.kind === "stac-search" && e.network.method === "POST" && !("status" in e.network));
    let calls = 0;
    const busy = ctx.fetcher("stac-search", async () => { calls++; return new Response(null, { status: 503, headers: { "Retry-After": "1" } }); });
    await assert.rejects(busy("https://stac.test/search", { method: "POST", body: "{}" }),
      (e) => e.network?.code === "unavailable" && e.network.status === 503 && e.network.retryAfterMs === 1000);
    assert.equal(calls, 1, "a POST is never a transient retry");
  });
});

// ============================================================================================
// 3. Client and MapLibre layer events
// ============================================================================================

const WIRE_ERROR = { name: "RequestError", message: "HTTP 503: service unavailable", code: "unavailable", requestId: "rq1", kind: "raster",
  phase: "headers", method: "GET", status: 503, attempt: 3, retryAfterMs: 9000, origin: "https://a.test", sourceRef: "https://a.test/x.tif", queryId: 4 };

describe("3. requestError events", () => {
  test("client: surfaces the redacted error; a superseded or cancelled render's report is dropped", async () => {
    class W { constructor() { this.posted = []; } postMessage(m) { this.posted.push(m); } terminate() {} emit(d) { this.onmessage?.({ data: d }); } }
    const worker = new W();
    const client = new RastergeistClient({ workerFactory: () => worker });
    const ready = client.init({});
    worker.emit({ type: "ready", renderer: "webgl2" });
    await ready;
    const seen = [];
    client.on("requestError", (e) => seen.push(e));
    client.render({ sources: ["https://a.test/x.tif"], formula: "elev", env: { elev: 0 }, bounds: [0, 0, 100, 100], width: 10, height: 10, ramp: "viridis", vmin: 0, vmax: 1 });
    const { viewportId } = worker.posted.findLast((m) => m.viewportId !== undefined);
    worker.emit({ type: "requestError", viewportId, error: WIRE_ERROR });
    worker.emit({ type: "requestError", viewportId: viewportId - 1, error: { ...WIRE_ERROR, requestId: "stale" } });
    worker.emit({ type: "requestError", error: { ...WIRE_ERROR, requestId: "worker-wide" } });
    assert.deepEqual(seen.map((e) => e.requestId), ["rq1", "worker-wide"]);
    assert.deepEqual(seen[0], WIRE_ERROR);
    client.cancel();
    worker.emit({ type: "requestError", viewportId, error: { ...WIRE_ERROR, requestId: "late" } });
    assert.deepEqual(seen.map((e) => e.requestId), ["rq1", "worker-wide"], "a cancelled render stays quiet");
  });

  test("MapLibre layer: surfaces the redacted error; stale plans are ignored", (t) => {
    const gl = new MockWebGL2();
    const map = new FakeMap({ zoom: 14 });
    map.gl = gl;
    const workers = [];
    const layer = new RastergeistLayer({ id: "cog", url: "https://example.test/dem.tif", range: [0, 4000],
      workerFactory: (url) => { const w = new FakeWorker(url); workers.push(w); return w; } });
    map.layers.push("background", "cog", "labels");
    layer.onAdd(map, gl);
    t.after(() => { if (layer.map) layer.onRemove(map, gl); });
    workers[0].emit({ type: "ready", renderer: "relay" });
    const cam = maplibreMatrix({ lng: 10.5, lat: 45.25, zoom: 14, width: gl.drawingBufferWidth, height: gl.drawingBufferHeight });
    layer.render(gl, cam.matrix);
    layer._plan();
    const plan = workers[0].last("nativeTiles3857");
    assert.ok(plan, "a plan was submitted");
    const seen = [], errors = [];
    layer.on("requestError", (e) => seen.push(e));
    layer.on("error", (e) => errors.push(e));
    workers[0].emit({ type: "requestError", viewportId: plan.viewportId, error: WIRE_ERROR });
    workers[0].emit({ type: "requestError", viewportId: plan.viewportId - 1, error: { ...WIRE_ERROR, requestId: "stale" } });
    assert.deepEqual(seen, [WIRE_ERROR]);
    assert.deepEqual(errors, [], "a diagnostic is not a layer failure");
  });
});

// ============================================================================================
// 4. Worker integration: planner and decoders against a throttling server
// ============================================================================================

const scene = (c) => new URL(c.url).pathname;
/** A slow planner leaves the 8-scene mosaic's reads to the pooled decoders. */
const slowPlanner = (serve) => async (c) => {
  if (c.realm !== "decoder") await sleep(3);
  return serve?.(c);
};
const requestErrors = (h) => h.events.filter((e) => e.type === "requestError").map((e) => e.error);
const scope = (http) => createRequestContext({ routes: [{ id: "tiles", origin: ORIGIN, access: "public", ...(http ? { http } : {}) }] });
/** The first read of each scene (per realm) answers `first`; later reads are the normal range server. */
function throttleOnce(first, only) {
  const seen = new Set();
  return (c) => {
    if (only && !only(c)) return;
    const key = `${c.realm} ${rangeKey(c)}`;
    if (seen.has(key)) return;
    seen.add(key);
    return first();
  };
}

describe("4. worker: throttled mosaics", () => {
  let baseline;
  test("public baseline", async (t) => {
    await t.test("run", async (st) => {
      const h = await worker(st, {});
      const run = await renderMosaic(st, h);
      assert.deepEqual(run.errors, []);
      baseline = { sketch: run.done.sketch, ranges: [...new Set(h.calls.map(rangeKey))].sort() };
    });
    assert.ok(baseline);
  });

  for (const [name, first, maxWaitMs = 8] of [
    ["429 then 206 (planner)", () => new Response("slow down", { status: 429, headers: { "Retry-After": "0" } })],
    ["503 then 206 with an HTTP-date Retry-After (planner)", () => new Response("busy", { status: 503, headers: { "Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT" } })],
    // Hidden Retry-After uses jittered 0..250 ms backoff: leave headroom above BACKOFF_BASE_MS so
    // concurrent reads extending the shared origin cooldown under CI scheduling skew never trip maxWaitMs.
    ["503 then 206 with hidden Retry-After (planner)", () => new Response("busy", { status: 503 }), 600],
  ]) {
    test(name, async (t) => {
      const ctx = scope({ maxWaitMs });
      const h = await worker(t, { decodeWorkers: 0, scope: ctx.wire(), serve: throttleOnce(first) });
      const run = await renderMosaic(t, h);
      assert.deepEqual(run.errors, []);
      assert.ok(run.done, "every throttled read recovered");
      assert.deepEqual(run.done.sketch, baseline.sketch, "identical pixels");
      assert.deepEqual([...new Set(h.calls.map(rangeKey))].sort(), baseline.ranges, "identical ranges");
      assert.ok(h.calls.length >= 2 * baseline.ranges.length, "each read was sent twice");
      assert.deepEqual(requestErrors(h), []);
    });
  }

  test("429 then 206 in the pooled decoders: retried there, cooldown shared with the planner", async (t) => {
    const ctx = scope();
    const h = await worker(t, { scope: ctx.wire(), serve: slowPlanner(throttleOnce(() => new Response("slow", { status: 429, headers: { "Retry-After": "0" } }), (c) => c.realm === "decoder")) });
    const run = await renderMosaic(t, h);
    assert.deepEqual(run.errors, []);
    assert.ok(run.done && run.strips.length > 0, "decoders delivered strips");
    const decoderCalls = h.calls.filter((c) => c.realm === "decoder");
    assert.ok(decoderCalls.length > 0);
    assert.ok(decoderCalls.length >= 2 * new Set(decoderCalls.map(rangeKey)).size, "each decoder read was throttled once, then retried");
    assert.deepEqual(run.done.sketch, baseline.sketch);
    assert.deepEqual(requestErrors(h), []);
  });

  test("a persistent 503 exhausts the policy: typed, redacted requestError with the attempt count; never a source change", async (t) => {
    const ctx = scope({ maxWaitMs: 400 });
    const h = await worker(t, { decodeWorkers: 0, scope: ctx.wire(), serve: (c) => scene(c) === "/scene-0.tif" ? new Response(`busy ${SECRET}`, { status: 503, headers: { "Retry-After": "0" } }) : undefined });
    await renderMosaic(t, h);
    const errs = requestErrors(h);
    assert.ok(errs.length > 0, "a requestError was reported");
    for (const e of errs) {
      assert.deepEqual([e.name, e.code, e.status, e.attempt, e.kind, e.method], ["RequestError", "unavailable", 503, 3, "raster", "GET"]);
      assert.equal(e.origin, ORIGIN);
      assert.match(e.requestId, /^rq\d+$/);
      assert.equal(e.sourceRef, `${ORIGIN}/scene-0.tif`);
    }
    assert.equal(h.calls.filter((c) => scene(c) === "/scene-0.tif").length, 3 * errs.length, "1 attempt + 2 retries per read");
    const wire = JSON.stringify(h.events, (_, v) => typeof v === "bigint" ? String(v) : v);
    assert.ok(!wire.includes(SECRET), "the response body never leaves the worker");
    assert.ok(!errs.some((e) => e.code === "source-changed") && !/changed|replaced/i.test(h.events.filter((e) => e.type === "error").map((e) => e.message).join()));
  });

  test("unconfigured reads keep a single attempt (and still report the typed cause)", async (t) => {
    const h = await worker(t, { decodeWorkers: 0, serve: (c) => scene(c) === "/scene-0.tif" ? new Response("busy", { status: 503 }) : undefined });
    await renderMosaic(t, h);
    const errs = requestErrors(h);
    assert.ok(errs.length > 0);
    assert.ok(errs.every((e) => e.code === "unavailable" && e.attempt === 1));
    assert.equal(h.calls.filter((c) => scene(c) === "/scene-0.tif").length, errs.length, "no retry without a configured route");
  });

  test("a pooled decoder's persistent 429 is forwarded through the planner", async (t) => {
    const ctx = scope({ maxTransientRetries: 1, maxWaitMs: 400 });
    const h = await worker(t, { scope: ctx.wire(), serve: slowPlanner((c) => c.realm === "decoder" && scene(c) === "/scene-3.tif" ? new Response("no", { status: 429, headers: { "Retry-After": "0" } }) : undefined) });
    await renderMosaic(t, h);
    const errs = requestErrors(h);
    assert.ok(errs.some((e) => e.code === "rate-limited" && e.status === 429 && e.attempt === 2 && e.sourceRef === `${ORIGIN}/scene-3.tif`),
      JSON.stringify(errs));
  });

  test("an opaque Fetch TypeError is network-or-cors and never gets a status", async (t) => {
    const ctx = scope();
    const h = await worker(t, { decodeWorkers: 0, scope: ctx.wire(), serve: (c) => { if (scene(c) === "/scene-1.tif") throw new TypeError("Failed to fetch"); } });
    await renderMosaic(t, h);
    const errs = requestErrors(h);
    assert.ok(errs.length > 0);
    for (const e of errs) {
      assert.equal(e.code, "network-or-cors");
      assert.ok(!("status" in e), "no invented HTTP status");
      assert.equal(e.attempt, 1, "a network failure is not a transient retry");
    }
    assert.equal(h.calls.filter((c) => scene(c) === "/scene-1.tif").length, errs.length);
  });

  test("a 200 to a range request is range-ignored; a 416 is range-unavailable", async (t) => {
    for (const [status, code, body] of [[200, "range-ignored", tiff], [416, "range-unavailable", null]]) {
      await t.test(code, async (st) => {
        const ctx = scope();
        const h = await worker(st, { decodeWorkers: 0, scope: ctx.wire(), serve: (c) => scene(c) === "/scene-0.tif" ? new Response(body, { status }) : undefined });
        await renderMosaic(st, h);
        const errs = requestErrors(h);
        assert.ok(errs.some((e) => e.code === code && e.status === status && e.phase === "headers"), JSON.stringify(errs));
      });
    }
  });

  test("strict range mode rejects a 206 without a visible Content-Range", async (t) => {
    const ctx = scope({ rangeMode: "strict" });
    const h = await worker(t, { decodeWorkers: 0, scope: ctx.wire(), serve: (c) => {
      if (scene(c) !== "/scene-0.tif") return;
      const [, a, b] = c.headers.range.match(/bytes=(\d+)-(\d+)/);
      return new Response(tiff.subarray(+a, +b + 1), { status: 206, headers: { ETag: '"scene"' } });
    } });
    await renderMosaic(t, h);
    assert.ok(requestErrors(h).some((e) => e.code === "range-invalid" && e.status === 206));
  });
});
