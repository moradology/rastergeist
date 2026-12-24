// Request hooks (#265) through the real Pages worker + WASM engine: static bearer, cookies and
// async signing on planner and pooled decoder reads (identical ranges and pixels), single-flight
// 401 refresh, clean denial, re-signed suffix resumes and signed virtual Zarr child objects.
// Needs the built dist/ bundle (scripts/build-pages.sh). The virtual-Zarr case also needs
// RG_VIRTUAL_WASM (scripts/build-wasm.sh /tmp/virtual.wasm format-virtual-zarr).
// Run: node --test js/tests/request_hooks_worker.test.mjs

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush, setTimeout as sleep } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { serveDecoder } from "../host/decode_worker.js";
import { createRequestContext } from "../host/request_context.js";
import { gpu } from "./gl_mock.mjs";
import { sigV4 } from "./signed_urls.mjs";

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
async function renderMosaic(t, h, { decoderFetch, sceneUrl = (i) => `${ORIGIN}/scene-${i}.tif`, onDecoderMessage } = {}) {
  const scenes = Array.from({ length: 8 }, (_, i) => ({ url: sceneUrl(i) }));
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
      if (onDecoderMessage) port2.on("message", onDecoderMessage);
      // The decoder realm's own fetch: tagged so the server can tell planner and decoder apart.
      serveDecoder(port2, { fetch: (url, init) => (decoderFetch?.(), globalThis.fetch(url, { ...init, realm: "decoder" })) });
      await h.send({ type: "decodePorts", token, ports: [port1] });
      ports++;
    }
    const ran = h.frame();
    idle = ran || ports > before ? 0 : idle + 1;
    // Yield a real timer tick once microtasks/rAFs go idle so setTimeout sleeps cannot starve the loop.
    await (idle < 8 ? flush() : sleep(1));
  }
  return { done: h.events.find((e) => e.type === "done"), errors: h.events.filter((e) => e.type === "error"), strips, ports };
}

const rangeKey = (c) => `${new URL(c.url).pathname} ${c.headers.range}`;

/** Recursively true when `value` holds binary data (a body crossing the broker). */
function holdsBytes(value) {
  if (value instanceof ArrayBuffer || ArrayBuffer.isView(value)) return true;
  if (value && typeof value === "object") return Object.values(value).some(holdsBytes);
  return false;
}

let baseline = null;
/** The same mosaic without any scope (run once, in its own subtest so its worker is torn down). */
async function publicBaseline(t) {
  if (baseline) return baseline;
  await t.test("public baseline", async (st) => {
    const h = await worker(st, {});
    const run = await renderMosaic(st, h);
    assert.deepEqual(run.errors, []);
    assert.ok(run.done);
    baseline = { sketch: run.done.sketch, ranges: h.calls.map(rangeKey).sort() };
  });
  return baseline;
}

test("static bearer + cookies + async signing: planner and pooled decoder reads match the public baseline", async (t) => {
  await publicBaseline(t);
  const signed = [];
  const ctx = createRequestContext({ routes: [{ id: "tiles", origin: ORIGIN, kinds: ["raster"], credentials: "include",
    headers: { Authorization: `Bearer ${SECRET}` },
    transformRequest: async (r) => {
      signed.push({ method: r.method, mode: r.mode, range: r.range, reason: r.reason, kind: r.kind });
      await sleep(1); // an async signer, resolved on this (the caller's) thread
      return { url: `${r.url}?X-Goog-Signature=${sign(r)}`, headers: { "x-goog-date": "20261216T000000Z" }, expiresAtMs: Date.now() + 3600e3 };
    } }] });
  const broker = ctx.openBroker({ workerGen: 1 });
  const fromWorker = [];
  const port = broker.port;
  const post = port.postMessage.bind(port);
  port.postMessage = (m, tr) => { fromWorker.push(m); return post(m, tr); };
  const violations = [];
  let decoderReads = 0;
  const h = await worker(t, { scope: ctx.wire(), requestPort: port, serve(c) {
    const u = new URL(c.url);
    const expect = sign({ method: c.method, url: c.url, range: c.headers.range, reason: "initial" });
    if (u.searchParams.get("X-Goog-Signature") !== expect) violations.push(["signature", c.url, c.headers.range]);
    if (c.headers.authorization !== `Bearer ${SECRET}`) violations.push(["authorization", c.url]);
    if (c.headers["x-goog-date"] !== "20261216T000000Z") violations.push(["patch header", c.url]);
    if (c.credentials !== "include" || c.redirect !== "error" || c.cache !== "no-store") violations.push(["init", c.credentials, c.redirect, c.cache]);
    if (c.realm === "decoder") decoderReads++;
  } });
  const run = await renderMosaic(t, h);
  assert.deepEqual(run.errors, []);
  assert.ok(run.done, "the protected mosaic completes");
  assert.deepEqual(violations, []);
  assert.ok(run.ports > 0 && decoderReads > 0, "pooled decoders read protected ranges through the planner");
  assert.ok(run.strips.length > 0, "decoders emitted strips");
  assert.equal(signed.length, h.calls.length, "every wire request was signed exactly once");
  assert.ok(signed.every((s) => s.kind === "raster" && s.method === "GET" && s.mode === "range" && /^bytes=\d+-\d+$/.test(s.range)));
  assert.deepEqual(run.done.sketch, baseline.sketch, "identical pixels");
  assert.deepEqual(h.calls.map(rangeKey).sort(), baseline.ranges, "identical HTTP ranges");
  assert.ok(fromWorker.length > 0 && fromWorker.every((m) => m.type === "prepare" || m.type === "refresh" || m.type === "cancel"));
  assert.ok(!fromWorker.some(holdsBytes), "no body ever crosses to the caller thread");
  assert.ok(!JSON.stringify(h.events, (_, v) => typeof v === "bigint" ? String(v) : v).includes(SECRET), "no credential in any worker message");
  assert.deepEqual(run.done.fetchedUrls, [], "protected URLs stay out of diagnostics");
  broker.close();
});

test("16+ concurrent stale reads in planner and decoders trigger one refresh; denial settles cleanly", async (t) => {
  await publicBaseline(t);
  let refreshes = 0;
  await t.test("refresh", async (t) => {
  let denied = 0;
  const ctx = createRequestContext({ routes: [{ id: "tiles", origin: ORIGIN, headers: { Authorization: "Bearer old" },
    refresh: async (r, status) => {
      refreshes++;
      assert.equal(status, 401);
      await sleep(5);
      ctx.updateHeaders("tiles", { Authorization: "Bearer new" });
      return "retry";
    } }] });
  const broker = ctx.openBroker({ workerGen: 1 });
  const h = await worker(t, { scope: ctx.wire(), requestPort: broker.port, serve(c) {
    if (c.headers.authorization !== "Bearer new") { denied++; return new Response(`expired ${SECRET}`, { status: 401 }); }
  } });
  const run = await renderMosaic(t, h);
  assert.deepEqual(run.errors, []);
  assert.ok(run.done);
  assert.ok(denied >= 8, `every scene's first read was stale (${denied})`);
  assert.equal(refreshes, 1, "one shared refresh");
  assert.deepEqual(run.done.sketch, baseline.sketch);
  assert.deepEqual(h.calls.filter((c) => c.headers.authorization === "Bearer new").map(rangeKey).sort(), baseline.ranges,
    "each stale read retried individually with its exact range");
  broker.close();
  });

  // A provider that denies: the render fails with a URL-free, body-free error and nothing loops.
  await t.test("denial", async (t) => {
  const ctx2 = createRequestContext({ routes: [{ id: "tiles", origin: ORIGIN, headers: { Authorization: "Bearer old" },
    refresh: async () => { refreshes++; return "deny"; } }] });
  const broker2 = ctx2.openBroker({ workerGen: 1 });
  refreshes = 0;
  const h2 = await worker(t, { decodeWorkers: 0, scope: ctx2.wire(), requestPort: broker2.port,
    serve: () => new Response(`expired ${SECRET}`, { status: 401 }) });
  await h2.send({ ...query, type: "nativeTiles3857", sources: [`${ORIGIN}/scene-0.tif`] });
  for (let i = 0; i < 500 && !h2.count("error") && !h2.count("done"); i++) { await flush(); h2.frame(); }
  const error = h2.events.find((e) => e.type === "error");
  assert.ok(error, "the denial fails the render");
  assert.match(error.message, /401/);
  assert.ok(!error.message.includes("test.invalid") && !error.message.includes(SECRET), error.message);
  assert.equal(h2.calls.length, 1, "a denied read is never replayed (or sent anonymously)");
  assert.equal(refreshes, 1);
  broker2.close();
  });
});

test("a suffix resume is signed for its exact range and If-Match", async (t) => {
  const signed = [];
  const ctx = createRequestContext({ routes: [{ id: "tiles", origin: ORIGIN,
    transformRequest: (r) => { signed.push({ range: r.range, ifMatch: r.ifMatch, reason: r.reason }); return { url: `${r.url}?sig=${sign(r)}` }; } }] });
  const broker = ctx.openBroker({ workerGen: 1 });
  let broken = null;
  const h = await worker(t, { decodeWorkers: 0, scope: ctx.wire(), requestPort: broker.port, serve(c) {
    const [, a, b] = c.headers.range.match(/bytes=(\d+)-(\d+)/);
    const start = +a, end = Math.min(+b + 1, tiff.length);
    if (end - start > 512 && !broken) {
      broken = { start, end };
      const body = tiff.subarray(start, end);
      // Headers, 256 bytes, then a dropped connection: the reader resumes the suffix.
      let pulls = 0;
      return new Response(new ReadableStream({
        start(ctl) { ctl.enqueue(body.subarray(0, 256)); },
        pull(ctl) { if (pulls++) ctl.error(new TypeError("connection reset")); },
      }),
        { status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}`, ETag: '"scene"' } });
    }
  } });
  await h.send({ ...query, type: "nativeTiles3857", sources: [`${ORIGIN}/seam.tif`] });
  for (let i = 0; i < 1000 && !h.count("done") && !h.count("error"); i++) { await flush(); h.frame(); }
  assert.deepEqual(h.events.filter((e) => e.type === "error"), []);
  assert.ok(broken, "a body was interrupted: " + JSON.stringify(h.calls.map((c) => c.headers.range)));
  const suffix = `bytes=${broken.start + 256}-${broken.end - 1}`;
  const resume = signed.find((s) => s.reason === "resume");
  assert.deepEqual(resume, { range: suffix, ifMatch: '"scene"', reason: "resume" }, "the resume is re-signed, never reusing the initial signature");
  const wire = h.calls.find((c) => c.headers.range === suffix);
  assert.equal(new URL(wire.url).searchParams.get("sig"), sign({ method: "GET", url: wire.url, range: suffix, reason: "resume" }));
  assert.equal(wire.headers["if-match"], '"scene"');
  broker.close();
});

test("protected prefetch is opt-in", () => {
  const ctx = createRequestContext({ routes: [{ id: "a", origin: ORIGIN }, { id: "b", origin: "https://b.invalid", prefetch: true }] });
  const routes = ctx.wire().routes;
  assert.deepEqual(routes.map((r) => r.prefetch), [false, true]);
});

test("pooled decoder reads carry the cache identity of the URL they read, without its signature", async (t) => {
  const ctx = createRequestContext({ routes: [{ id: "p", origin: ORIGIN, kinds: ["raster"], cachePartition: "acct" }] });
  const broker = ctx.openBroker({ workerGen: 1 });
  t.after(() => broker.close());
  const h = await worker(t, { scope: ctx.wire(), requestPort: broker.port,
    serve: async () => { await sleep(5); } }); // slow enough for the decoders to come up
  const reads = [];
  const { errors, done } = await renderMosaic(t, h, {
    sceneUrl: (i) => `${ORIGIN}/scene.tif?item=${i}&${sigV4(SECRET)}`,
    onDecoderMessage: (m) => { if (m.scope) reads.push(m); },
  });
  assert.deepEqual(errors, []);
  assert.ok(done);
  assert.ok(new Set(reads.map((m) => m.url)).size > 1, "several items were decoded by the pool");
  for (const { url, scope } of reads) {
    assert.equal(scope.logicalUrl, `${ORIGIN}/scene.tif?item=${new URL(url).searchParams.get("item")}`);
  }
});

test("virtual Zarr children are signed independently, same-origin and never redirected", { skip: !process.env.RG_VIRTUAL_WASM, timeout: 20000 }, async (t) => {
  const bytes = await readFile(process.env.RG_VIRTUAL_WASM);
  const chunk = (b) => {
    const buf = Buffer.alloc(48);
    buf.set([2, 1, 2, 2, 32, 0, 0, 0, 32, 0, 0, 0, 48]);
    for (let i = 0; i < 16; i++) buf.writeUInt16LE(b + i, 16 + 2 * i);
    return buf;
  };
  const manifest = (refB) => JSON.stringify({ version: 1, refs: {
    ".zgroup": '{"zarr_format":2}',
    "temp/.zarray": JSON.stringify({ zarr_format: 2, shape: [8, 8], chunks: [4, 4], dtype: "<u2", order: "C", filters: null,
      compressor: { id: "blosc", cname: "lz4", clevel: 5, shuffle: 1 }, fill_value: 201 }),
    "temp/.zattrs": '{"_ARRAY_DIMENSIONS":["y","x"]}',
    "temp/0.0": ["a.bin", 128, 48],
    "temp/0.1": [refB],
    "temp/1.0": "base64:" + chunk(100).toString("base64"),
  } });
  async function run(tag, refB, onChild) {
    const signed = [], wire = [];
    const ctx = createRequestContext({ routes: [{ id: "store", origin: "https://tiles.test", pathPrefix: "/data", kinds: ["raster", "child"],
      headers: { Authorization: "Bearer store" },
      transformRequest: (r) => { signed.push({ kind: r.kind, parentUrl: r.parentUrl, method: r.method, mode: r.mode, range: r.range ?? null, path: new URL(r.url).pathname });
        return { url: `${r.url}${r.url.includes("?") ? "&" : "?"}sig=${sign(r)}` }; } }] });
    const broker = ctx.openBroker({ workerGen: 1 });
    const terminal = Promise.withResolvers();
    const self = { location: new URL("https://tiles.test/worker.js"), postMessage(msg) {
      if (msg.type === "error") terminal.resolve({ error: msg.message });
      if (msg.type === "done") terminal.resolve({ done: msg });
    } };
    globalThis.self = self;
    globalThis.ImageData = class { constructor(data, w, h) { Object.assign(this, { data, width: w, height: h }); } };
    globalThis.requestAnimationFrame = (f) => setImmediate(() => f(performance.now()));
    t.after(() => { delete globalThis.self; delete globalThis.ImageData; delete globalThis.requestAnimationFrame; broker.close(); });
    t.mock.method(globalThis, "fetch", async (href, opts) => {
      const u = new URL(String(href));
      if (u.pathname.endsWith(".wasm")) return new Response(bytes, { headers: { "Content-Type": "application/wasm" } });
      const headers = Object.fromEntries(Object.entries(opts.headers ?? {}).map(([k, v]) => [k.toLowerCase(), v]));
      wire.push({ url: u.href, method: opts.method, range: headers.range ?? null, auth: headers.authorization, redirect: opts.redirect });
      if (u.pathname === "/data/manifest.json") return new Response(manifest(refB), { headers: { ETag: '"m"' } });
      const custom = onChild?.(u);
      if (custom) return custom;
      if (u.pathname.endsWith("/a.bin")) return new Response(chunk(10), { status: 206, headers: { "Content-Range": "bytes 128-175/192", ETag: '"a"' } });
      return new Response(chunk(50), { headers: { ETag: '"b"' } });
    });
    await import(`../host/worker.js?vz_hooks_${tag}_${Math.random()}`);
    const pixels = new Uint8Array(256);
    const c2d = { fillRect() {}, putImageData({ data, width, height }, x, y) {
      for (let row = 0; row < height; row++) pixels.set(data.subarray(row * width * 4, (row + 1) * width * 4), ((y + row) * 8 + x) * 4);
    } };
    await self.onmessage({ data: { type: "init", canvas: { getContext: (type) => type === "2d" ? c2d : null },
      features: ["format-virtual-zarr"], scope: ctx.wire(), requestPort: broker.port, workerGen: 1 } });
    await self.onmessage({ data: { type: "run", inputs: [{ url: "https://tiles.test/data/manifest.json", sourceKind: "kerchunk", selection: "temp" }],
      irBytes: compileFormula("b0", { b0: 0 }), width: 8, height: 8, arenaBytes: 1 << 24, vmin: 0, vmax: 255, rampKind: 0, slowMo: "off" } });
    return { ...(await terminal.promise), signed, wire, pixels };
  }

  const ok = await run("ok", "b.bin");
  assert.ok(ok.done, ok.error);
  assert.deepEqual(ok.signed.map((s) => [s.kind, s.path, s.method, s.mode, s.range, s.parentUrl ?? null]).sort(), [
    ["child", "/data/a.bin", "GET", "range", "bytes=128-175", "https://tiles.test/data/manifest.json"],
    ["child", "/data/b.bin", "GET", "whole", null, "https://tiles.test/data/manifest.json"],
    ["raster", "/data/manifest.json", "GET", "whole", null, null],
  ].sort(), "the store and each resolved child are signed independently, per exact operation");
  assert.ok(ok.wire.every((w) => w.auth === "Bearer store" && w.redirect === "error" && new URL(w.url).searchParams.has("sig")));
  for (let i = 0; i < 64; i++) {
    const x = i % 8, y = i >> 3, b = y < 4 ? (x < 4 ? 10 : 50) : 100;
    const v = x >= 4 && y >= 4 ? 201 : b + (y % 4) * 4 + (x % 4);
    assert.equal(ok.pixels[i * 4], v, `pixel ${i}`);
  }

  // A child reference to another origin is never fetched, let alone signed.
  const foreign = await run("foreign", "https://evil.test/data/b.bin");
  assert.ok(foreign.error, "a cross-origin child fails the render");
  assert.ok(!foreign.wire.some((w) => w.url.includes("evil.test")));
  assert.ok(!foreign.signed.some((s) => s.path === "/data/b.bin" && s.kind === "child" && s.parentUrl?.includes("evil")));

  // A protected child that redirects is rejected.
  const redirected = await run("redirect", "b.bin", (u) => u.pathname.endsWith("/b.bin")
    ? Object.defineProperty(new Response(chunk(50), { headers: { ETag: '"b"' } }), "redirected", { value: true }) : null);
  assert.ok(redirected.error, "a redirected child fails the render");
  assert.ok(!redirected.error.includes("sig="), redirected.error);
});
