// Cross-wave hardening regressions through the real Pages worker + WASM engine: protected
// route source identity, telemetry and diagnostic redaction. Needs the built dist/ bundle
// (scripts/build-pages.sh).
// Run: node --test js/tests/cross_wave_hardening.test.mjs

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush, setTimeout as sleep } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { createRequestContext } from "../host/request_context.js";
import { gpu } from "./gl_mock.mjs";

const base = new URL("../../dist/host/worker.js", import.meta.url);
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", base));
const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
const bounds = [1016, 1952, 1048, 1984];
const query = { irBytes: compileFormula("b0", { b0: 0 }), bounds, width: 192, height: 192,
  arenaBytes: 16 << 20, bandRows: 4, vmin: 0, vmax: 255, rampKind: 0, resample: 1, mesh: false };
const ORIGIN = "https://test.invalid";
const SECRET = "SENTINEL-cross-wave";

async function worker(t, { serve, scope, requestPort } = {}) {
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
    const call = { url: String(url), method: options.method ?? "GET", headers };
    calls.push(call);
    const custom = await serve?.(call, options.signal);
    if (custom) return custom;
    const [, a, b] = headers.range.match(/bytes=(\d+)-(\d+)/);
    const start = +a, end = Math.min(+b + 1, tiff.length);
    return new Response(tiff.subarray(start, end), {
      status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}`, ETag: '"scene"' },
    });
  });
  await import(base.href + "?hardening=" + encodeURIComponent(t.name) + Math.random());
  const send = (msg) => self.onmessage({ data: msg });
  const frame = (period = 16) => {
    const copy = [...frames.values()];
    frames.clear();
    g.now += period;
    for (const fn of copy) fn(g.now);
    return copy.length;
  };
  const count = (type) => events.filter((e) => e.type === type).length;
  await send({ type: "init", canvas, deviceProfile: { deviceMemory: 8, hardwareConcurrency: 8 }, decodeWorkers: 0, testHooks: true,
    ...(scope ? { scope, requestPort, workerGen: 1 } : {}) });
  return { events, calls, send, frame, count };
}

/** Render `scenes` and pump frames until this render's `done` or `error`. */
async function render(h, scenes, extra = {}) {
  const doneBefore = h.count("done"), errBefore = h.count("error");
  await h.send({ ...query, type: "nativeMosaic3857", scenes: scenes.map((url) => ({ url })), slowMo: "paced", ...extra });
  let idle = 0;
  for (let i = 0; i < 4000 && h.count("done") === doneBefore && h.count("error") === errBefore; i++) {
    idle = h.frame() ? 0 : idle + 1;
    await (idle < 8 ? flush() : sleep(1));
  }
  return { done: h.events.filter((e) => e.type === "done")[doneBefore], errors: h.events.filter((e) => e.type === "error").slice(errBefore) };
}

test("HIGH-1: protected routes ?tenant=red and ?tenant=blue never share an in-memory raster", async (t) => {
  const ctx = createRequestContext({ routes: [
    { id: "red", origin: ORIGIN, match: [/[?&]tenant=red(&|$)/], kinds: ["raster"], cachePartition: "red" },
    { id: "blue", origin: ORIGIN, match: [/[?&]tenant=blue(&|$)/], kinds: ["raster"], cachePartition: "blue" },
  ] });
  const broker = ctx.openBroker({ workerGen: 1 });
  t.after(() => broker.close());
  const h = await worker(t, { scope: ctx.wire(), requestPort: broker.port });
  const red = await render(h, [`${ORIGIN}/scene-0.tif?tenant=red`]);
  assert.deepEqual(red.errors, []);
  assert.ok(red.done, "red rendered");
  assert.ok(h.calls.some((c) => c.url.includes("tenant=red")));
  const blue = await render(h, [`${ORIGIN}/scene-0.tif?tenant=blue`]);
  assert.deepEqual(blue.errors, []);
  assert.ok(blue.done, "blue rendered");
  assert.ok(h.calls.filter((c) => c.url.includes("tenant=blue")).length > 0, "blue fetched its own representation");
  // A rotated signature of the same representation keeps its warm source (no new reads).
  const before = h.calls.length;
  const rotated = await render(h, [`${ORIGIN}/scene-0.tif?tenant=blue&X-Amz-Signature=rot&X-Amz-Date=20261217`]);
  assert.ok(rotated.done);
  assert.equal(h.calls.length, before, "a rotated signature reuses the resident raster");
});

test("MEDIUM-11: a protected HTTP 500 statusText never reaches the terminal worker error", async (t) => {
  const ctx = createRequestContext({ routes: [{ id: "p", origin: ORIGIN, kinds: ["raster"] }] });
  const broker = ctx.openBroker({ workerGen: 1 });
  t.after(() => broker.close());
  const h = await worker(t, { scope: ctx.wire(), requestPort: broker.port,
    serve: () => new Response(`body ${SECRET}`, { status: 500, statusText: `Internal ${SECRET}` }) });
  await render(h, [`${ORIGIN}/scene-0.tif`]);
  const wire = JSON.stringify(h.events, (_, v) => typeof v === "bigint" ? String(v) : v);
  assert.ok(h.count("error") + h.count("requestError") > 0, "the failure is reported");
  assert.ok(!wire.includes(SECRET), "no raw statusText or body in any worker message");
});

test("MEDIUM-6: protected virtual Zarr children stay out of done.fetchedUrls", { skip: !process.env.RG_VIRTUAL_WASM, timeout: 20000 }, async (t) => {
  const bytes = await readFile(process.env.RG_VIRTUAL_WASM);
  const chunk = (b) => {
    const buf = Buffer.alloc(48);
    buf.set([2, 1, 2, 2, 32, 0, 0, 0, 32, 0, 0, 0, 48]);
    for (let i = 0; i < 16; i++) buf.writeUInt16LE(b + i, 16 + 2 * i);
    return buf;
  };
  const manifest = JSON.stringify({ version: 1, refs: {
    ".zgroup": '{"zarr_format":2}',
    "temp/.zarray": JSON.stringify({ zarr_format: 2, shape: [8, 8], chunks: [4, 4], dtype: "<u2", order: "C", filters: null,
      compressor: { id: "blosc", cname: "lz4", clevel: 5, shuffle: 1 }, fill_value: 201 }),
    "temp/.zattrs": '{"_ARRAY_DIMENSIONS":["y","x"]}',
    "temp/0.0": ["a.bin", 128, 48],
    "temp/0.1": ["b.bin"],
  } });
  // A public Kerchunk manifest whose resolved children a protected `kinds: ["child"]` route owns.
  const ctx = createRequestContext({ routes: [{ id: "kids", origin: "https://tiles.test", pathPrefix: "/data", kinds: ["child"],
    transformRequest: (r) => ({ url: `${r.url}${r.url.includes("?") ? "&" : "?"}sig=${SECRET}` }) }] });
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
  const wire = [];
  t.mock.method(globalThis, "fetch", async (href) => {
    const u = new URL(String(href));
    if (u.pathname.endsWith(".wasm")) return new Response(bytes, { headers: { "Content-Type": "application/wasm" } });
    wire.push(u.pathname);
    if (u.pathname === "/data/manifest.json") return new Response(manifest, { headers: { ETag: '"m"' } });
    if (u.pathname.endsWith("/a.bin")) return new Response(chunk(10), { status: 206, headers: { "Content-Range": "bytes 128-175/192", ETag: '"a"' } });
    return new Response(chunk(50), { headers: { ETag: '"b"' } });
  });
  await import(`../host/worker.js?vz_telemetry_${Math.random()}`);
  const c2d = { fillRect() {}, putImageData() {} };
  await self.onmessage({ data: { type: "init", canvas: { getContext: (type) => type === "2d" ? c2d : null },
    features: ["format-virtual-zarr"], scope: ctx.wire(), requestPort: broker.port, workerGen: 1 } });
  await self.onmessage({ data: { type: "run", inputs: [{ url: "https://tiles.test/data/manifest.json", sourceKind: "kerchunk", selection: "temp" }],
    irBytes: compileFormula("b0", { b0: 0 }), width: 8, height: 8, arenaBytes: 1 << 24, vmin: 0, vmax: 255, rampKind: 0, slowMo: "off" } });
  const { done, error } = await terminal.promise;
  assert.ok(done, error);
  assert.ok(wire.includes("/data/a.bin") && wire.includes("/data/b.bin"), "the children were read");
  assert.ok(done.fetchedUrls.includes("https://tiles.test/data/manifest.json"), "the public manifest is still reported");
  assert.ok(!done.fetchedUrls.some((u) => /\.bin/.test(u)), `protected children leaked: ${done.fetchedUrls}`);
});

test("MEDIUM-10: a resumed 412 reports a typed source-changed requestError", async (t) => {
  const ctx = createRequestContext({ routes: [{ id: "tiles", origin: ORIGIN, access: "public" }] });
  let interruptedOnce = false;
  const h = await worker(t, { scope: ctx.wire(), serve: (c) => {
    if (new URL(c.url).pathname !== "/scene-0.tif") return;
    if (c.headers["if-match"]) return new Response(null, { status: 412 });
    const [, a, b] = c.headers.range.match(/bytes=(\d+)-(\d+)/);
    const start = +a, end = Math.min(+b + 1, tiff.length);
    if (interruptedOnce || end - start < 8) return;
    interruptedOnce = true;
    let sent = false;
    const body = new ReadableStream({ pull(ctl) {
      if (!sent) { sent = true; ctl.enqueue(tiff.subarray(start, start + 4)); } else ctl.error(new TypeError("network error"));
    } });
    return new Response(body, { status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}`, ETag: '"scene"' } });
  } });
  await render(h, [`${ORIGIN}/scene-0.tif`]);
  assert.ok(interruptedOnce, "a read was interrupted");
  assert.ok(h.calls.some((c) => c.headers["if-match"]), "the suffix resume was sent");
  const errs = h.events.filter((e) => e.type === "requestError").map((e) => e.error);
  assert.ok(errs.some((e) => e.code === "source-changed" && e.status === 412 && e.phase === "resume"), JSON.stringify(errs));
});
