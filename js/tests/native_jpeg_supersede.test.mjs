// A replacement render, and a hung codec, must not strand a tile the browser is decoding.
// Shipped worker and WASM; only fetch, GL and ImageDecoder are mocked.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { gpu } from "./gl_mock.mjs";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const source = await readFile(workerUrl, "utf8");
const { Abi, POLL } = await import(new URL(source.match(/import \{[^}]*Abi[^}]*\} from "([^"]+)"/)[1], workerUrl));
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", workerUrl));
const seed = await readFile(new URL("./fixtures/jpeg-tables.tif", import.meta.url));

// 16 px YCbCr tiles in EPSG:3857, one metre per pixel, all sharing the fixture's JPEG stream.
// The tiles start past the header probe, so each needs its own planner GET.
function jpegTiff(across, down) {
  const from = new DataView(seed.buffer, seed.byteOffset, seed.length), tags = new Map();
  for (let i = 0, p = 10; i < from.getUint16(8, true); i++, p += 12) {
    tags.set(from.getUint16(p, true), { type: from.getUint16(p + 2, true), count: from.getUint32(p + 4, true), at: p + 8 });
  }
  const long = (id) => from.getUint32(tags.get(id).at, true);
  const n = across * down, len = long(325), jpeg = seed.subarray(long(324), long(324) + len);
  const base = 1 << 18, out = new Uint8Array(base + n * len), to = new DataView(out.buffer);
  out.set(seed);
  const offsets = 1024, counts = offsets + 4 * n;
  const set = (id, value, count = 1) => {
    const { at } = tags.get(id);
    to.setUint16(at - 6, 4, true); to.setUint32(at - 4, count, true); to.setUint32(at, value, true);
  };
  set(256, 16 * across); set(257, 16 * down); set(324, offsets, n); set(325, counts, n);
  for (let i = 0; i < n; i++) {
    to.setUint32(offsets + 4 * i, base + i * len, true);
    to.setUint32(counts + 4 * i, len, true);
    out.set(jpeg, base + i * len);
  }
  to.setFloat64(from.getUint32(tags.get(33922).at, true) + 32, 16 * down, true);
  return out;
}

async function setup(t, { across = 2, down = 1, corrupt = false } = {}) {
  const tiff = jpegTiff(across, down), events = [], decodes = [], strips = [];
  // Most of the first tile, from its JPEG header on.
  if (corrupt) tiff.fill(0xff, (1 << 18) + 40, (1 << 18) + 200);
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "http/1.1" }]);
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    }
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/).map(Number);
    const end = Math.min(last + 1, tiff.length);
    return new Response(tiff.slice(start, end), {
      status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` },
    });
  });
  const commit = Abi.prototype.ingestRows;
  t.mock.method(Abi.prototype, "ingestRows", function (m, bytes) {
    strips.push(m.epoch);
    return commit.call(this, m, bytes);
  });
  const prior = Object.getOwnPropertyDescriptor(globalThis, "ImageDecoder");
  globalThis.ImageDecoder = class {
    decode() {
      const task = Promise.withResolvers();
      decodes.push({
        closed: () => this.isClosed === true,
        finish: () => task.resolve({ image: {
          format: "RGBA", codedWidth: 16, codedHeight: 16,
          async copyTo(dst) { dst.fill(200); }, close() {},
        } }),
      });
      return task.promise;
    }
    close() { this.isClosed = true; }
  };
  const scope = { location: workerUrl, postMessage: (msg) => events.push(msg) };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = () => 1;
  await import(`${workerUrl}?test=${encodeURIComponent(t.name)}`);
  const send = (msg) => scope.onmessage({ data: msg });
  t.after(async () => {
    await send({ type: "cancel" });
    scope.postMessage = () => {};
    if (prior) Object.defineProperty(globalThis, "ImageDecoder", prior);
    else delete globalThis.ImageDecoder;
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  await send({ type: "init", canvas: { getContext: () => gpu().gl, addEventListener() {} }, testHooks: true, decodeWorkers: 0,
    decoders: { jpeg: "native" } });
  const view = (type, viewportId, bounds, extra) => send({
    type, viewportId, bounds, width: 64, height: 32, sources: ["https://tiles.s3.amazonaws.com/jpeg.tif"],
    irBytes: compileFormula("b0", { b0: 0 }), arenaBytes: 1 << 24, bandRows: 16, vmin: 0, vmax: 255, rampKind: 0,
    slowMo: "off", ...extra,
  });
  const until = async (ready, what) => {
    for (let i = 0; i < 400; i++) {
      if (ready()) return;
      await sleep(5);
    }
    const log = [];
    scope.postMessage = (msg) => log.push(msg);
    await send({ type: "runLog" });
    scope.postMessage = (msg) => events.push(msg);
    assert.fail(`${what}: ${decodes.length} decodes, run ${JSON.stringify(log.find((m) => m.type === "runLog")?.current)}`);
  };
  const done = (viewportId) => events.some((e) => e.type === "done" && e.viewportId === viewportId);
  const errors = () => events.filter((e) => e.type === "error").map((e) => e.message);
  return { send, view, until, done, errors, events, decodes, strips };
}

for (const type of ["nativeTiles3857", "viewport3857"]) {
  test(`${type}: a pan while the browser decodes a JPEG tile still finishes, decoding it once`, async (t) => {
    const h = await setup(t);
    await h.view(type, 1, [0, 0, 32, 16]);
    await h.until(() => h.decodes.length === 2, "both tiles reach the browser");
    await h.view(type, 2, [1, 0, 33, 16]);
    await sleep(20);
    assert.ok(h.decodes.every((d) => !d.closed()), "a replacement keeps the decodes its view shares");
    for (const d of h.decodes) d.finish();
    await h.until(() => h.done(2), "the replacement finishes");
    assert.equal(h.decodes.length, 2);
    assert.deepEqual(h.errors(), []);
  });
}

test("a hard cancel closes the pending decodes and ignores their late results", async (t) => {
  const h = await setup(t);
  await h.view("nativeTiles3857", 1, [0, 0, 32, 16]);
  await h.until(() => h.decodes.length === 2, "both tiles reach the browser");
  await h.view("nativeTiles3857", 2, [1, 0, 33, 16]);
  await h.send({ type: "cancel" });
  const stale = h.decodes.splice(0);
  assert.ok(stale.every((d) => d.closed()), "decodes of superseded runs are cancelled too");
  for (const d of stale) d.finish();
  await sleep(20);
  assert.deepEqual(h.strips, []);
  await h.view("nativeTiles3857", 3, [0, 0, 32, 16]);
  await h.until(() => h.decodes.length === 2, "the tiles are decoded again");
  for (const d of h.decodes) d.finish();
  await h.until(() => h.done(3), "the next render finishes");
  assert.deepEqual(h.errors(), []);
});

test("the arena bounds how many superseded decodes can wait", async (t) => {
  const h = await setup(t, { across: 32, down: 2 });
  const pan = (id) => h.view("viewport3857", id, [64 * id, 0, 64 * id + 64, 32], { arenaBytes: 400_000 });
  await pan(1);
  await h.until(() => h.decodes.length > 0, "tiles reach the browser");
  await sleep(20);
  const full = h.decodes.length;
  for (let id = 2; id < 7; id++) {
    await pan(id);
    await sleep(5);
  }
  assert.ok(full < 8, `${full} tiles fit the arena`);
  assert.equal(h.decodes.length, full, "no decode starts while the arena is full");
  for (const d of h.decodes) d.finish();
  const later = setInterval(() => { for (const d of h.decodes) d.finish(); }, 5);
  t.after(() => clearInterval(later));
  await h.until(() => h.done(6), "the last view finishes");
  assert.deepEqual(h.errors(), []);
});

test("a decode the browser never answers falls back to the WASM decoder", async (t) => {
  const later = globalThis.setTimeout;
  t.mock.method(globalThis, "setTimeout", (fn, ms, ...args) => later(fn, ms === 10_000 ? 30 : ms, ...args));
  const h = await setup(t);
  await h.view("nativeTiles3857", 1, [0, 0, 32, 16]);
  await h.until(() => h.decodes.length === 2, "both tiles reach the browser");
  await h.view("nativeTiles3857", 2, [1, 0, 33, 16]);
  await h.until(() => h.done(2), "the replacement finishes");
  assert.ok(h.decodes.every((d) => d.closed()));
  assert.equal(h.decodes.length, 2);
  assert.deepEqual(h.errors(), []);
});

test("a tile no decoder can read fails the render once, with no unhandled rejection", async (t) => {
  const rejections = [], note = (error) => rejections.push(String(error));
  process.on("unhandledRejection", note);
  t.after(() => process.off("unhandledRejection", note));
  const h = await setup(t, { corrupt: true });
  await h.view("nativeTiles3857", 1, [0, 0, 32, 16]);
  await h.until(() => h.errors().length > 0, "the render reports the tile");
  await sleep(20);
  assert.equal(h.errors().length, 1);
  assert.match(h.errors()[0], /jpeg|codec|decode/i);
  assert.deepEqual(rejections, []);
});

test("a decode handed out while no run is live is not dropped", async (t) => {
  const h = await setup(t);
  await h.view("nativeTiles3857", 1, [0, 0, 32, 16]);
  await h.until(() => h.decodes.length === 2, "both tiles reach the browser");
  for (const d of h.decodes.splice(0)) d.finish();
  await h.until(() => h.done(1), "the render finishes");
  let queued = true;
  const poll = Abi.prototype.poll;
  t.mock.method(Abi.prototype, "poll", function (...args) {
    if (!queued) return poll.apply(this, args);
    queued = false;
    return { code: POLL.externalDecode, key: [9, 0, 0], gen: 1, epoch: this.x.rg_decode_epoch(this.handle),
      blob: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), spec: { width: 16, height: 16, spp: 3, photometric: 6 } };
  });
  await h.send({ type: "prefetchPolicy", enabled: true });
  assert.equal(queued, false);
  await h.until(() => h.decodes.length === 1, "the idle pump starts the decode");
});
