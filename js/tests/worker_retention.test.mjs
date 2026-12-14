// Drive the Pages worker and its real WASM engine with a byte-addressable TIFF.
// Tests choose when a 206 receives headers, a body chunk, EOF, or a read error.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { gpu } from "./gl_mock.mjs";
import { compileFormula } from "../../dist/host/expr.js";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", workerUrl));
const rawTiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
// Shift IFD-0 and IFD-1 tiles past the 64 KiB header probe so every
// 206 response is RFC-complete while keeping all tile streams controllable.
const tileShift = 65536;
const tiff = new Uint8Array(rawTiff.length + tileShift);
tiff.set(rawTiff, 0);
tiff.set(rawTiff.subarray(418, 8610), 418 + tileShift);
tiff.set(rawTiff.subarray(8882), 8882 + tileShift);
const tiffView = new DataView(tiff.buffer);
for (let i = 0; i < 4; i++) {
  const off = 226 + i * 4;
  tiffView.setUint32(off, tiffView.getUint32(off, true) + tileShift, true);
}
for (let ifd = 8610, n = tiffView.getUint16(ifd, true), i = 0; i < n; i++) {
  const off = ifd + 2 + i * 12;
  if (tiffView.getUint16(off, true) === 324) {
    tiffView.setUint32(off + 8, tiffView.getUint32(off + 8, true) + tileShift, true);
  }
}
// The Pages build versions this import. Spy on the same renderer used by the worker.
const [, rendererPath] = (await readFile(workerUrl, "utf8")).match(/import \{ NativeRenderer \} from "([^"]+)"/);
const { NativeRenderer } = await import(new URL(rendererPath, workerUrl));

// seam_3857.tif has four contiguous 32x32 uint16 tiles starting at byte 418 + tileShift.
const first = 418 + tileShift, tileBytes = 32 * 32 * 2;
const topPair = [1004, 1976, 1056, 1992], left = [1004, 1976, 1024, 1992];
const right = [1040, 1976, 1056, 1992], bottom = [1040, 1944, 1056, 1960];
const all = [1004, 1944, 1056, 1992];
const coarse = [1000, 1936, 1064, 2000];

class RangeRequest {
  constructor(start, end, signal) {
    this.start = this.cursor = start;
    this.end = end;
    this.signal = signal;
    this.headers = Promise.withResolvers();
    const body = new ReadableStream({ start: controller => { this.writer = controller; } });
    this.response = new Response(body, {
      status: 206,
      headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` },
    });
    signal.addEventListener("abort", () => {
      this.headers.reject(signal.reason);
      this.writer.error(signal.reason);
    }, { once: true });
  }

  open() {
    this.headers.resolve(this.response);
  }

  push(bytes) {
    assert.ok(this.cursor + bytes <= this.end);
    this.writer.enqueue(tiff.subarray(this.cursor, this.cursor + bytes));
    this.cursor += bytes;
  }

  finish() {
    this.open();
    if (this.cursor < this.end) this.push(this.end - this.cursor);
    this.writer.close();
    this.closed = true;
  }
}

async function setup(t, { protocol = "http/1.1", slowMo = "off" } = {}) {
  const requests = [], events = [];
  const wallNow = performance.now.bind(performance);
  if (protocol === "http/1.1" && slowMo === "off") {
    // This mock renderer consumes strips synchronously. Give its work zero
    // simulated GPU time so cold JIT or host load cannot close the upload
    // gate halfway through the prefix being tested. Network turns still advance.
    let turnTime;
    t.mock.method(performance, "now", () => {
      if (turnTime === undefined) {
        turnTime = wallNow();
        setImmediate(() => { turnTime = undefined; });
      }
      return turnTime;
    });
  }
  let auto = true;
  const counts = {};
  for (const name of ["upload", "commit", "clear"]) {
    counts[name] = t.mock.method(NativeRenderer.prototype, name).mock;
  }
  // Each imported worker normally owns a separate Performance instance.
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: protocol }]);
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return Promise.resolve(new Response(wasm, { headers: { "Content-Type": "application/wasm" } }));
    }
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const end = Math.min(Number(last) + 1, tiff.length);
    const req = new RangeRequest(Number(start), end, options.signal);
    req.url = String(url);
    req.cache = options.cache;
    requests.push(req);
    if (auto || start === "0") req.finish();
    return req.headers.promise;
  });
  const scope = { location: workerUrl, postMessage: msg => events.push(msg) };
  globalThis.self = scope;
  const frames = [];
  globalThis.requestAnimationFrame = fn => frames.push(fn);
  await import(`${workerUrl}?test=${encodeURIComponent(t.name)}`);
  const send = msg => scope.onmessage({ data: msg });
  t.after(async () => {
    try { await send({ type: "cancel" }); } catch {}
    scope.postMessage = () => {};
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  const driver = gpu();
  const canvas = { getContext: () => driver.gl, addEventListener() {} };
  await send({ type: "init", canvas, testHooks: true, pagedNative: {pageSize: 16} });
  events.length = 0;
  const view = (bounds, extra) => send({
    type: "nativeTiles3857", sources: ["https://tiles.s3.amazonaws.com/seam.tif"],
    irBytes: compileFormula("b0", { b0: 0 }), bounds, width: 128, height: 128,
    arenaBytes: 1 << 24, bandRows: 16, vmin: 0, vmax: 256, rampKind: 0,
    slowMo, sliceMs: 5000, ...extra,
  });
  const done = () => events.filter(e => e.type === "done");
  // Step and paced playback need credits and animation frames. Network modes
  // use the worker's real throttle timers. Finish as soon as the event arrives.
  async function until(predicate) {
    const deadline = wallNow() + 3000;
    while (!predicate()) {
      assert.ok(wallNow() < deadline, JSON.stringify(events));
      if (slowMo === "step") await send({ type: "netStep" });
      for (const frame of frames.splice(0)) frame();
      await new Promise(resolve => setTimeout(resolve, 1));
    }
  }
  await view(coarse, { width: 16, height: 16 });
  await until(() => done().length);
  assert.equal(done().at(-1)?.stats.resolvedIfd, 1, JSON.stringify(events));
  auto = false;

  function active() {
    return requests.filter(r => !r.closed && !r.signal.aborted);
  }
  function onlyRequest(start, length) {
    const matches = active().filter(r => r.start === start && r.end === start + length);
    assert.equal(matches.length, 1, JSON.stringify(active().map(r => [r.start, r.end])));
    return matches[0];
  }
  async function settle() {
    auto = true;
    for (const req of active()) req.finish();
    await flush();
  }
  async function checkIdle() {
    assert.deepEqual(active(), []);
    await send({ type: "readPixels" });
    assert.equal(events.at(-1).type, "pixels");
    assert.equal(events.at(-1).activeControllers, 0);
    assert.deepEqual(events.filter(e => e.type === "error"), []);
  }
  const renderCounts = () => Object.fromEntries(Object.entries(counts).map(([k, v]) => [k, v.callCount()]));
  return { view, send, events, requests, done, active, onlyRequest, settle, checkIdle, renderCounts, until };
}

async function sharedTail(h) {
  await h.view(topPair);
  const range = h.onlyRequest(first, 2 * tileBytes);
  range.open();
  range.push(tileBytes / 2);
  await flush();
  const previous = h.done().length, gets = h.requests.length;
  const uploads = h.renderCounts().upload;
  const views = h.events.filter(e => e.type === "nativeView").length;
  const replacement = h.view(left);
  assert.equal(h.events.filter(e => e.type === "nativeView").length, views + 1,
    "initialized replacement must submit before yielding to queued body reads");
  await replacement;
  assert.equal(h.done().length, previous);
  assert.equal(h.requests.length, gets);
  range.push(tileBytes / 2);
  await flush();
  assert.equal(h.done().length, previous + 1);
  const frame = h.done().at(-1);
  assert.equal(frame.totalBytesIn, tileBytes / 2);
  assert.equal(frame.stats.bytesBlocks, tileBytes / 2);
  assert.equal(frame.httpGets, 0);
  assert.equal(frame.proof.rows, 32);
  // Rust's ledger resumed the superseded view's 16-row prefix (Manifest v3 RESUME): the
  // replacement streamed only the unfinished suffix of the shared tile.
  assert.equal(frame.proof.retainedRows, 16);
  assert.equal(frame.stripBytes, 16 * 32 * 4);
  assert.equal(h.renderCounts().upload - uploads, 1, "WASM emitted only the unfinished suffix");
  assert.deepEqual(h.active(), [range]);
  return range;
}

test("SharedUntil finishes the replacement at the prefix and warms the next tile", async t => {
  const h = await setup(t);
  const tail = await sharedTail(h);
  const before = h.renderCounts();
  tail.finish();
  await flush();
  assert.deepEqual(h.renderCounts(), before);
  await h.view(right);
  const frame = h.done().at(-1);
  assert.equal(frame.httpGets, 0);
  assert.equal(frame.proof.rows, 32);
  assert.ok(h.renderCounts().commit > before.commit);
  await h.checkIdle();
});

for (const reset of ["cancel", "coldReload"]) {
  test(`${reset} aborts both a draining tail and the new foreground GET`, async t => {
    const h = await setup(t);
    const tail = await sharedTail(h);
    await h.view(bottom);
    const foreground = h.onlyRequest(first + 3 * tileBytes, tileBytes);
    assert.deepEqual(h.active(), [tail, foreground]);
    const before = h.done().length;
    if (reset === "cancel") await h.send({ type: "cancel" });
    else await h.view(bottom, { coldReload: true });
    assert.ok(tail.signal.aborted && foreground.signal.aborted);
    if (reset === "cancel") await h.view(bottom);
    await h.settle();
    assert.equal(h.done().length, before + 1);
    await h.checkIdle();
  });
}

test("late failure of a superseded body cannot clear, upload, or commit the newer frame", async t => {
  const h = await setup(t);
  const tail = await sharedTail(h);
  await h.view(bottom);
  const foreground = h.onlyRequest(first + 3 * tileBytes, tileBytes);
  const uploads = h.renderCounts().upload;
  foreground.open();
  foreground.push(tileBytes / 2);
  await flush();
  const before = h.renderCounts(), frames = h.done().length;
  assert.ok(before.upload > uploads, "replacement has already uploaded its first strip");
  tail.writer.error(Error("late connection reset"));
  await flush();
  assert.deepEqual(h.renderCounts(), before);
  assert.equal(h.done().length, frames);
  assert.deepEqual(h.active(), [foreground]);
  foreground.finish();
  await flush();
  assert.equal(h.done().length, frames + 1);
  assert.equal(h.renderCounts().commit, before.commit + 1);
  await h.checkIdle();
});

test("zoom reversal before headers aborts immediately and the replacement completes", async t => {
  const h = await setup(t);
  await h.view(topPair);
  const pending = h.onlyRequest(first, 2 * tileBytes);
  const frames = h.done().length;
  await h.send({ type: "camera", bounds: coarse, reverseWheel: true });
  assert.ok(pending.signal.aborted);
  await h.view(coarse, { width: 16, height: 16 });
  await flush();
  assert.equal(h.done().length, frames + 1);
  assert.equal(h.done().at(-1).stats.resolvedIfd, 1);
  await h.checkIdle();
});

for (const mode of ["h2", "net1", "net02", "step", "paced"]) {
  test(`${mode} cancels the unneeded tail after the shared prefix`, async t => {
    const h = await setup(t, mode === "h2" ? { protocol: "h2" } : { slowMo: mode });
    // On a multiplexed origin the first visible tile gets its own first-paint
    // streams, so the shared GET is the coalesced run of the other three tiles.
    const [initial, start, length, replacement] = mode === "h2"
      ? [all, first + tileBytes, 3 * tileBytes, right]
      : [topPair, first, 2 * tileBytes, left];
    await h.view(initial);
    const range = h.onlyRequest(start, length);
    range.open();
    range.push(tileBytes / 2);
    const uploads = h.renderCounts().upload;
    await h.until(() => h.renderCounts().upload > uploads);
    const frames = h.done().length;
    await h.view(replacement);
    assert.ok(!range.signal.aborted);
    range.push(tileBytes / 2);
    await h.until(() => h.done().length > frames);
    assert.ok(range.signal.aborted);
    assert.equal(h.done().at(-1).totalBytesIn, tileBytes / 2);
    await h.checkIdle();
  });
}

test("an HTTP/1.1 tail keeps its own budget when the replacement uses HTTP/2", async t => {
  const h = await setup(t);
  const tail = await sharedTail(h);
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "h2" }]);
  await h.view(coarse, { sources: ["https://other.test/seam.tif"], width: 16, height: 16 });
  await flush();
  assert.ok(!tail.signal.aborted);
  assert.equal(h.active().length, 2);
  const previous = h.done().length;
  await h.settle();
  assert.equal(h.done().length, previous + 1);
  await h.view(right);
  assert.equal(h.done().length, previous + 2);
  assert.equal(h.done().at(-1).httpGets, 0);
  await h.checkIdle();
});

async function leftColumnAtGap(h) {
  // Tiles are row-major A B / C D. The left column spans A through C.
  await h.view([1004, 1944, 1024, 1992]);
  const span = h.onlyRequest(first, 3 * tileBytes);
  span.open();
  span.push(tileBytes);
  await flush();
  return span;
}

test("the gap tile alone needs no additional GET at its first byte", async t => {
  const h = await setup(t);
  const before = h.requests.length;
  const span = await leftColumnAtGap(h);
  await h.view(right);
  assert.deepEqual(h.active(), [span]);
  span.finish();
  await h.until(() => h.done().length === 2);
  assert.equal(h.requests.length - before, 1);
  assert.equal(h.done().at(-1).httpGets, 0);
  assert.equal(h.done().at(-1).proof.rows, 32);
  await h.checkIdle();
});

test("right column joins the unread gap while another same-URL GET runs", async t => {
  const h = await setup(t);
  const before = h.requests.length;
  const span = await leftColumnAtGap(h);
  await h.view([1040, 1944, 1056, 1992]);
  const last = h.onlyRequest(first + 3 * tileBytes, tileBytes);
  assert.deepEqual(h.active(), [span, last]);
  assert.equal(span.url, last.url);
  assert.equal(span.cache, "no-store");
  assert.equal(last.cache, "no-store");
  assert.equal(h.requests.length - before, 2);
  last.finish();
  await flush();
  assert.equal(h.done().length, 1, "B is still owed by the original GET");
  span.finish();
  await h.until(() => h.done().length === 2);
  assert.equal(h.done().at(-1).httpGets, 1);
  assert.equal(h.done().at(-1).proof.rows, 64);
  await h.checkIdle();
});

test("a late subscriber keeps the span alive after the original tiles drop", async t => {
  const h = await setup(t);
  const before = h.requests.length;
  const span = await leftColumnAtGap(h);
  await h.view(all);
  const last = h.onlyRequest(first + 3 * tileBytes, tileBytes);
  assert.deepEqual(h.active(), [span, last]);
  await h.view(right);
  assert.ok(last.signal.aborted);
  assert.deepEqual(h.active(), [span]);
  assert.equal(h.requests.length - before, 2);
  await h.send({ type: "cancel" });
  assert.ok(span.signal.aborted);
  await h.checkIdle();
});
