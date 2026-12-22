// The real Pages worker, WASM engine and renderer run against a deterministic
// frame clock and GL allocation ledger. No browser or network required in CI.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { glob, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { acquireChromeLock } from "./chrome_lock.mjs";
import { pathToFileURL } from "node:url";
import { verifyNative } from "./native_stage3.mjs";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { gpu } from "./gl_mock.mjs";
import { V4_HEADER_BYTES } from "../../dist/host/gl/manifest_codec.js";
import { mosaicStack, encodeV4, takeSeq, V4 } from "./paged_harness.mjs";
import { compileFormula } from "../../dist/host/expr.js";

const base = new URL("../../dist/host/worker.js", import.meta.url);
const [, rendererPath] = (await readFile(base, "utf8")).match(/import \{ NativeRenderer \} from "([^"]+)"/);
const { GpuLedger, NativeRenderer, createTexture } = await import(new URL(rendererPath, base));
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", base));
const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
const bounds = [1016, 1952, 1048, 1984], cap = 32 * 1024 * 1024;
// The fixture (64x64 px at 1 unit/px, x 1000..1064, y 1936..2000) as an upper scene at 4
// units/px from (968, 2032): one of its 128-unit fine tiles covers `screenBounds` and the whole
// original raster with a wide margin. Its meshes are not congruent with the lower scene's, so
// cancelling the lower fine tiles rests on the padded screen grid (needsDrawFloor), not on exact
// witnesses. Two copies of the same fixture are exact-only and need no floor.
function rescaled(bytes, scale, [x, y]) {
  const out = new Uint8Array(bytes), dv = new DataView(out.buffer);
  // ModelPixelScaleTag (3 doubles at 242), ModelTiepointTag (6 doubles at 266).
  assert.equal(dv.getFloat64(242, true), 1);
  assert.deepEqual([dv.getFloat64(290, true), dv.getFloat64(298, true)], [1000, 2000]);
  dv.setFloat64(242, scale, true);
  dv.setFloat64(250, scale, true);
  dv.setFloat64(290, x, true);
  dv.setFloat64(298, y, true);
  return out;
}
const bigTiff = rescaled(tiff, 4, [968, 2032]);
const files = { "/big.tif": bigTiff };
const screenBounds = [996, 1932, 1068, 2004];
const query = { type: "nativeTiles3857", sources: ["https://test.invalid/seam.tif"],
  irBytes: compileFormula("b0", { b0: 0 }), bounds, width: 192, height: 192, dpr: 3,
  arenaBytes: 1 << 24, bandRows: 4, vmin: 0, vmax: 255, rampKind: 0, resample: 1, mesh: false };
const pairScenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
// Two copies of one raster: exact-only.
const pairMosaic = { ...query, type: "nativeMosaic3857", scenes: pairScenes };
delete pairMosaic.sources;
const screenScenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/big.tif" }] }];
// A screen-proof mosaic at its planned camera.
const screenMosaic = { ...pairMosaic, scenes: screenScenes, bounds: screenBounds };
function widened([x0, y0, x1, y1], k = 16) {
  const [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  return [cx - k * (x1 - x0), cy - k * (y1 - y0), cx + k * (x1 - x0), cy + k * (y1 - y0)];
}

test("sliced and synchronous installs publish identical scenes, page tables and ledger bytes", () => {
  function install(sliced) {
    const g = gpu(), gl = g.gl;
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
    const stack = mosaicStack(16);
    let yields = 0;
    if (sliced) {
      for (const _ of r.manifestSteps(stack.manifest)) {
        assert.equal(r.installing, true);
        yields++;
      }
    } else r.manifest(stack.manifest);
    for (const strip of stack.strips) r.upload(...strip);
    assert.equal(r.installing, false);
    assert.equal(r.gpuBytes, g.bytes);
    const result = {groups:r.pagedScenes.map(s => s.group), table:[...r.pool.mirror], bytes:r.gpuBytes};
    r.dispose();
    assert.equal(g.live.size, 0);
    if (sliced) assert.ok(yields >= 16);
    return result;
  }
  assert.deepEqual(install(true), install(false));
});

test("successive mobile POOL replacements fit the cap at peak and keep zero stale slots", () => {
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  for (let i = 0; i < 40; i++) {
    const count = 1 + i % 16, stack = mosaicStack(count);
    r.manifest(stack.manifest);
    for (const strip of stack.strips) r.upload(...strip);
    assert.equal(r.gpuBytes, g.bytes);
    assert.equal(r.peakGpuBytes, g.peak);
    assert.ok(g.peak <= cap);
    assert.equal(r.pagedStats.pool.used, count);
    assert.equal(r.pagedStats.divergences, 0);
  }
  r.dispose();
  assert.equal(g.live.size, 0);
});

// #269: every refused pool allocation (not only OUT_OF_MEMORY) rolls the renderer back to zero GPU
// bytes, and a later POOL that fits succeeds on the same context.
for (const [name, code] of [["OUT_OF_MEMORY", 0x505], ["INVALID_VALUE", 0x501], ["INVALID_OPERATION", 0x502]]) {
  test(`a POOL refused with ${name} leaves no pool bytes or textures, and the next fitting POOL recovers`, () => {
    const g = gpu(), gl = g.gl;
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
    const baseline = g.live.size, baseBytes = g.bytes;
    g.failPool = code;
    const stack = mosaicStack(4);
    assert.throws(() => r.manifest(stack.manifest), (error) => error.name === "GpuAllocationError" && error.glError === code);
    assert.equal(r.pagedStats.pool?.used ?? 0, 0, "no slot was published");
    assert.equal(r.gpuBytes, g.bytes, "the ledger equals what the context holds");
    assert.equal(g.bytes, baseBytes, "the failed pool's bytes were returned");
    assert.ok([...g.live].every((o) => o.kind !== "Texture" || !o.depth), "no array texture survives");
    assert.ok(g.live.size <= baseline + 2);
    g.failPool = false;
    const again = mosaicStack(4);
    r.manifest(again.manifest);
    for (const strip of again.strips) r.upload(...strip);
    assert.equal(r.pagedStats.pool.used, 4);
    assert.equal(r.gpuBytes, g.bytes);
    r.dispose();
    assert.equal(g.live.size, 0);
  });
}

test("a 2D texture or buffer refusal of any kind throws a structured error and deletes the partial object", () => {
  for (const code of [0x505, 0x501, 0x502, 0x500]) {
    const g = gpu(), gl = g.gl;
    g.failTexture = code;
    assert.throws(() => createTexture(gl, gl.R32UI, 8, 8), (e) => e.name === "GpuAllocationError" && e.glError === code &&
      e.operation === "texStorage2D" && e.width === 8 && e.height === 8 && e.contextLost === false);
    assert.equal(g.live.size, 0);
    assert.equal(g.bytes, 0);
    assert.equal(gl.getError(), 0);
    g.failTexture = false;
    createTexture(gl, gl.R32UI, 8, 8);
    assert.equal(g.live.size, 1);
  }
});

// `intercept[op](call)` wraps the engine's handling of one `rg_command` op: `call.words` are the
// command's words (op first), `call.run()` lets the engine answer, `call.reply(tag, word)` answers
// with one single-word event instead, and `call.body(n)` reads/rewrites the first reply word.
async function worker(t, fault = {}, { intercept, pagedNative } = {}) {
  const g = gpu(fault), events = [], frames = new Map(), held = [];
  let serial = 0, hold = false;
  const scope = { location: base, postMessage: e => events.push(structuredClone(e)) };
  const canvas = new EventTarget();
  let w = 1, height = 1, drawable = 0;
  function resized() {
    const next = 8*w*height;
    g.bytes += next - drawable;
    drawable = next;
    g.peak = Math.max(g.peak, g.bytes);
  }
  Object.defineProperties(canvas, {
    width: { get: () => w, set: n => { w = n; resized(); } },
    height: { get: () => height, set: n => { height = n; resized(); } },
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
  t.after(() => {
    lose();
    for (const [key, descriptor] of Object.entries(saved)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
  t.mock.method(performance, "now", () => g.now);
  const requests = new Set();
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (!options?.headers?.Range) return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    requests.add(String(url));
    const [, a, b] = options.headers.Range.match(/bytes=(\d+)-(\d+)/);
    const file = files[new URL(String(url)).pathname] ?? tiff;
    const start = +a, end = Math.min(+b+1, file.length);
    const body = file.subarray(start, end);
    let source = body;
    if (hold && start > 0) {
      // Keep the body read outstanding even after abort, to exercise a late EOF.
      source = new ReadableStream({ start(c) {
        c.enqueue(body.subarray(0, Math.min(1024, body.length)));
        held.push({ signal: options.signal, finish() { c.enqueue(body.subarray(1024)); c.close(); } });
      } });
    }
    return new Response(source, { status: 206, headers: { "Content-Range": `bytes ${start}-${end-1}/${file.length}` } });
  });
  t.mock.method(performance, "addEventListener", () => {});
  if (intercept) {
    const instantiate = WebAssembly.instantiateStreaming.bind(WebAssembly);
    t.mock.method(WebAssembly, "instantiateStreaming", async (...args) => {
      const result = await instantiate(...args);
      const e = result.instance.exports;
      const rg_command = (handle, inPtr, inLen, outPtr, outCap) => {
        const words = new Uint32Array(e.memory.buffer.slice(inPtr, inPtr + inLen - inLen % 4));
        const hook = intercept[words[0]];
        const run = () => e.rg_command(handle, inPtr, inLen, outPtr, outCap);
        if (!hook) return run();
        let n = null;
        return hook({
          words,
          run() { return n = run(); },
          reply(tag, word) {
            const dv = new DataView(e.memory.buffer, outPtr, 12);
            dv.setUint32(0, tag, true); dv.setUint32(4, 4, true); dv.setUint32(8, word, true);
            return n = 12;
          },
          body(word) {
            const dv = new DataView(e.memory.buffer, outPtr, 12);
            if (word !== undefined) dv.setUint32(8, word, true);
            return dv.getUint32(8, true);
          },
        }) ?? n;
      };
      return { ...result, instance: { exports: { ...e, rg_command } } };
    });
  }
  await import(base.href + "?stress=" + encodeURIComponent(t.name));
  const send = msg => scope.onmessage({ data: msg });
  const frame = (period = 16) => {
    const copy = [...frames.values()];
    frames.clear();
    g.frame++;
    g.now += period;
    for (const fn of copy) fn(g.now);
  };
  const count = type => events.filter(e => e.type === type).length;
  const until = async predicate => {
    for (let i = 0; i < 500 && !predicate(); i++) { await flush(); frame(); }
    for (let i = 0; i < 200 && !predicate(); i++) { await new Promise(r => setTimeout(r, 2)); frame(); }
    assert.ok(predicate(), JSON.stringify(events.slice(-3)));
    assert.deepEqual(events.filter(e => e.type === "error"), []);
  };
  const run = async edits => {
    const n = count("done");
    await send({ ...query, ...edits });
    await until(() => count("done") > n);
  };
  function lose() { g.bytes -= drawable; drawable = 0; canvas.dispatchEvent(new Event("webglcontextlost", { cancelable: true })); }
  await send({ type: "init", canvas, pagedNative, deviceProfile: { deviceMemory: 2, mobile: true }, testHooks: true });
  assert.equal(events[0].gpuBudgetBytes, cap);
  assert.equal(events[0].tier, "mobile-low");
  return { canvas, g, events, requests, frames, send, frame, run, count, until, held, lose,
    hold(value) { hold = value; }, restore() { canvas.dispatchEvent(new Event("webglcontextrestored")); } };
}

for (const [name, fault, reason] of [
  ["R32UI fetch", { fetch: true }, /R32UI/], ["XOR decode", { xor: true }, /XOR/],
  ["df64 invariance", { df64: true }, /df64/],
  ["float precision", { precision: 16 }, /HIGH_FLOAT/], ["integer precision", { intRange: 15 }, /HIGH_INT/],
  ["texture size", { size: 64 }, /MAX_TEXTURE_SIZE/],
]) {
  test(name + " failure releases probe objects and completes a screen-patch query", async t => {
    const h = await worker(t, fault);
    assert.match(h.events[0].capabilities.reason, reason);
    assert.deepEqual([...h.g.live].map(o => o.kind), ["Program"]);
    await h.run({});
    assert.match(h.events.find(e => e.type === "fallback").reason, reason);
    assert.equal(h.count("nativeView"), 0);
    assert.ok(h.events.find(e => e.type === "done").proof.warpPx > 0);
    h.lose();
    assert.equal(h.g.live.size, 0);
    assert.equal(h.g.gl.getError(), 0);
  });
}

test("Firefox/Gecko HIGH_INT 24-bit spec-floor report passes native probe when runtime probes pass (#286)", async t => {
  const h = await worker(t, { intRange: 24, intRangeMin: 24 });
  assert.equal(h.events[0].capabilities.tested, true);
  assert.equal(h.events[0].capabilities.reason, null);
  assert.equal(h.events[0].capabilities.intRange, 24);
  h.lose();
  assert.equal(h.g.live.size, 0);
  assert.equal(h.g.gl.getError(), 0);
});

test("five mid-stream mosaic losses restart with POOL and retire every object and pending range", async t => {
  const firstCommands = [];
  const install = NativeRenderer.prototype.manifestSteps;
  t.mock.method(NativeRenderer.prototype, "manifestSteps", function* (bytes) {
    firstCommands.push(new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(V4_HEADER_BYTES, true));
    yield* install.call(this, bytes);
  });
  const h = await worker(t);
  h.g.uploadCost = 6;
  h.hold(true);
  await h.send({ ...pairMosaic, slowMo: "paced", coldReload: true });
  for (let cycle = 1; cycle <= 5; cycle++) {
    await h.until(() => h.count("progress") >= cycle && h.held.length);
    assert.ok(h.g.segments >= cycle);
    const stale = [...h.frames.values()], pending = h.held.splice(0);
    h.lose();
    h.lose();
    assert.equal(h.events.at(-1).generation, cycle);
    assert.ok(pending.every(r => r.signal.aborted));
    assert.equal(h.g.live.size, 0);
    assert.equal(h.g.bytes, 0);
    assert.equal(h.frames.size, 0);
    if (cycle === 5) h.hold(false);
    h.restore();
    h.restore();
    assert.equal(h.count("restored"), cycle);
    assert.deepEqual(h.events.filter(e => e.type === "context").slice(-3).map(e => e.state), ["lost", "restoring", "active"]);
    const draws = h.g.draws;
    stale.forEach(fn => fn());
    assert.equal(h.g.draws, draws);
    pending.forEach(r => r.finish());
    assert.equal(h.g.reads, 2 * (cycle + 1)); // scalar and page-pool probes
  }
  await h.until(() => h.count("done") === 1);
  assert.equal(h.count("nativeView"), 6);
  assert.equal(h.count("restored"), 5);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).activeControllers, 0);
  assert.deepEqual(firstCommands, Array(6).fill(V4.POOL));
  assert.ok(h.events.at(-1).counters.pagedLedger.complete > 0);
  assert.equal(h.events.at(-1).glError, 0);
  h.lose();
  assert.equal(h.g.live.size, 0);
});

test("a strip upload racing ahead of webglcontextlost never reports CONTEXT_LOST_WEBGL", async t => {
  const fault = {}, h = await worker(t, fault);
  h.g.uploadCost = 6;
  h.g.gl.CONTEXT_LOST_WEBGL = 0x9242;
  h.g.gl.getError = () => (fault.lost ? 0x9242 : h.g.errors);
  // First: context is already lost before pump() resumes on a frame wakeup.
  await h.send({ ...query, slowMo: "paced", coldReload: true });
  await h.until(() => h.count("progress") >= 1);
  fault.lost = true;
  h.frame();
  await flush();
  assert.deepEqual(h.events.filter(e => e.type === "error"), []);
  h.lose();
  fault.lost = false;
  h.restore();
  await h.until(() => h.count("done") === 1);

  // Second: context is lost during native.upload before webglcontextlost fires.
  const texSubImage3D = h.g.gl.texSubImage3D.bind(h.g.gl);
  let tripped = false;
  h.g.gl.texSubImage3D = (...args) => {
    texSubImage3D(...args);
    if (!tripped && h.g.segments >= 1) {
      tripped = true;
      fault.lost = true;
    }
  };
  await h.send({ ...query, slowMo: "paced", coldReload: true });
  for (let i = 0; i < 200 && !tripped; i++) { await flush(); h.frame(); }
  assert.ok(tripped);
  assert.deepEqual(h.events.filter(e => e.type === "error"), []);
  h.lose();
  fault.lost = false;
  h.restore();
  await h.until(() => h.count("done") === 2);
  h.lose();
  assert.equal(h.g.live.size, 0);
});

test("hidden drops every tile, and showing again re-streams them from the engine's warm cache", async t => {
  const h = await worker(t);
  await h.run({});
  const bytes = h.g.bytes;
  await h.send({ type: "camera", bounds: [1004,1976,1012,1984] });
  await h.send({ type: "visibility", hidden: true });
  const draws = h.g.draws;
  await h.send({ type: "readPixels" });
  h.frame();
  assert.equal(h.events.at(-1).type, "pixelsUnavailable");
  assert.equal(h.g.draws, draws);
  assert.ok(h.g.bytes < bytes);
  // The ledger tracks whole-cache drops only: a hidden page releases every tile.
  assert.equal([...h.g.live].filter(o => o.kind === "VertexArray").length, 0);
  assert.equal([...h.g.live].filter(o => o.fmt === "R32UI").length, 0);
  assert.equal(h.frames.size, 0);
  await h.send({ type: "visibility", hidden: false });
  await h.until(() => h.count("done") === 2);
  assert.equal(h.events.filter(e => e.type === "done").at(-1).proof.rows, 5*32); // the four fine tiles and the underlay all re-stream
  assert.equal(h.g.bytes, bytes);
});

test("3x DPR slow GPU lowers measured p95 and returns to full resolution on fast frames", async t => {
  const h = await worker(t);
  await h.run({});
  const pan = () => h.send({ type: "camera", bounds, width: 192, height: 192, dpr: 3 });
  await pan();
  h.frame();
  await h.send({type:"inspect",seq:1,x:1032,y:1968});
  assert.equal(h.events.at(-1).gpu.value,97);
  const uploads = h.g.uploads;
  h.g.load = 135;
  async function trace() {
    const times = [];
    for (let i = 0; i < 100; i++) {
      await pan();
      h.g.drawCost = 0;
      h.frame();
      times.push(h.g.drawCost);
      await h.send({type:"inspect",seq:1,x:1032,y:1968});
      assert.equal(h.events.at(-1).gpu.value,97);
    }
    return times.toSorted((a,b) => a-b)[94];
  }
  // Hide GPU cost from the controller for the fixed-quality control trace.
  // The GL ledger still records every draw's work in both trials.
  h.g.measureWork = false;
  const full = await trace();
  h.g.measureWork = true;
  const p95 = await trace();
  const quality = h.events.filter(e => e.type === "quality");
  assert.deepEqual(quality.slice(0, 3).map(e => e.maxTaps), [12, 6, 1]);
  assert.ok(quality[2].dprScale <= 0.55);
  assert.ok(full > 100 && p95 <= 0.5*full, `p95 ${p95} vs fixed full-quality ${full}`);
  t.diagnostic(`simulated p95 ${p95.toFixed(1)} ms, fixed full-quality p95 ${full.toFixed(1)} ms`);
  h.g.load = 0;
  for (let i = 0; i < 320; i++) { await pan(); h.frame(); }
  const recovered = h.events.filter(e => e.type === "quality").at(-1);
  assert.equal(recovered.maxTaps, 24);
  assert.equal(recovered.dprScale, 1);
  assert.equal(h.g.uploads, uploads);
  assert.equal(h.g.gl.getError(), 0);
});

test("expensive strip uploads yield after one strip and complete every tile", async t => {
  const h = await worker(t);
  h.g.uploadCost = 7;
  const before = h.g.segments; // exclude the capability probe
  await h.run({});
  assert.ok(h.g.segments >= 10);
  assert.equal(new Set(h.g.segmentFrames.slice(before)).size, h.g.segments - before);
  await h.send({ type: "readPixels" });
  const pixels = h.events.at(-1);
  assert.equal(pixels.counters.pagedLedger.complete, 2);
  assert.equal(pixels.counters.pagedLedger.streaming, 0);
  assert.equal(pixels.glError, 0);
});

test("a changed capability on restore replays once through screen patches", async t => {
  const fault = {}, h = await worker(t, fault);
  await h.run({});
  h.lose();
  fault.fetch = true;
  h.restore();
  await h.until(() => h.count("done") === 2);
  assert.equal(h.count("fallback"), 1);
  assert.equal(h.count("nativeView"), 1);
  assert.match(h.events.find(e => e.type === "restored").capabilities.reason, /R32UI/);
  assert.ok(h.events.filter(e => e.type === "done").at(-1).proof.warpPx > 0);
  h.lose();
  assert.equal(h.g.live.size, 0);
});
test("native and Screen Patches bound the complete drawable and allocation peak on phone and tablet", async t => {
  const h = await worker(t);
  const dimensions = [[1170, 2532], [2532, 1170], [2048, 2732]];
  for (const type of ["nativeTiles3857", "viewport3857"]) {
    for (const [width, height] of dimensions) {
      await h.run({ type, width, height, dpr: 3 });
      const p = h.events.filter(e => e.type === "done").at(-1).proof;
      assert.ok(h.g.peak <= cap);
      assert.equal(p.peakGpuBytes, h.g.peak);
      assert.equal(p.gpuBytes, h.g.bytes);
      const area = h.canvas.width * h.canvas.height;
      if (type === "viewport3857") assert.equal(h.g.bytes, 17 * area);
      else assert.ok(h.g.bytes > 8 * area + 1024);
      await h.send({ type: "camera", bounds, width: height, height: width, dpr: 3 });
      h.frame();
      assert.ok(h.g.peak <= cap);
    }
  }
  const n = h.count("done");
  await h.send({ type: "visibility", hidden: true });
  assert.equal([...h.g.live].filter(o => o.kind === "Texture").length, 0);
  assert.equal(h.g.bytes, 8 * h.canvas.width * h.canvas.height);
  await h.send({ type: "visibility", hidden: false });
  await h.until(() => h.count("done") > n);
  assert.equal([...h.g.live].filter(o => o.kind === "Texture").length, 3);
  assert.ok(h.g.peak <= cap);
});

test("30 Hz display cadence and isolated input after idle preserve full quality", async t => {
  const h = await worker(t);
  await h.run({});
  for (let i = 0; i < 60; i++) {
    h.g.now += i % 10 === 0 ? 900 : 0;
    await h.send({ type: "camera", bounds });
    h.frame(1000/30);
  }
  // At 30 Hz a 25 ms draw still presents on every refresh.
  h.g.load = 5;
  let deadline = h.g.now;
  for (let i = 0; i < 20; i++) {
    deadline += 1000 / 30;
    await h.send({ type: "camera", bounds });
    h.frame(Math.max(0, deadline - h.g.now));
  }
  assert.equal(h.count("quality"), 0);
  assert.equal(h.g.taps, 24);
});

test("probe restores viewport, texture units and GL bindings on success and failure", () => {
  for (const fault of [{}, { xor: true }, { df64: true }]) {
    const g = gpu(fault), gl = g.gl, ledger = new GpuLedger();
    const first = gl.createTexture(), second = gl.createTexture(), fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(12, 14, 75, 63);
    gl.bindTexture(gl.TEXTURE_2D, first);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, second);
    gl.activeTexture(gl.TEXTURE2);
    const caps = NativeRenderer.capabilities(gl, {}, ledger);
    assert.equal(caps.tested, !fault.xor && !fault.df64);
    assert.equal(ledger.bytes, 0);
    assert.equal(ledger.peak, g.peak);
    assert.equal(gl.getParameter(gl.ACTIVE_TEXTURE), gl.TEXTURE2);
    assert.equal(gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING), fbo);
    assert.deepEqual(gl.getParameter(gl.VIEWPORT), [12, 14, 75, 63]);
    for (const [unit, tex] of [[gl.TEXTURE0, first], [gl.TEXTURE1, second]]) {
      gl.activeTexture(unit);
      assert.equal(gl.getParameter(gl.TEXTURE_BINDING_2D), tex);
      gl.deleteTexture(tex);
    }
    gl.deleteFramebuffer(fbo);
    assert.equal(g.live.size, 0);
  }
});

test("touch iPads receive a mobile budget on high-limit drivers", () => {
  const { gl } = gpu({ size: 16384 });
  for (const [profile, tier, mib] of [
    [{ coarse: true, deviceMemory: 8 }, "mobile-mid", 48],
    [{ mobile: true, deviceMemory: 2 }, "mobile-low", 32],
    [{ deviceMemory: 8 }, "desktop", 192],
  ]) {
    const caps = NativeRenderer.capabilities(gl, profile);
    assert.equal(caps.tier, tier);
    assert.equal(caps.gpuBudgetBytes, mib * 1024 * 1024);
  }
});

test("GPU timer samples degrade quality with cheap CPU submissions and ignore disjoint results", async t => {
  const fault = { timer: true, disjoint: true };
  const h = await worker(t, fault);
  h.g.measureWork = false;
  await h.run({});
  h.g.load = 150; // one paged scene draw carries the full simulated GPU load
  async function pan() { await h.send({ type: "camera", bounds }); h.frame(); }
  for (let i = 0; i < 12; i++) await pan();
  assert.equal(h.count("quality"), 0);
  fault.disjoint = false;
  for (let i = 0; i < 16; i++) await pan();
  assert.deepEqual(h.events.filter(e => e.type === "quality").map(e => e.maxTaps), [12, 6, 1]);
  h.lose();
  assert.equal(h.g.live.size, 0);
  assert.equal(h.g.gl.getError(), 0);
});

test("pre-resize GPU timer query is discarded on resize() and cannot increment slowFrames", async t => {
  const fault = { timer: true };
  const h = await worker(t, fault);
  h.g.measureWork = false;
  await h.run({});

  let queryReady = true;
  const origGetQueryParam = h.g.gl.getQueryParameter.bind(h.g.gl);
  h.g.gl.getQueryParameter = (q, name) => {
    if (name === "QUERY_RESULT_AVAILABLE" && !queryReady) return false;
    return origGetQueryParam(q, name);
  };
  const deleted = [];
  const origDeleteQuery = h.g.gl.deleteQuery.bind(h.g.gl);
  h.g.gl.deleteQuery = (q) => {
    deleted.push(q);
    return origDeleteQuery(q);
  };

  // Frame at 192x192 records a slow (60 ms+) GPU timer query that is still in flight when resize occurs.
  queryReady = false;
  h.g.load = 150;
  await h.send({ type: "camera", bounds });
  h.frame();
  const preResizeQueries = [...h.g.live].filter(o => o.kind === "Query");
  assert.ok(preResizeQueries.length >= 1, "pre-resize draw created a GPU timer query");

  // Resize drawable to 96x96 while the pre-resize query is still pending: resize() must discard it.
  h.g.load = 0;
  await h.send({ type: "camera", bounds, width: 96, height: 96, dpr: 3 });
  h.frame();
  assert.equal(h.canvas.width, 96);
  assert.equal(h.canvas.height, 96);
  for (const q of preResizeQueries) {
    assert.ok(deleted.includes(q), "pre-resize GPU timer query must be deleted by resize()");
  }

  // Queries become available again: one single slow post-resize frame must NOT step down quality
  // (level 0 requires 2 slowFrames; if the pre-resize slow query had survived, slowFrames would hit 2).
  queryReady = true;
  h.g.load = 150;
  await h.send({ type: "camera", bounds });
  h.frame();
  h.g.load = 0;
  await h.send({ type: "camera", bounds });
  h.frame();
  assert.equal(h.count("quality"), 0, "discarded pre-resize slow query cannot contribute to slowFrames");

  h.lose();
  assert.equal(h.g.live.size, 0);
  assert.equal(h.g.gl.getError(), 0);
});

test("an upper page losing its mapping exposes the lower scene with its original binding", () => {
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  const stack = mosaicStack(2);
  r.setScenes(["B","A"]);
  r.manifest(stack.manifest);
  for (const strip of stack.strips) r.upload(...strip);
  const point = () => r.lookup(1.5, -0.5);
  assert.deepEqual([point().value,point().sceneKey],[2,"A"]);
  r.setScenes(["C","D"]);
  assert.equal(point().sceneKey,"A", "pending catalog leaves visible bindings intact");
  r.manifest(encodeV4({seq:takeSeq(), flags:5, scenes:stack.scenes, commands:[[V4.EVICT,1]]}));
  assert.deepEqual([point().value,point().sceneKey],[1,"C"]);
  assert.equal(r.pagedStats.divergences,0);
  r.dispose();
  assert.equal(g.live.size,0);
});

test("clipped mosaic analytics use resident expression words after decoded COG eviction", async t => {
  const h = await worker(t);
  // Fit the four TIFF blocks, then shrink the decoded arena below one texel.
  const mosaic = {
    type: "nativeMosaic3857", sources: undefined, scenes: [{ url: query.sources[0] }],
    bounds: [1001, 1937, 1063, 1999], arenaBytes: 1 << 20, bandRows: 4, resample: 0,
    irBytes: compileFormula("b0 + 1", { b0: 0 }),
  };
  const result = () => h.events.findLast(e => e.type === "done");
  await h.run(mosaic);
  assert.ok(result().stats.bytesMeta + result().stats.bytesBlocks >= 8192);
  assert.ok(result().proof.strips > 0);
  assert.ok(result().stats.peakArenaBytes <= mosaic.arenaBytes);
  const inner = { ...mosaic, arenaBytes: 1, bounds: [1008, 1944, 1056, 1992] };
  await h.run(inner);
  const warm = result();
  // Rust asked the renderer for its committed R32UI words: nothing was fetched or decoded.
  assert.equal(warm.httpGets, 0);
  assert.equal(warm.stats.totalPlannedBytes, 0);
  assert.equal(warm.proof.strips, 0);
  assert.equal(warm.sketch.valid + warm.sketch.invalid, 48 * 48);
  assert.equal(warm.sketch.invalid, 1);
  await h.run({ ...inner, arenaBytes: mosaic.arenaBytes, coldReload: true });
  const cold = result();
  assert.ok(cold.stats.bytesMeta + cold.stats.bytesBlocks >= 8192);
  assert.ok(cold.proof.strips > 0);
  assert.deepEqual(warm.sketch, cold.sketch);
  assert.deepEqual(warm.histogram, cold.histogram);
});

test("a mosaic survives mid-stream context loss and its resubmission stays resident", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes };
  delete mosaic.sources;
  h.g.uploadCost = 6;
  await h.send({ ...mosaic, slowMo: "paced" });
  for (let cycle = 1; cycle <= 5; cycle++) {
    await h.until(() => h.count("nativeView") === cycle && h.count("progress") >= cycle);
    assert.equal(h.count("done"), 0, "interrupt an active stream");
    await h.send({ type: "readPixels" });
    const installed = h.events.at(-1).counters.paged;
    assert.equal(installed.pools, 1, "fresh context installed POOL before the mapped pages");
    assert.ok(installed.maps > 0 && installed.divergences === 0);
    h.lose();
    assert.equal(h.g.live.size, 0);
    assert.equal(h.g.bytes, 0);
    h.restore();
  }
  await h.until(() => h.count("done") === 1);
  const done = h.events.filter(e => e.type === "done").at(-1);
  assert.equal(done.proof.gpuBytes, h.g.bytes);
  assert.ok(h.g.peak <= cap);
  assert.deepEqual([...h.requests].sort(), ["https://test.invalid/a.tif", "https://test.invalid/b.tif"]);
  await h.send({ type: "readPixels" });
  const pixels = h.events.at(-1);
  assert.equal(pixels.glError, 0);
  const { paged, pagedLedger, gpuBytes, panCacheBytes } = pixels.counters;
  assert.equal(paged.pools, 1);
  assert.ok(pagedLedger.complete > 0);
  assert.equal(pagedLedger.complete, pagedLedger.mapped);
  assert.equal(pagedLedger.gpuBytes, gpuBytes - panCacheBytes);
  assert.equal(gpuBytes, h.g.bytes);
  const pool = [...h.g.live].find(o => o.depth > 0);
  assert.ok(pool.image.some(word => word !== 0));
  const image = pool.image.slice();
  await h.run(mosaic);
  const warm = h.events.filter(e => e.type === "done").at(-1);
  assert.equal(warm.httpGets, 0);
  assert.equal(warm.fragsEmitted, 0);
  assert.deepEqual(pool.image, image);
  await h.run({ ...mosaic, rgbIrBytes: [query.irBytes, query.irBytes, query.irBytes] });
  assert.ok(h.events.filter(e => e.type === "done").at(-1).fragsEmitted > 0);
  h.lose();
  assert.equal(h.g.live.size, 0);
});

// Page witnesses use source texels at the wanted level. Resizing a drawable never
// invalidates an exact witness. Exercise the display at the old screen-proof limits.
for (const [name, plan, expected] of [["same grid", pairMosaic, 97], ["different grids", screenMosaic, 49]]) {
  for (const [width,height,zoom] of [[8,8,32],[32,96,16],[96,32,16],[192,192,1]]) {
    test(`mobile ${name} mosaic retains its painter at ${width}x${height}, zoom-out ${zoom}`, async t => {
      const h = await worker(t);
      await h.run({...plan,gpuBytes:4<<20});
      const original = h.events.findLast(e => e.type === "done").proof;
      await h.send({type:"camera",bounds:widened(plan.bounds,zoom),width,height,dpr:3});
      h.frame();
      await h.send({type:"readPixels"});
      const f = h.events.at(-1);
      assert.equal(f.glError,0);
      assert.equal(f.painted,true);
      assert.ok(f.width <= width && f.height <= height);
      assert.ok(f.counters.draws <= plan.scenes.length);
      assert.equal(f.counters.paged.pools,original.paged.pools);
      assert.equal(f.counters.gpuBytes,h.g.bytes);
      await h.send({type:"inspect",seq:1,x:1032,y:1968});
      assert.equal(h.events.at(-1).gpu.value,expected);
      h.lose();
      assert.equal(h.g.live.size,0);
    });
  }
}

test("a three-scene mosaic rejects caps smaller than its pool and recovers with complete pages", async t => {
  const h = await worker(t);
  const scenes = [...pairScenes, {url:"https://test.invalid/c.tif"}];
  for (const gpuBytes of [16,32,48,256].map(kb => kb*1024)) {
    const start = h.events.length;
    await h.send({...pairMosaic,scenes,gpuBytes});
    const hasError = () => h.events.slice(start).some(e => e.type === "error");
    for (let i = 0; i < 500 && !hasError(); i++) { await flush(); h.frame(); }
    for (let i = 0; i < 200 && !hasError(); i++) { await new Promise(r => setTimeout(r, 2)); h.frame(); }
    assert.match(h.events.findLast(e => e.type === "error")?.message ?? "", /budget/);
    assert.ok(!h.events.slice(start).some(e=>e.type==="done"));
    h.events.splice(start);
  }
  await h.run({...pairMosaic,scenes,gpuBytes:4<<20});
  const p = h.events.findLast(e => e.type==="done").proof;
  assert.equal(p.pagedLedger.mapped,p.pagedLedger.complete);
  assert.equal(p.pagedLedger.gpuBytes,h.g.bytes - p.panCacheBytes);
  assert.ok(p.gpuBytes <= 4<<20);
  h.lose();
  assert.equal(h.g.live.size,0);
});

test("a capability fallback applies a lowered cap to resident Screen Patches", async t => {
  const h = await worker(t, { fetch: true });
  await h.run({});
  assert.equal(h.count("fallback"), 1);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 4096 };
  delete mosaic.sources;
  const n = h.events.length;
  await h.send(mosaic);
  assert.match(h.events.slice(n).find(e => e.type === "error").message, /mosaic unavailable/);
  h.events.splice(n);
  assert.ok(h.g.bytes <= 4096, `${h.g.bytes} B resident over a 4096 B cap`);
  h.lose();
});

for (const suspend of ["hide", "loss"]) {
  test(`a render submitted during ${suspend} brings its own camera`, async t => {
    const h = await worker(t);
    const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
    const mosaic = { ...query, type: "nativeMosaic3857", scenes };
    delete mosaic.sources;
    await h.run(mosaic);
    await h.send({ type: "camera", bounds: [bounds[0] + 2, bounds[1], bounds[2] + 2, bounds[3]], width: 110, height: 130, dpr: 3 });
    if (suspend === "hide") await h.send({ type: "visibility", hidden: true });
    else h.lose();
    const next = [bounds[0] - 4, bounds[1] - 4, bounds[2] - 4, bounds[3] - 4];
    await h.send({ ...mosaic, bounds: next, width: 80, height: 50 });
    const n = h.count("done");
    if (suspend === "hide") await h.send({ type: "visibility", hidden: false });
    else h.restore();
    await h.until(() => h.count("done") > n);
    await h.send({ type: "readPixels" });
    assert.deepEqual(h.events.at(-1).bounds, next);
    assert.ok(h.events.at(-1).width <= 80 && h.events.at(-1).height <= 50);
    h.lose();
  });
}

for (const kind of ["single", "mosaic"]) {
  test(`a capability fallback on restore keeps the ${kind} display state honest`, async t => {
    const fault = {}, h = await worker(t, fault);
    const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
    const mosaic = { ...query, type: "nativeMosaic3857", scenes, mesh: true };
    delete mosaic.sources;
    await h.run(kind === "mosaic" ? mosaic : {});
    h.frame();
    const panned = [bounds[0] + 2, bounds[1] + 1, bounds[2] + 2, bounds[3] + 1];
    await h.send({ type: "camera", bounds: panned, width: 110, height: 130, dpr: 3 });
    h.frame();
    h.lose();
    fault.fetch = true;
    const n = h.events.length, done = h.count("done");
    h.restore();
    if (kind === "single") {
      // The Screen Patches replay is sized for the moved camera, not the submit.
      await h.until(() => h.count("done") > done);
      assert.ok(h.canvas.width <= 110 && h.canvas.height <= 130, `${h.canvas.width}x${h.canvas.height}`);
    } else {
      await h.until(() => h.events.slice(n).some(e => e.type === "error")).catch(() => {});
      assert.match(h.events.slice(n).find(e => e.type === "error").message, /mosaic unavailable/);
      // A mosaic has no patch fallback: its labels are retracted.
      assert.deepEqual(h.events.findLast(e => e.type === "manifestLabels").labels, []);
      h.events.splice(n);
    }
    h.lose();
  });
}

test("zooming in lowers the floor, so a smaller drawable still paints", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  // 1024 CSS px planned: a 128 px floor at the planned camera.
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, width: 3072, height: 3072 };
  delete mosaic.sources;
  await h.run(mosaic);
  const [x0, y0, x1, y1] = bounds, [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  const half = [cx - (x1 - x0) / 4, cy - (y1 - y0) / 4, cx + (x1 - x0) / 4, cy + (y1 - y0) / 4];
  // Half the span needs only 64 px; a 112 px viewport is enough.
  await h.send({ type: "camera", bounds: half, width: 112, height: 112, dpr: 1 });
  const draws = h.g.draws;
  h.frame();
  assert.ok(h.g.draws > draws, "a zoomed-in mosaic within its floor was not painted");
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, true);
  h.lose();
});

for (const suspend of ["hide", "loss"]) {
  test(`a camera update after a submit deferred by ${suspend} is honoured`, async t => {
    const h = await worker(t);
    const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
    const mosaic = { ...query, type: "nativeMosaic3857", scenes };
    delete mosaic.sources;
    await h.run(mosaic);
    if (suspend === "hide") await h.send({ type: "visibility", hidden: true });
    else h.lose();
    await h.send({ ...mosaic, bounds: [bounds[0] - 4, bounds[1] - 4, bounds[2] - 4, bounds[3] - 4], width: 80, height: 50 });
    const later = [bounds[0] + 3, bounds[1] + 3, bounds[2] + 3, bounds[3] + 3];
    await h.send({ type: "camera", bounds: later, width: 110, height: 130, dpr: 3 });
    const n = h.count("done");
    if (suspend === "hide") await h.send({ type: "visibility", hidden: false });
    else h.restore();
    await h.until(() => h.count("done") > n);
    await h.send({ type: "readPixels" });
    assert.deepEqual(h.events.at(-1).bounds, later);
    h.lose();
  });
}

test("a mosaic queued during loss keeps its own view across a failed restore", async t => {
  const fault = {}, h = await worker(t, fault);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes };
  delete mosaic.sources;
  await h.run(mosaic);
  await h.send({ type: "camera", bounds: [bounds[0] + 2, bounds[1], bounds[2] + 2, bounds[3]], width: 110, height: 130, dpr: 3 });
  h.lose();
  const next = [bounds[0] - 4, bounds[1] - 4, bounds[2] - 4, bounds[3] - 4];
  await h.send({ ...mosaic, bounds: next, width: 80, height: 50 });
  fault.fetch = true;
  let n = h.events.length;
  h.restore();
  await h.until(() => h.events.slice(n).some(e => e.type === "error")).catch(() => {});
  h.events.splice(n);
  h.lose();
  fault.fetch = false;
  const done = h.count("done");
  h.restore();
  await h.until(() => h.count("done") > done);
  await h.send({ type: "readPixels" });
  assert.deepEqual(h.events.at(-1).bounds, next);
  h.lose();
});

test("a second replay after a Screen Patches fallback keeps the moved camera", async t => {
  const h = await worker(t, { fetch: true });
  await h.run({});
  assert.equal(h.count("fallback"), 1);
  await h.send({ type: "camera", bounds: [bounds[0] + 2, bounds[1], bounds[2] + 2, bounds[3]], width: 110, height: 130, dpr: 3 });
  await h.send({ type: "visibility", hidden: true });
  const n = h.count("done");
  await h.send({ type: "visibility", hidden: false });
  await h.until(() => h.count("done") > n);
  assert.ok(h.canvas.width <= 110 && h.canvas.height <= 130, `${h.canvas.width}x${h.canvas.height}`);
  h.lose();
});

test("a bounds-only pan keeps the last resize for a replay", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes };
  delete mosaic.sources;
  await h.run(mosaic);
  await h.send({ type: "camera", bounds, width: 110, height: 130, dpr: 3 });
  const panned = [bounds[0] + 1, bounds[1], bounds[2] + 1, bounds[3]];
  // The client sends undefined (or zero) sizes for a pan.
  await h.send({ type: "camera", bounds: panned, width: undefined, height: undefined });
  await h.send({ type: "camera", bounds: panned, width: 0, height: 0 });
  await h.send({ type: "visibility", hidden: true });
  const n = h.count("done");
  await h.send({ type: "visibility", hidden: false });
  await h.until(() => h.count("done") > n);
  await h.send({ type: "readPixels" });
  assert.deepEqual(h.events.at(-1).bounds, panned);
  assert.ok(h.events.at(-1).width <= 110 && h.events.at(-1).height <= 130, `${h.events.at(-1).width}x${h.events.at(-1).height}`);
  h.lose();
});

test("a direct Screen Patches replay keeps the moved camera", async t => {
  const h = await worker(t);
  await h.run({ type: "viewport3857" });
  await h.send({ type: "camera", bounds: [bounds[0] + 2, bounds[1], bounds[2] + 2, bounds[3]], width: 110, height: 130 });
  await h.send({ type: "visibility", hidden: true });
  const n = h.count("done");
  await h.send({ type: "visibility", hidden: false });
  await h.until(() => h.count("done") > n);
  assert.ok(h.canvas.width <= 110 && h.canvas.height <= 130, `${h.canvas.width}x${h.canvas.height}`);
  h.lose();
});

test("cancelling a sliced POOL install leaves coherent empty pages for a subsequent replay", async t => {
  const h = await worker(t);
  const mosaic = { ...screenMosaic, sliceMs: 6 };
  h.g.textureCost = 10;
  const allocated = Promise.withResolvers();
  const allocate = h.g.gl.texStorage3D.bind(h.g.gl);
  t.mock.method(h.g.gl,"texStorage3D",(...args) => {
    const result = allocate(...args);
    h.g.now += 10;
    allocated.resolve();
    return result;
  });
  await h.send(mosaic);
  await allocated.promise;
  assert.equal(h.count("nativeView"), 0, "the install should still be in progress");
  await h.send({ type: "cancel" });
  h.g.textureCost = 0;
  await h.send({type:"camera",bounds:widened(screenBounds)});
  h.frame();
  await h.send({type:"inspect",seq:1,x:1032,y:1968});
  assert.equal(h.events.at(-1).gpu,null);
  await h.run(screenMosaic);
  await h.send({type:"readPixels"});
  const {counters}=h.events.at(-1);
  assert.equal(counters.pagedLedger.gpuBytes,h.g.bytes - counters.panCacheBytes);
  assert.equal(counters.paged.divergences,0);
  // Let the retired run's queued slice and fetch callbacks settle.
  for (let i = 0; i < 50; i++) await flush();
  h.lose();
});

test("readback and inspection wait for a manifest installing over slices", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, sliceMs: 6 };
  delete mosaic.sources;
  await h.run(mosaic);
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.ok(h.events.at(-1).gpu, "inspection reads the drawn texel");
  // Same pool, new mesh: its VBO upload consumes the slice before publication.
  h.g.bufferCost = 10;
  const views = h.count("nativeView");
  const uploaded = Promise.withResolvers();
  const store = h.g.gl.bufferData.bind(h.g.gl);
  t.mock.method(h.g.gl,"bufferData",(...args) => {
    const result = store(...args);
    uploaded.resolve();
    return result;
  });
  await h.send({...mosaic,scenes:[...scenes,{url:"https://test.invalid/c.tif"}]});
  await uploaded.promise;
  assert.equal(h.count("nativeView"), views, "the install should still be in progress");
  const draws = h.g.draws;
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).type, "pixelsUnavailable");
  await h.send({ type: "inspect", seq: 2, x: 1032, y: 1968 });
  assert.equal(h.events.at(-1).gpu, null);
  assert.equal(h.g.draws, draws, "nothing draws mid-install");
  h.g.textureCost = 0;
  await h.until(() => h.count("nativeView") > views);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).type, "pixels");
  for (let i = 0; i < 50; i++) await flush();
  h.lose();
});

test("labels and inspection follow installed pages across a drawable resize", async t => {
  const h = await worker(t);
  await h.run(screenMosaic);
  const labels = () => h.events.findLast(e => e.type === "manifestLabels").labels;
  await h.send({type:"camera",bounds:screenBounds});
  h.frame(200);
  assert.ok(labels().length);
  for (const factor of [32,1]) {
    await h.send({type:"camera",bounds:widened(screenBounds,factor),width:100,height:100,dpr:3});
    await h.send({type:"readPixels"});
    assert.equal(h.events.at(-1).painted,true);
    h.frame(200);
    assert.ok(labels().every(l => l.rows > 0 && l.rows <= l.h));
    await h.send({type:"inspect",seq:1,x:1032,y:1968});
    assert.equal(h.events.at(-1).gpu.value,49);
  }
  await h.send({type:"cancel",clear:true});
  await h.send({type:"inspect",seq:2,x:1032,y:1968});
  assert.equal(h.events.at(-1).gpu,null);
  h.lose();
});

test("a repeated binding paints where the planner placed it, not at an occurrence its bounds filtered out", async t => {
  const h = await worker(t);
  const a = { url: "https://test.invalid/a.tif" }, b = { inputs: [{ url: "https://test.invalid/b.tif" }] };
  // The top A's catalog bounds miss the camera, so the planner keeps A at index 0.
  const far = { ...a, bounds3857: [100000, 100000, 100100, 100100] };
  const mosaic = { ...query, type: "nativeMosaic3857", scenes: [a, b, far] };
  delete mosaic.sources;
  await h.run(mosaic);
  h.frame();
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.equal(h.events.at(-1).gpu?.scene, 1, "B is above A");
  h.lose();
});



test("a pending replacement keeps the installed painter order of a repeated binding", async t => {
  const h = await worker(t);
  const a = { url: "https://test.invalid/a.tif" }, b = { inputs: [{ url: "https://test.invalid/b.tif" }] };
  const far = { ...a, bounds3857: [100000, 100000, 100100, 100100] };
  const mosaic = { ...query, type: "nativeMosaic3857", scenes: [a, b, far] };
  delete mosaic.sources;
  await h.run(mosaic);
  h.frame();
  // A new scene's header is in flight: no replacement manifest yet.
  const views = h.count("nativeView");
  await h.send({ ...mosaic, scenes: [a, b, far, { url: "https://test.invalid/c.tif" }] });
  await h.send({ type: "cancel" });
  assert.equal(h.count("nativeView"), views);
  await h.send({ type: "camera", bounds });
  h.frame();
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.equal(h.events.at(-1).gpu?.scene, 1, "B stays above A");
  h.lose();
});

test("the mosaic ring survives resizes and horizontal pans without exceeding one draw per scene", async t => {
  const h=await worker(t);
  await h.run(screenMosaic);
  for (const [size,k,dx] of [[192,1,0],[32,16,0],[32,16,36],[32,16,72],[192,1,0]]) {
    const b=widened(screenBounds,k).map((v,i)=>v+(i%2?0:dx));
    await h.send({type:"camera",bounds:b,width:size,height:size,dpr:1});
    h.frame();
    await h.send({type:"readPixels"});
    const f=h.events.at(-1);
    assert.equal(f.glError,0);
    assert.ok(f.counters.draws<=screenScenes.length);
    assert.equal(f.counters.gpuBytes,h.g.bytes);
    assert.ok(f.painted);
  }
  h.lose();
  assert.equal(h.g.live.size,0);
});

test("a lowered cap releases the pan cache ring before any resident tile", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes };
  delete mosaic.sources;
  await h.run(mosaic);
  const { proof } = h.events.findLast(e => e.type === "done");
  assert.ok(proof.panCacheBytes > 0, "the settled view reserved a ring");
  await h.send({ type: "readPixels" });
  const drawable = h.events.at(-1).width * h.events.at(-1).height * 8;
  const tiles = proof.gpuBytes - proof.panCacheBytes - drawable;
  // Room for the tiles, the LUT and a small drawable, not for the ring.
  const gpuBytes = tiles + 1024 + 64 * 64 * 8;
  assert.ok(gpuBytes < tiles + proof.panCacheBytes);
  // A new scene's header is in flight, so the replacement is cancelled before planning.
  await h.send({ ...mosaic, gpuBytes, scenes: [...scenes, { url: "https://test.invalid/c.tif" }] });
  await h.send({ type: "cancel" });
  await h.send({ type: "camera", bounds });
  h.frame();
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, true);
  assert.ok(h.events.at(-1).pages.some(p => p.ready), "the resident pages were kept");
  assert.ok(h.g.bytes <= gpuBytes, `${h.g.bytes} B over a ${gpuBytes} B cap`);
  for (let i = 0; i < 20; i++) await flush();
  h.lose();
});

test("a visibility replay keeps the camera moved since the submit", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes };
  delete mosaic.sources;
  await h.run(mosaic);
  const panned = [bounds[0] + 2, bounds[1] + 1, bounds[2] + 2, bounds[3] + 1];
  await h.send({ type: "camera", bounds: panned, width: 110, height: 130, dpr: 3 });
  await h.send({ type: "visibility", hidden: true });
  const n = h.count("done");
  await h.send({ type: "visibility", hidden: false });
  await h.until(() => h.count("done") > n);
  await h.send({ type: "readPixels" });
  assert.deepEqual(h.events.at(-1).bounds, panned);
  assert.ok(h.events.at(-1).width <= 110 && h.events.at(-1).height <= 130);
  h.lose();
});

test("a camera update received during planning survives a tight budget", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 3 << 20 };
  delete mosaic.sources;
  const panned = [bounds[0] + 1, bounds[1], bounds[2] + 1, bounds[3]];
  await h.send(mosaic);
  await h.send({ type: "camera", bounds: panned });
  await h.until(() => h.count("done") === 1);
  await h.send({ type: "readPixels" });
  assert.deepEqual(h.events.at(-1).bounds, panned);
  h.lose();
});

test("replacing and cancelling a displayed mosaic preserves only installed bindings and fits the mobile cap", async t => {
  const h = await worker(t);
  await h.run(screenMosaic);
  await h.send({type:"camera",bounds:widened(screenBounds)});
  h.frame();
  await h.run({...pairMosaic,gpuBytes:4<<20});
  const read = async () => {
    await h.send({type:"readPixels"});
    const f=h.events.at(-1);
    assert.equal(f.glError,0);
    assert.equal(f.counters.gpuBytes,h.g.bytes);
    await h.send({type:"inspect",seq:1,x:1032,y:1968});
    return h.events.at(-1).gpu;
  };
  assert.equal((await read()).value,97);
  await h.send({...screenMosaic,scenes:[...screenScenes,{url:"https://test.invalid/pending.tif"}]});
  await h.send({type:"cancel"});
  assert.equal((await read()).value,97);
  assert.ok(h.g.bytes<=4<<20);
  h.lose();
  assert.equal(h.g.live.size,0);
});

test("a hidden restore defers its probe and a failed relink can be retried", async t => {
  const fault = {}, h = await worker(t, fault);
  await h.run({});
  await h.send({ type: "visibility", hidden: true });
  h.lose();
  const reads = h.g.reads;
  h.restore();
  assert.equal(h.g.reads, reads);
  assert.equal(h.g.live.size, 0);
  fault.compile = true;
  await h.send({ type: "visibility", hidden: false });
  assert.equal(h.events.at(-1).state, "failed");
  assert.equal(h.g.live.size, 0);
  fault.compile = false;
  await h.run({});
  assert.equal(h.count("restored"), 1);
  assert.equal(h.g.reads, reads + 2); // both probes run on the restored context
  assert.equal(h.g.gl.getError(), 0);
});

const contexts = h => h.events.filter(e => e.type === "context");
const states = (h, from) => contexts(h).slice(from).map(e => e.state);

test("generation advances only on leaving Active; hidden loss and restore resume the latest query", async t => {
  const h = await worker(t);
  await h.run({});
  const hide = hidden => h.send({ type: "visibility", hidden });
  await hide(true);
  await hide(true);
  let seen = contexts(h).length;
  h.lose();
  h.restore();
  h.restore();
  assert.deepEqual(states(h, seen), ["lost"], "a hidden restore is deferred");
  // Losing the context again cancels the deferred restore.
  h.lose();
  await hide(false);
  assert.deepEqual(states(h, seen), ["lost", "lost"]);
  // Lost: hiding, showing and submitting neither restore nor render.
  await hide(true);
  await hide(false);
  await h.send({ ...query, viewportId: 7 });
  assert.deepEqual(states(h, seen), ["lost", "lost"]);
  assert.equal(h.count("done"), 1);
  h.restore();
  await h.until(() => h.count("done") === 2);
  assert.deepEqual(states(h, seen), ["lost", "lost", "restoring", "active"]);
  assert.equal(h.events.filter(e => e.type === "done").at(-1).viewportId, 7);
  // One departure from Active so far (Active -> Hidden), despite two losses while away.
  assert.ok(contexts(h).slice(seen).every(e => e.generation === 1));

  // Hidden -> visible replays the query submitted while hidden.
  await hide(true);
  await h.send({ ...query, viewportId: 8 });
  assert.equal(h.frames.size, 0);
  await hide(false);
  await h.until(() => h.count("done") === 3);
  assert.equal(h.events.filter(e => e.type === "done").at(-1).viewportId, 8);

  // A cancel while hidden leaves nothing to resume.
  await hide(true);
  await h.send({ type: "cancel" });
  await hide(false);
  for (let i = 0; i < 20; i++) { await flush(); h.frame(); }
  assert.equal(h.count("done"), 3);
  seen = contexts(h).length;
  h.lose();
  assert.equal(contexts(h)[seen].generation, 4);
});

test("a failed context retries once on submit, then waits for the browser", async t => {
  const fault = {}, h = await worker(t, fault);
  await h.run({});
  h.lose();
  fault.compile = true;
  let seen = contexts(h).length;
  h.restore();
  assert.deepEqual(states(h, seen), ["restoring", "failed"]);

  // The first submit after a browser-driven failure retries the restore.
  seen = contexts(h).length;
  await h.send(query);
  assert.deepEqual(states(h, seen), ["restoring", "failed"]);

  // That retry failed too: the failure is permanent. Each submit is answered with
  // "failed" (so the client drops its dedupe key) but never probes the context again,
  // even once a probe would succeed. Visibility changes do not retry either.
  fault.compile = false;
  seen = contexts(h).length;
  await h.send(query);
  await h.send({ type: "visibility", hidden: true });
  await h.send({ ...query, viewportId: 9 });
  await h.send({ type: "visibility", hidden: false });
  assert.deepEqual(states(h, seen), ["failed", "failed"]);
  assert.ok(contexts(h).slice(seen).every(e => typeof e.reason === "string" && e.generation === 1));
  assert.equal(h.count("restored"), 0);
  assert.equal(h.g.live.size, 0);

  // A new browser restore leaves Failed cleanly and replays the latest query.
  seen = contexts(h).length;
  h.restore();
  await h.until(() => h.count("done") === 2);
  assert.deepEqual(states(h, seen), ["restoring", "active"]);
  assert.equal(h.events.filter(e => e.type === "done").at(-1).viewportId, 9);
  assert.equal(h.g.gl.getError(), 0);
});

test("a retry requested while hidden runs on show and is still the only one", async t => {
  const fault = {}, h = await worker(t, fault);
  await h.run({});
  h.lose();
  fault.compile = true;
  h.restore();
  await h.send({ type: "visibility", hidden: true });
  const seen = contexts(h).length;
  await h.send(query);
  assert.deepEqual(states(h, seen), [], "the retry is deferred");
  await h.send({ type: "visibility", hidden: false });
  await h.send(query);
  assert.deepEqual(states(h, seen), ["restoring", "failed", "failed"]);
});

// The worker's ABI module as the worker itself imports it (cache-busted by the Pages build).
async function workerAbi() {
  const spec = (await readFile(base, "utf8")).match(/"(\.\/abi\.js[^"]*)"/)[1];
  return (await import(new URL(spec, base).href)).Abi;
}
const rendererState = async h => {
  const before = h.events.length;
  await h.send({ type: "rendererState" });
  return h.events.slice(before).find(e => e.type === "rendererState");
};

for (const ending of ["cancelled", "failed"]) {
  test(`a ${ending} bilinear filter upgrade never leaves the mosaic sampling nearest`, async t => {
    const Abi = await workerAbi();
    const h = await worker(t);
    let mode = "pass";
    const { poll, residentStats } = Abi.prototype;
    // Rust omitted bilinear donors under the nearest plan (`filterRefresh`), and the replacement run
    // either never finishes (cancelled below) or fails when polled.
    t.mock.method(Abi.prototype, "residentStats", function () { return { ...residentStats.call(this), filterRefresh: true }; });
    t.mock.method(Abi.prototype, "poll", function (...args) {
      if (mode === "idle") return { code: 0 };
      if (mode === "fail") return { code: -1, message: "donor fetch failed", query: this.lastQuery };
      return poll.apply(this, args);
    });
    await h.run({ ...pairMosaic, resample: 0 });
    let state = await rendererState(h);
    assert.deepEqual([state.mode, state.bilinear, state.filter], ["local", false, "nearestPending"]);

    mode = ending === "cancelled" ? "idle" : "fail";
    await h.send({ type: "nativeStyle", seq: 1, style: { resample: 1 } });
    // The replacement is planned on a later macrotask, not inside the restyle's turn.
    assert.equal((await rendererState(h)).filter, "nearestPending");
    await new Promise(resolve => setTimeout(resolve, 5));
    if (ending === "cancelled") {
      state = await rendererState(h);
      assert.deepEqual([state.filter, state.bilinear, state.live], ["upgrading", false, true],
        "the upgrade samples nearest while it waits for its donors");
      await h.send({ type: "cancel" });
    } else {
      assert.ok(h.events.some(e => e.type === "error" && /donor fetch failed/.test(e.message)));
    }
    state = await rendererState(h);
    assert.equal(state.bilinear, true, `a ${ending} upgrade left the renderer on nearest sampling`);
    assert.equal(state.live, false);
    h.lose();
  });
}

test("GPU inspection never answers from tiles the screen has not drawn", async t => {
  const h = await worker(t);
  await h.run({ ...query, bounds: screenBounds });
  h.frame();
  const inspect = async () => (await h.send({ type: "inspect", seq: 1, x: 1041.5, y: 1957.5 }), h.events.at(-1));
  const drawn = await inspect();
  assert.ok(drawn.gpu?.valid && drawn.gpu.value > 0, JSON.stringify(drawn));
  const before = await rendererState(h);
  assert.equal(before.installedRevision, before.presentedRevision);

  // A new expression streams its new values into the renderer; no animation frame has run.
  const doubled = compileFormula("b0 * 2", { b0: 0 });
  const n = h.count("done");
  await h.send({ ...query, bounds: screenBounds, irBytes: doubled });
  for (let i = 0; i < 500 && h.count("done") === n; i++) await flush();
  assert.equal(h.count("done"), n + 1);
  const during = await rendererState(h);
  assert.ok(during.installedRevision > during.presentedRevision, "the renderer holds tiles the screen does not show");
  const stale = await inspect();
  assert.equal(stale.gpu, null, `answered with the undrawn frame's value ${stale.gpu?.value}`);
  assert.equal(stale.exact.value, 2 * drawn.gpu.value, "the engine's exact readout is not gated on the frame");

  h.frame();
  const shown = await inspect();
  assert.equal(shown.gpu.value, 2 * drawn.gpu.value);
  h.lose();
});

test("a Screen Patches fallback run streams from its first fragment instead of staying in planning", async t => {
  const h = await worker(t, { size: 64 });
  await h.run({});
  assert.ok(h.events.some(e => e.type === "fallback"));
  await h.send({ type: "runLog" });
  const states = h.events.findLast(e => e.type === "runLog").log.filter(e => e.kind === "render").map(e => e.state);
  assert.ok(states.includes("streaming") && !states.includes("installing"), states.join());
  assert.equal(states.at(-1), "done");
  h.lose();
});

async function exerciseMobile(makeWorker, compileFormula, fixture) {
  const worker = makeWorker();
  const canvas = document.createElement("canvas");
  document.body.append(canvas);
  const send = data => worker.postMessage(data);
  let failure;
  const waiters = new Map();
  worker.addEventListener("message", ({ data }) => {
    if (data.type === "error" || data.type === "fallback") {
      failure = Error(data.message ?? data.reason);
      for (const { reject } of waiters.values()) reject(failure);
    }
    waiters.get(data.type)?.resolve(data);
  });
  const wait = (type, action) => new Promise((resolve, reject) => {
    if (failure) return reject(failure);
    const timer = setTimeout(() => reject(Error("Timeout waiting for " + type)), 10000);
    waiters.set(type, { reject, resolve(data) {
      clearTimeout(timer);
      waiters.delete(type);
      resolve(data);
    } });
    action?.();
  });
  const bounds = [1016, 1952, 1048, 1984];
  const q = { type: "nativeTiles3857", bounds, sources: [fixture],
    irBytes: compileFormula("b0", { b0: 0 }), width: 192, height: 192, dpr: 3,
    arenaBytes: 1 << 24, bandRows: 4, vmin: 50, vmax: 180, rampKind: 0, resample: 1, mesh: false };
  try {
    const off = canvas.transferControlToOffscreen();
    await wait("ready", () => worker.postMessage({ type: "init", canvas: off, testHooks: true,
      deviceProfile: { mobile: true, deviceMemory: 4 } }, [off]));
    await wait("done", () => send(q));
    const pixels = () => wait("pixels", () => send({ type: "readPixels" }));
    async function settledPixels() {
      for (let i = 0; i < 60; i++) {
        const frame = await pixels();
        if (frame.counters.maxTaps === 24 && frame.width === q.width) return frame;
        await new Promise(resolve => setTimeout(resolve, 50));
      }
      throw Error("Idle renderer did not recover full resolution");
    }
    const control = (await settledPixels()).pixels;
    if (new Set(control).size < 16) throw Error("Empty native pixel control");
    for (let generation = 1; generation <= 5; generation++) {
      // A step credit advances one compressed chunk. Stop granting credits
      // at the first delivered strip, with the remaining bodies still gated.
      let steps = setInterval(() => send({ type: "netStep" }), 10);
      try {
        await wait("progress", () => send({ ...q, slowMo: "step", coldReload: true }));
      } finally { clearInterval(steps); }
      await wait("restored", () => send({ type: "testContextLoss" }));
      steps = setInterval(() => send({ type: "netStep" }), 2);
      try { await wait("done"); } finally { clearInterval(steps); }
      const frame = await settledPixels();
      const mismatch = control.findIndex((v, i) => v !== frame.pixels[i]);
      if (frame.glError || frame.counters.generation !== generation ||
          control.length !== frame.pixels.length || mismatch >= 0) {
        throw Error("Restore pixel comparison failed " + JSON.stringify({
          generation, glError: frame.glError, width: frame.width, controlBytes: control.length, mismatch,
        }));
      }
    }
    await wait("done", () => send({ ...q, mesh: true }));
    const times = [], widths = [];
    send({ type: "measureFrames" });
    for (let i = 0; i < 40; i++) {
      const shift = Math.sin(i * 0.2), zoom = 0.5 * Math.cos(i * 0.35);
      const m = await wait("frameSample", () => send({ type: "camera", width: 3072, height: 2400,
        dpr: 3, bounds: [1016 + shift, 1952 + zoom, 1048 + shift, 1984 - zoom] }));
      times.push(m.ms);
      widths.push(m.width);
    }
    const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
    // The first samples can still report the previous query's drawable before the
    // camera resize lands, so measure the governor's step-down from the burst peak.
    return { first: mean(times.slice(0, 3)), last: mean(times.slice(-10)), firstWidth: widths[0],
      peakWidth: Math.max(...widths), lastWidth: widths.at(-1) };
  } finally { worker.terminate(); canvas.remove(); }
}

// Exercise actual shader output and WEBGL_lose_context in a browser as well as
// the deterministic allocation/abort oracle above. CI's Ubuntu image has Chrome.
// Five software-GPU context recreations and the shared browser lock can exceed
// 90 s on Ubuntu CI runners and macOS. Each response and the measured frame-time ratio have their own gates.
test("Chrome SwiftShader preserves pixels over five interrupted restores and accelerates 3x DPR motion",
  { timeout: process.platform === "darwin" ? 300000 : 180000 }, async t => {
  const shells = process.platform === "darwin" ? await Array.fromAsync(glob(join(homedir(),
    "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))) : [];
  const chrome = process.env.CHROME_BIN ?? [...shells.sort().reverse(),"/usr/bin/google-chrome", "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
  if (!chrome) return t.skip("Set CHROME_BIN to run the WebGL2 pixel oracle");
  const release = await acquireChromeLock();
  const dir = await mkdtemp(join(tmpdir(), "rg-webgl-"));
  let browser, closed;
  t.after(async () => {
    browser?.kill();
    await closed;
    await rm(dir, { recursive: true, force: true, maxRetries: 4 });
    await release();
  });
  // File URLs keep the test offline. Supply HTTP range and MIME semantics to the
  // built worker, equivalent to serving the checked-in fixtures with a 206 server.
  await writeFile(join(dir, "worker.js"), `
    let gl, measure = false;
    const getContext = OffscreenCanvas.prototype.getContext;
    OffscreenCanvas.prototype.getContext = function(...args) {
      const ctx = getContext.apply(this, args);
      if (args[0] === "webgl2") gl = ctx;
      return ctx;
    };
    addEventListener("message", e => { if (e.data.type === "measureFrames") measure = true; });
    const raf = self.requestAnimationFrame.bind(self), pixel = new Uint8Array(4);
    self.requestAnimationFrame = cb => raf(stamp => {
      const start = performance.now();
      cb(stamp);
      if (measure) {
        // Include completion of asynchronous GPU work in the external clock.
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        postMessage({ type: "frameSample", ms: performance.now() - start, width: gl.canvas.width });
      }
    });
    const localFetch = self.fetch.bind(self);
    self.fetch = async (url, opts) => {
      const file = await localFetch(url, { signal: opts?.signal });
      if (!opts?.headers?.Range) return new Response(await file.arrayBuffer(),
        { headers: { "Content-Type": "application/wasm" } });
      const bytes = new Uint8Array(await file.arrayBuffer());
      const [, first, last] = opts.headers.Range.match(/bytes=(\\d+)-(\\d+)/);
      const end = Math.min(Number(last) + 1, bytes.length);
      return new Response(bytes.subarray(Number(first), end), { status: 206,
        headers: { "Content-Range": "bytes " + first + "-" + (end - 1) + "/" + bytes.length } });
    };
    import ${JSON.stringify(base.href)};
  `);
  const page = join(dir, "test.html");
  await writeFile(page, `<canvas></canvas><script type="module">
    try {
      const { compileFormula } = await import(${JSON.stringify(new URL("./expr.js", base).href)});
      const worker = new Worker("./worker.js", { type: "module" });
      worker.onerror = e => console.log("RG_WEBGL_RESULT " + JSON.stringify({ error: e.message + " at " + e.filename }));
      const result = await (${verifyNative.toString()})(worker,
        document.querySelector("canvas").transferControlToOffscreen(), compileFormula,
        ${JSON.stringify(new URL("../demo", import.meta.url).href)});
      worker.terminate();
      const burst = await (${exerciseMobile.toString()})(() => new Worker("./worker.js", { type: "module" }),
        compileFormula, ${JSON.stringify(new URL("../demo/fixtures/seam_3857.tif", import.meta.url).href)});
      console.log("RG_WEBGL_RESULT " + JSON.stringify({ pixels: result.pixels, burst }));
    } catch (err) {
      console.log("RG_WEBGL_RESULT " + JSON.stringify({ error: String(err.stack ?? err) }));
    }
    </script>`);
  const processFlags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
  browser = spawn(chrome, ["--headless", "--no-sandbox", ...processFlags, "--disable-gpu-compositing", "--use-gl=angle", "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader", "--allow-file-access-from-files", "--enable-logging=stderr",
    "--disable-background-networking", "--disable-dev-shm-usage", "--user-data-dir=" + join(dir, "profile"),
    pathToFileURL(page).href], { stdio: ["ignore", "ignore", "pipe"] });
  closed = new Promise(resolve => browser.once("close", resolve));
  const lines = createInterface({ input: browser.stderr });
  for await (const line of lines) {
    const match = line.match(/RG_WEBGL_RESULT (\{.*\})", source:/);
    if (!match) continue;
    const result = JSON.parse(match[1]);
    assert.ok(!result.error, result.error);
    assert.equal(result.pixels, 65536);
    t.diagnostic("SwiftShader 3x DPR " + JSON.stringify(result.burst));
    assert.ok(result.burst.lastWidth < result.burst.peakWidth, "governor never lowered the 3x DPR drawable");
    assert.ok(result.burst.last <= 0.75 * result.burst.first, "3x DPR pan/zoom burst missed its frame-time target");
    return;
  }
  assert.fail("Chrome exited before reporting its WebGL2 pixel comparison");
});

test("issue #125: runQuery defers canvas resize to drawFrame so a live frame is never cleared off-frame", async t => {
  const h = await worker(t);
  await h.run({ ...pairMosaic, width: 192, height: 192, dpr: 1 });
  assert.equal(h.canvas.width, 192);
  assert.equal(h.canvas.height, 192);
  const doneBefore = h.events.findLast(e => e.type === "done").proof;
  // Submit a new query with a smaller target size: runQuery must NOT mutate canvas.width/height
  // synchronously before drawFrame() runs.
  await h.send({ ...pairMosaic, width: 128, height: 128, dpr: 1 });
  assert.equal(h.canvas.width, 192, "canvas width must not mutate synchronously in runQuery");
  assert.equal(h.canvas.height, 192, "canvas height must not mutate synchronously in runQuery");
  // Drive frames until done and one present frame: drawFrame() performs the resize right before drawing.
  for (let i = 0; i < 200 && h.events.filter(e => e.type === "done").length < 2; i++) {
    await flush();
    h.frame();
  }
  h.frame();
  assert.equal(h.canvas.width, 128, "drawFrame must apply the deferred resize");
  assert.equal(h.canvas.height, 128, "drawFrame must apply the deferred resize");
  await h.send({ type: "readPixels" });
  const after = h.events.at(-1).counters;
  assert.equal(after.resizes, doneBefore.resizes + 1);
  h.lose();
  assert.equal(h.g.live.size, 0);
});

test("issue #125: deferred drawable shrink never gives Rust premature credit or overruns gpuBytes cap", async t => {
  const h = await worker(t);
  await h.run({ ...pairMosaic, width: 192, height: 192, dpr: 1 });
  assert.equal(h.canvas.width, 192);
  // Track peak GL bytes across a deferred shrink query (192x192 -> 64x64) with a tight cap
  // while the old 192x192 drawing buffer is still physically allocated in WebGL.
  const tightCap = h.g.bytes + 64 * 1024;
  let peakBytes = h.g.bytes;
  await h.send({ ...pairMosaic, width: 64, height: 64, dpr: 1, gpuBytes: tightCap });
  peakBytes = Math.max(peakBytes, h.g.bytes);
  assert.equal(h.canvas.width, 192, "shrink must still be deferred until drawFrame");
  assert.ok(peakBytes <= tightCap, `deferred shrink overran cap: ${peakBytes} > ${tightCap}`);
  for (let i = 0; i < 200 && h.events.filter(e => e.type === "done").length < 2; i++) {
    await flush();
    peakBytes = Math.max(peakBytes, h.g.bytes);
    h.frame();
    peakBytes = Math.max(peakBytes, h.g.bytes);
  }
  h.frame();
  assert.equal(h.canvas.width, 64);
  assert.ok(peakBytes <= tightCap, `peak GL bytes ${peakBytes} exceeded cap ${tightCap}`);
  h.lose();
  assert.equal(h.g.live.size, 0);
});

test("a lost draw leaves display uninspectable while preserving exact readout, and restoration republishes normally", async t => {
  const fault = {};
  const h = await worker(t, fault);
  await h.run({});
  h.frame();

  const readState = async () => {
    const before = h.events.length;
    await h.send({ type: "rendererState" });
    return h.events.slice(before).find(e => e.type === "rendererState");
  };
  const inspect = async (seq) => {
    const before = h.events.length;
    await h.send({ type: "inspect", x: 1020.5, y: 1980.5, seq });
    return h.events.slice(before).find(e => e.type === "inspected" && e.seq === seq);
  };

  let s = await readState();
  assert.equal(s.inspectable, true, "healthy presented frame is inspectable");
  const healthy = await inspect(1);
  assert.ok(healthy.gpu?.valid, "healthy frame has valid GPU lookup");
  assert.ok(healthy.exact?.valid, "healthy frame has valid exact lookup");

  // Simulate GL context loss detected inside drawFrame (frame.kind === "lost")
  // before the browser delivers the asynchronous webglcontextlost event.
  fault.lost = true;
  await h.send({ type: "camera", bounds, width: 192, height: 192, dpr: 3 });
  h.frame();

  s = await readState();
  assert.equal(s.inspectable, false, "lost draw must keep display unpainted / uninspectable");
  const lostHit = await inspect(2);
  assert.equal(lostHit.gpu, null, "GPU lookup must be null when display is uninspectable after lost draw");
  assert.ok(lostHit.exact?.valid, "exact engine readout must still be preserved");

  // Context loss + restoration republishes normally.
  fault.lost = false;
  const doneBefore = h.count("done");
  h.lose();
  h.restore();
  await h.until(() => h.count("done") > doneBefore);
  h.frame();

  s = await readState();
  assert.equal(s.inspectable, true, "restored frame must be inspectable again");
  const restored = await inspect(3);
  assert.ok(restored.gpu?.valid, "restored frame has valid GPU lookup");
  assert.ok(restored.exact?.valid, "restored frame has valid exact lookup");
  h.lose();
  assert.equal(h.g.live.size, 0);
});
