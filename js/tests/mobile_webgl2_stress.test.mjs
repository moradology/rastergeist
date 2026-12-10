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
import { GpuLedger, NativeRenderer, createTexture } from "../../dist/host/gl_native.js";
import { gpu } from "./gl_mock.mjs";
import { v3Wrap } from "./maplibre_harness.mjs";
import { compileFormula } from "../../dist/host/expr.js";

const base = new URL("../../dist/host/worker.js", import.meta.url);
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
// Below its floor a frame may paint only coarse tiles: none of `fine` (the textures a settled
// frame at the planned camera draws), and at most one draw per coarse tile of the manifest
// (`tiles` of a readPixels reply).
function assertCoarseOnly(drawn, fine, tiles) {
  for (const tex of drawn) assert.ok(!fine.has(tex), "a fine tile was drawn below the coverage floor");
  const coarse = tiles.filter(t => t.level === 1).length;
  assert.ok(drawn.size <= coarse, `${drawn.size} tiles drawn below the floor, ${coarse} coarse`);
}
// Textures of the data-pass draws `fn` submits.
async function drawnTiles(h, fn) {
  h.g.log = [];
  try {
    await fn();
    return new Set(h.g.log.filter(e => e.op === "draw").map(e => e.tile));
  } finally {
    h.g.log = null;
  }
}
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

function manifest(pan, size, cells) {
  const count = 4, nv = (cells+1)**2, ni = 6*cells*cells;
  const vertices = 24 + 80*count;
  const bytes = new Uint8Array(vertices + count*(nv*24+ni*2));
  const dv = new DataView(bytes.buffer), word = (p, n) => dv.setUint32(p, n, true);
  word(0, count); word(4, cells); word(20, count*nv);
  for (let i = 0; i < count; i++) {
    const p = 24+80*i;
    word(p, i); word(p+4, +(i===0)); word(p+8, pan+i);
    word(p+16, size); word(p+20, size); word(p+40, i*nv); word(p+44, nv);
    word(p+48, i*ni); word(p+52, ni); word(p+72, +(i===0)); word(p+76, cells);
  }
  return bytes;
}

// Rust owns residency; these tests execute a hand-written command stream. `commands` default to
// one ALLOC per record (group 0), the first manifest of a fresh renderer.
let sequence = 0;
const v3 = (blob, commands = [0, 1, 2, 3].map(id => [4, id, 0, 0, 0])) => v3Wrap(++sequence, commands, blob);

test("incremental manifest installation yields per tile and matches the synchronous install", () => {
  const install = (stepwise) => {
    const g = gpu(), gl = g.gl;
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
    const bytes = v3(manifest(3, 1024, 8));
    let yields = 0;
    if (stepwise) {
      const job = r.manifestSteps(bytes);
      for (let step = job.next(); !step.done; step = job.next()) {
        yields++;
        assert.equal(r.installing, true, "draws are suspended mid-install");
      }
    } else {
      r.manifest(bytes);
    }
    assert.equal(r.installing, false);
    const frame = r.draw([-10, -10, 10, 10], 20, 20, true);
    const state = { yields, visible: r.visible.map((t) => t?.key ?? null), gpu: r.gpuBytes, labels: frame.labels.length };
    r.dispose();
    assert.equal(g.live.size, 0);
    return state;
  };
  const stepwise = install(true), whole = install(false);
  // One yield after the command prelude, then one between each of the four tiles.
  assert.equal(stepwise.yields, 4);
  assert.deepEqual({ ...stepwise, yields: 0 }, { ...whole, yields: 0 });
});

test("executing Rust's evict/alloc commands keeps exact GL accounting and a bounded allocation peak", () => {
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  assert.equal(r.byteCap, cap);
  for (let i = 0; i < 40; i++) {
    const pan = i % 2 ? i : i + 3, size = i % 3 ? 1024 : 896, cells = [8, 16, 32][i % 3];
    // The ledger's answer for a view that replaces the previous one: evict all four, allocate four.
    const commands = [...[...r.tiles.values()].map(t => [2, 0, t.ifd, t.tx, t.ty]), ...[0, 1, 2, 3].map(id => [4, id, 0, 0, 0])];
    r.manifest(v3(manifest(pan, size, cells), commands));
    assert.equal(r.gpuBytes, g.bytes);
    assert.equal(r.peakGpuBytes, g.peak);
    assert.ok(g.peak <= cap, String(g.peak));
    assert.equal(r.tiles.size, 4);
    assert.equal(r.v3.divergences, 0);
  }
  const a = r.draw([-10,-10,10,10], 20, 20, true), label = a.labels[0];
  assert.equal(r.draw([-10,-10,10,10], 20, 20, true), a);
  assert.equal(a.labels[0], label);
  r.dispose();
  assert.equal(g.live.size, 0);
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
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (!options?.headers?.Range) return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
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
  return { canvas, g, events, frames, send, frame, run, count, until, held, lose,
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

test("five mid-stream losses retire all objects, stale frames, paced gates and range bodies", async t => {
  const h = await worker(t);
  h.g.uploadCost = 6;
  h.hold(true);
  await h.send({ ...query, slowMo: "paced", coldReload: true });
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
  assert.equal(h.events.at(-1).counters.pagedLedger.complete, 2);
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
  const texSubImage2D = h.g.gl.texSubImage2D.bind(h.g.gl);
  let tripped = false;
  h.g.gl.texSubImage2D = (...args) => {
    texSubImage2D(...args);
    if (!tripped && h.g.uploads >= 1) {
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
  // The simulated full-cost control draws five individual tile textures.
  const h = await worker(t, {}, { pagedNative: false });
  await h.run({});
  const pan = () => h.send({ type: "camera", bounds, width: 192, height: 192, dpr: 3 });
  await pan();
  h.frame();
  const uploads = h.g.uploads, expected = h.g.sample;
  assert.equal(expected, 97); // first texel of the bottom-right fine tile
  h.g.load = 27;
  async function trace() {
    const times = [];
    for (let i = 0; i < 100; i++) {
      await pan();
      h.g.drawCost = 0;
      h.frame();
      times.push(h.g.drawCost);
      assert.equal(h.g.sample, expected);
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

// Mosaic geometry v3: [magic, version] + the single-view header, then 88 B records ending
// with the painter scene and the gutter owner band ([x, y], default uncapped). Positions
// equal pixel coordinates.
function mosaicManifest(records, size = 4) {
  const nv = 4, ni = 6, vertices = 32 + 88*records.length;
  const bytes = new Uint8Array(vertices + records.length*(nv*24+ni*2));
  const dv = new DataView(bytes.buffer), word = (p, n) => dv.setUint32(p, n, true);
  word(0, 0x52474d32); word(4, 3); word(8, records.length); word(12, 1); word(28, records.length*nv);
  records.forEach(({ scene, tx = 0, level = 0, band = [0, 0] }, i) => {
    const p = 32+88*i;
    word(p, i); word(p+8, tx); word(p+16, size); word(p+20, size);
    word(p+40, i*nv); word(p+44, nv); word(p+48, i*ni); word(p+52, ni);
    [0, 0, size, size].forEach((v, j) => dv.setFloat32(p+56+4*j, v, true));
    word(p+72, level); word(p+76, 1); word(p+80, scene); word(p+84, band[0] | band[1] << 16);
    [[0,0],[size,0],[0,size],[size,size]].forEach(([x, y], k) => {
      const v = vertices + 24*(i*nv+k);
      dv.setFloat32(v, x, true); dv.setFloat32(v+4, y, true);
      dv.setFloat32(v+16, x, true); dv.setFloat32(v+20, y, true);
    });
    // Tile-local indices of the one-cell row-major grid, as rg-mesh packs them.
    [0, 1, 3, 0, 3, 2].forEach((index, k) => dv.setUint16(vertices + 24*nv*records.length + 2*(i*ni+k), index, true));
  });
  return bytes;
}

test("a repeated binding paints at its last painter index, as planned", () => {
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  r.layer("mosaic", "b0");
  // A/B/A: the planner keeps A at index 2, so the top A may certify B hidden.
  r.setScenes(["A", "B", "A"]);
  r.manifest(v3(mosaicManifest([{ scene: 1 }, { scene: 2 }]), [[4, 0, 1, 0, 0], [4, 1, 2, 0, 0]]));
  assert.deepEqual(r.drawTiles.map(t => t.key), ["B|0/0/0", "A|0/0/0"]);
  r.dispose();
  assert.equal(g.bytes, 0);
});

test("the renderer reports each coarse tile it drops, once, before its first yield", () => {
  const g = gpu(), gl = g.gl;
  // Painter order: A's fine (0) and coarse (1) tiles, then B's (2, 3).
  const records = [{ scene: 0 }, { scene: 0, tx: 9, level: 1 }, { scene: 1, tx: 1 }, { scene: 1, tx: 8, level: 1 }];
  const install = (skip = [], edit) => {
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
    r.layer("mosaic", "b0");
    r.setScenes(["A", "B"]);
    const bytes = mosaicManifest(records);
    edit?.(new DataView(bytes.buffer));
    // Rust's ledger names the coarse tiles it skips for the GPU budget (SKIP) up front.
    const commands = [...skip.map(id => [3, id, 0, 0, 0]),
      ...records.map((rec, id) => [4, id, rec.scene, 0, 0]).filter(([, id]) => !skip.includes(id))];
    const reports = [];
    const job = r.manifestSteps(v3(bytes, commands), ids => reports.push(ids));
    assert.equal(job.next().done, false);
    // Before any tile is created: the engine hears of it before it polls again.
    const early = structuredClone(reports);
    for (const _ of job);
    return { r, early, reports };
  };
  // Only B's (upper) coarse tile exceeds MAX_TEXTURE_SIZE (4096 in the mock).
  const wide = install([], dv => dv.setUint32(32 + 88 * 3 + 16, 5000, true));
  assert.deepEqual(wide.early, [[3]]);
  assert.deepEqual(wide.reports, [[3]]);
  assert.ok(wide.r.visible[1]?.tex && !wide.r.visible[3]);
  assert.ok(wide.r.coarseDroppedViews.has(wide.r.viewSerial), "its coarse level may not preview it");
  // The residency ledger skips both coarse tiles for the budget.
  const tight = install([1, 3]);
  assert.deepEqual(tight.early, [[1, 3]]);
  assert.deepEqual(tight.reports, [[1, 3]]);
  // Nothing dropped: an empty report, the acknowledgment that enables coarse witnesses.
  const none = install();
  assert.deepEqual(none.early, [[]]);
  assert.deepEqual(none.reports, [[]]);
  assert.ok(!none.r.coarseDroppedViews.has(none.r.viewSerial));
  for (const { r } of [wide, tight, none]) r.dispose();
  assert.equal(g.bytes, 0);
});

test("the scalar sampler caps gutter taps at each tile's owner band", () => {
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  r.layer("mosaic", "b0");
  r.setScenes(["A", "B"]);
  r.manifest(v3(mosaicManifest([{ scene: 0, band: [5, 3] }, { scene: 1, tx: 1 }]), [[4, 0, 0, 0, 0], [4, 1, 1, 0, 0]]));
  for (const t of r.visible) t.readyRows = t.genRows = t.h;
  g.log = [];
  r.draw([-1, -1, 9, 9], 10, 10, false);
  const bands = g.log.filter(e => e.op === "draw").map(e => e.band);
  g.log = null;
  // Single-view and band-less records leave the sampler uncapped (0).
  assert.deepEqual(bands, [[5, 3], [0, 0]]);
  assert.deepEqual(r.visible.map(t => t.band), [[5, 3], [0, 0]]);
  r.dispose();
});

test("mosaic tiles share the ledger, key residency by scene and resolve the drawn painter", () => {
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  r.layer("mosaic", "b0");
  r.setScenes(["A", "B"]);
  // The same TIFF tile in two scenes is two textures; B's coarse underlay draws first.
  r.manifest(v3(mosaicManifest([{ scene: 0 }, { scene: 1 }, { scene: 1, tx: 9, level: 1 }]),
    [[4, 0, 0, 0, 0], [4, 1, 1, 0, 0], [4, 2, 1, 0, 0]]));
  assert.deepEqual([...r.tiles.keys()], ["A|0/0/0", "B|0/0/0", "B|0/9/0"]);
  assert.equal(r.gpuBytes, g.bytes);
  const fill = (id, words) => r.upload([1, id, 0, id === 2 ? 9 : 0, 0, 0, 4, 4, 4, 3], Uint32Array.from(words));
  const encode = v => (new Uint32Array(Float32Array.of(v).buffer)[0] ^ 0x7f800000) >>> 0;
  fill(0, Array(16).fill(encode(1)));
  fill(1, Array.from({ length: 16 }, (_, i) => i < 8 ? 0 : encode(2)));
  fill(2, Array(16).fill(encode(3)));
  assert.deepEqual(r.drawTiles.map(t => t.key), ["A|0/0/0", "B|0/9/0", "B|0/0/0"]);
  // B's valid rows win. While streaming, B's nodata reveals B's own coarse underlay.
  assert.deepEqual([r.lookup(1.5, 3.5).value, r.lookup(1.5, 3.5).scene], [2, 1]);
  assert.deepEqual([r.lookup(1.5, 0.5).value, r.lookup(1.5, 0.5).scene], [3, 1]);
  r.commit();
  // A finished mosaic stops drawing underlays, so B's nodata now reveals A beneath.
  assert.deepEqual(r.drawTiles.map(t => t.key), ["A|0/0/0", "B|0/0/0"]);
  assert.deepEqual([r.lookup(1.5, 0.5).value, r.lookup(1.5, 0.5).scene], [1, 0]);
  assert.equal(r.lookup(9, 9), null);
  r.draw([-1, -1, 5, 5], 8, 8, true);
  // Inserting a bottom scene renumbers painters without touching residency.
  r.setScenes(["C", "A", "B"]);
  assert.deepEqual([...r.tiles.keys()], ["A|0/0/0", "B|0/0/0", "B|0/9/0"]);
  assert.deepEqual(r.lookup(1.5, 0.5).scene, 1);
  // Dropping A hides it at once; Rust's next manifest evicts it (and B's old underlay) by name.
  r.setScenes(["B"]);
  assert.deepEqual(r.drawTiles.map(t => t.key), ["B|0/0/0"]);
  r.manifest(v3(mosaicManifest([{ scene: 0 }]), [[2, 0, 0, 0, 0], [2, 1, 0, 9, 0]]));
  assert.deepEqual([...r.tiles.keys()], ["B|0/0/0"]);
  assert.equal(r.gpuBytes, g.bytes);
  assert.equal(r.v3.divergences, 0);
  // A single-view manifest does not fit a mosaic renderer.
  assert.throws(() => r.manifest(v3(manifest(0, 32, 8), [])), /mosaic mode/);
  // A mode switch evicts nothing itself: the tiles go stale (undrawn) until Rust's CLEAR_LAYER.
  r.setScenes(null);
  assert.equal(r.stale, true);
  assert.equal(r.tiles.size, 1);
  assert.deepEqual(r.drawTiles, []);
  r.dispose();
  assert.equal(g.bytes, 0);
  assert.equal(g.live.size, 0);
});

test("dropped scene pixels stay drawable under incoming rows across interrupted pans", () => {
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  const encoded = v => (new Uint32Array(Float32Array.of(v).buffer)[0] ^ 0x7f800000) >>> 0;
  // Each scene's tile is binding group `group` in Rust's ledger.
  const view = (key, group, commands = []) => {
    r.setScenes([key]);
    r.manifest(v3(mosaicManifest([{ scene: 0 }]), [...commands, [4, 0, group, 0, 0]]));
  };
  const upload = (row, rows, v) =>
    r.upload([1, 0, 0, 0, 0, row, rows, 4, 4, 3], new Uint32Array(rows * 4).fill(encoded(v)));
  const sample = y => r.lookup(1.5, y)?.value;
  r.layer("mosaic", "b0");
  view("A", 0);
  upload(0, 4, 1);
  r.commit();
  view("B", 1);
  assert.deepEqual(r.paintTiles.map(t => t.prefix), ["A", "B"]);
  const before = g.draws;
  r.draw([0,0,4,4], 4, 4, false);
  assert.equal(g.draws - before, 2);
  assert.equal(sample(3.5), 1);
  upload(0, 2, 2);
  assert.deepEqual([sample(.5), sample(3.5)], [2,1]);
  // B is superseded mid-tile: its rows and A's stay drawable under C's.
  view("C", 2);
  assert.deepEqual([sample(.5), sample(3.5)], [2,1]);
  upload(0, 4, 3);
  r.commit();
  assert.deepEqual(r.paintTiles.map(t => t.prefix), ["C"]);
  assert.equal(sample(3.5), 3);
  // Only Rust's ledger releases the old scenes' textures, by name.
  assert.equal(r.tiles.size, 3);
  view("D", 3, [[2, 0, 0, 0, 0], [2, 1, 0, 0, 0], [2, 2, 0, 0, 0]]);
  assert.deepEqual([...r.tiles.values()].map(t => t.prefix), ["D"]);
  assert.equal(r.gpuBytes, g.bytes);
  assert.equal(r.v3.divergences, 0);
  r.dispose();
  assert.equal(g.live.size, 0);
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
  assert.ok(result().stats.bytesBlocks >= 8192);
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
  assert.ok(cold.stats.bytesBlocks >= 8192);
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
  await h.until(() => h.count("progress") >= 1);
  h.lose();
  assert.equal(h.g.live.size, 0);
  assert.equal(h.g.bytes, 0);
  h.restore();
  await h.until(() => h.count("done") === 1);
  const done = h.events.filter(e => e.type === "done").at(-1);
  assert.equal(done.proof.gpuBytes, h.g.bytes);
  assert.ok(h.g.peak <= cap);
  assert.deepEqual(done.fetchedUrls.toSorted(), ["https://test.invalid/a.tif", "https://test.invalid/b.tif"]);
  await h.send({ type: "readPixels" });
  const pixels = h.events.at(-1);
  assert.equal(pixels.glError, 0);
  // Every top-scene tile streams. Dynamic coverage may cancel a lower-scene
  // tile that valid upper data hides; such a tile stays empty.
  const top = pixels.tiles.filter(t => t.key.startsWith("2,"));
  assert.ok(top.length && top.every(t => t.rows === 32));
  assert.ok(pixels.tiles.every(t => t.key.includes("|") && (t.rows === 32 || (t.rows === 0 && !top.includes(t)))));
  await h.run(mosaic);
  const warm = h.events.filter(e => e.type === "done").at(-1);
  assert.equal(warm.httpGets, 0);
  assert.equal(warm.fragsEmitted, 0);
  // A scene rejected by the client is rejected by the worker too.
  await h.send({ ...mosaic, rgbIrBytes: [query.irBytes, query.irBytes, query.irBytes] });
  assert.match(h.events.at(-1).message, /RGB mosaics are not supported/);
  h.events.pop();
  h.lose();
  assert.equal(h.g.live.size, 0);
});

test("coarse witnesses need the host's drop acknowledgment; reported drops stream the lower coarse tile", async t => {
  // Two copies of one raster: the upper coarse tile is an exact witness for
  // the lower one. At 160 KiB the renderer draws both, and the worker
  // acknowledges with an empty report, so the engine cancels the lower one.
  // At 128 KiB the planner keeps both, but Rust's residency ledger, which also
  // charges the drawable and its floor, SKIPs both. The worker reports them
  // before polling again, so the engine fetches the lower coarse tile rather
  // than cancelling it behind an upper tile that is never drawn. An engine told
  // nothing (an older host) cannot tell silence from "none dropped": it never
  // lets a coarse tile witness, so it streams both.
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const run = async (t, report, gpuBytes) => {
    const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes };
    delete mosaic.sources;
    const calls = [];
    // A silent host (one that predates the report) never tells the engine anything.
    const h = await worker(t, {}, { intercept: { 42: c => {
      calls.push({ ids: [...c.words.slice(3)], views: h.count("nativeView") });
      return report ? c.run() : c.reply(31, 1);
    } } });
    await h.run(mosaic);
    await h.send({ type: "readPixels" });
    const pixels = h.events.at(-1), done = h.events.findLast(e => e.type === "done");
    h.lose();
    return { calls, pixels, done };
  };
  const units = r => r.done.stats.unitsEmitted, rows = r => r.done.proof.rows;
  let acked, silent, reported;
  await t.test("acknowledged, none dropped", async t => {
    const r = acked = await run(t, true, 160 * 1024);
    assert.equal(r.pixels.coarseDropped, false);
    assert.equal(r.pixels.tiles.filter(tile => tile.level === 1).length, 2, "both coarse tiles drawn");
    // Reported while installing the manifest, before its nativeView event.
    assert.deepEqual(r.calls, [{ ids: [], views: 0 }]);
  });
  await t.test("silent host, none dropped", async t => {
    const r = silent = await run(t, false, 160 * 1024);
    assert.equal(r.calls.length, 1, "the worker always reports; the engine never hears it here");
    assert.equal(r.pixels.coarseDropped, false);
  });
  await t.test("reported drops", async t => {
    const r = reported = await run(t, true, 128 * 1024);
    assert.equal(r.pixels.coarseDropped, true, "the renderer skipped the planned underlays");
    assert.deepEqual(r.pixels.tiles.filter(tile => tile.level === 1), []);
    assert.equal(r.calls.length, 1, JSON.stringify(r.calls));
    assert.equal(r.calls[0].views, 0);
    assert.equal(r.calls[0].ids.length, 2, "both coarse tiles");
    assert.equal(r.pixels.painted, true);
  });
  // Only the acknowledged empty report lets the upper coarse tile cancel the
  // lower one; silence and reported drops both stream it in full.
  for (const r of [silent, reported]) {
    assert.ok(units(r) > units(acked), `${units(r)} vs ${units(acked)} units`);
    assert.ok(rows(r) > rows(acked), `${rows(r)} vs ${rows(acked)} rows`);
  }
  assert.equal(units(silent), units(reported));
});

test("a budget-limited mosaic never draws below 1/8 of the planned camera", async t => {
  // Coverage cancellation pads by one planned pixel. At <= 1/16 of that size,
  // 4-bit vertex snapping could move an edge across a padded proof. A budget
  // that only fits a smaller drawable fails the query instead.
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  // Rust's ledger charges the drawable as it is: tight caps fail explicitly (no retry).
  for (const kb of [16, 32]) {
    const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: kb * 1024 };
    delete mosaic.sources;
    const n = h.events.length;
    await h.send(mosaic);
    // until() rejects on any error event; this budget expects one.
    await h.until(() => h.events.slice(n).some(e => e.type === "done" || e.type === "error"))
      .catch(() => {});
    if (!h.events.slice(n).some(e => e.type === "done")) {
      // Expected: no planner budget leaves room for the floored drawable.
      assert.match(h.events.findLast(e => e.type === "error").message, /budget/);
      h.events.splice(n);
      continue;
    }
    await h.send({ type: "readPixels" });
    const { width, height } = h.events.at(-1);
    // The mobile tier plans the 192 px, 3x DPR view at 64 CSS px.
    assert.ok(width >= 8 && height >= 8, `${kb} KiB: drawable ${width}x${height}`);
  }
  assert.ok(h.count("done") >= 1);
  h.lose();
});

test("an exact-only mosaic needs no floor: zooming far out neither blanks it nor raises the drawable", async t => {
  // Two copies of one raster plan bit-identical meshes: every overlap proof
  // is an exact witness, independent of the drawable resolution.
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 256 * 1024 };
  delete mosaic.sources;
  await h.run(mosaic);
  await h.send({ type: "readPixels" });
  const planned = h.events.at(-1);
  assert.equal(planned.needsDrawFloor, false);
  assert.equal(planned.painted, true);
  // 32x wider: a floored mosaic would need 256 px (budget-capped near 156).
  await h.send({ type: "camera", bounds: widened(bounds) });
  const draws = h.g.draws;
  h.frame();
  assert.ok(h.g.draws > draws, "an exact-only mosaic was blanked when zoomed out");
  await h.send({ type: "readPixels" });
  const wide = h.events.at(-1);
  assert.equal(wide.painted, true);
  assert.equal(wide.preview, false);
  // Neither the floor nor anything else forced the drawable above the
  // quality-fitted size it had at the planned camera.
  assert.ok(wide.width <= planned.width && wide.height <= planned.height,
    `drawable ${wide.width}x${wide.height} vs ${planned.width}x${planned.height}`);
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.ok(h.events.at(-1).gpu, "inspection answers for the painted tiles");
  // A slow GPU may still lower quality: nothing floors the drawable.
  h.g.load = 40;
  for (let i = 0; i < 40; i++) {
    await h.send({ type: "camera", bounds: widened(bounds, 16 + (i % 2)) });
    h.frame(50);
  }
  h.g.load = 0;
  await h.send({ type: "readPixels" });
  assert.ok(h.events.at(-1).width < wide.width, `quality governor held at ${h.events.at(-1).width}`);
  h.lose();
});

test("below its floor a screen-proof mosaic previews only its coarse tiles", async t => {
  const h = await worker(t);
  const mosaic = { ...screenMosaic, gpuBytes: 256 * 1024 };
  await h.run(mosaic);
  h.frame();
  await h.send({ type: "readPixels" });
  const planned = h.events.at(-1);
  assert.equal(planned.needsDrawFloor, true, "lower tiles cancelled by the padded screen grid need the floor");
  assert.equal(planned.painted, true);
  assert.equal(planned.preview, false);
  const coarse = planned.tiles.filter(t => t.level === 1 && t.rows > 0);
  assert.ok(coarse.length >= 2, JSON.stringify(planned.tiles));
  assert.ok(planned.tiles.some(t => t.level === 0 && t.rows > 0));
  // A settled frame at the planned camera draws only fine tiles.
  await h.send({ type: "camera", bounds: screenBounds });
  const fine = await drawnTiles(h, () => h.frame());
  assert.ok(fine.size > 0);
  h.frame(200);
  const labels = () => h.events.findLast(e => e.type === "manifestLabels").labels;
  assert.ok(labels().length);
  // Prime the pan cache ring with whole-pixel pans.
  const px = (screenBounds[2] - screenBounds[0]) / 192;
  for (let i = 1; i <= 3; i++) {
    await h.send({ type: "camera", bounds: [screenBounds[0] + i * px, screenBounds[1], screenBounds[2] + i * px, screenBounds[3]] });
    h.frame();
  }
  assert.ok(h.g.presents > 0, "the ring presents resident pans");
  await h.send({ type: "readPixels" });
  const { fullDraws } = h.events.at(-1).counters, presents = h.g.presents;
  // 32x wider: 64 planned px need 256 px; the 192 px viewport cannot reach it.
  const wide = widened(screenBounds);
  await h.send({ type: "camera", bounds: wide });
  const preview = await drawnTiles(h, () => h.frame());
  assert.equal(preview.size, coarse.length, "the preview draws each resident coarse tile");
  for (const tex of preview) assert.ok(!fine.has(tex), "a fine tile was drawn below the floor");
  // Whole-pixel pans below the floor never re-present the ring.
  const wpx = (wide[2] - wide[0]) / 192;
  const panned = await drawnTiles(h, async () => {
    for (let i = 1; i <= 3; i++) {
      await h.send({ type: "camera", bounds: [wide[0] + i * wpx, wide[1], wide[2] + i * wpx, wide[3]] });
      h.frame();
    }
  });
  for (const tex of panned) assert.ok(!fine.has(tex), "a fine tile was drawn below the floor");
  assert.equal(h.g.presents, presents, "no cached frame re-presented below the floor");
  assert.deepEqual(labels(), [], "the preview retracts labels");
  await h.send({ type: "readPixels" });
  const below = h.events.at(-1);
  assert.equal(below.painted, false, "GPU inspection never answers from preview pixels");
  assert.equal(below.preview, true);
  assert.ok(below.width < 256 && below.width > 150, `drawable ${below.width}x${below.height}`);
  // The preview is neither a full draw nor a quality sample.
  assert.equal(below.counters.fullDraws, fullDraws);
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.equal(h.events.at(-1).gpu, null);
  // Back at the planned camera the next frame shades the fine tiles afresh.
  await h.send({ type: "camera", bounds: screenBounds });
  const again = await drawnTiles(h, () => h.frame());
  assert.ok([...fine].every(tex => again.has(tex)));
  await h.send({ type: "inspect", seq: 2, x: 1032, y: 1968 });
  assert.ok(h.events.at(-1).gpu);
  h.lose();
});

test("zooming out a displayed mosaic raises the drawable floor with it", async t => {
  // The proof's one-pixel pad is in planned pixels. Showing the same manifest
  // over a 32x wider span needs 32x the drawable pixels, up to the GPU budget.
  const h = await worker(t);
  await h.run({ ...screenMosaic, gpuBytes: 256 * 1024 });
  await h.send({ type: "camera", bounds: screenBounds });
  const fine = await drawnTiles(h, () => h.frame());
  await h.send({ type: "camera", bounds: widened(screenBounds) });
  const draws = h.g.draws;
  const drawn = await drawnTiles(h, () => h.frame());
  await h.send({ type: "readPixels" });
  const { width, height, painted, preview, tiles } = h.events.at(-1);
  // 64 CSS px planned / 8 x 32 = 256 px, capped by the budget (about 156 px
  // here). The quality-fitted size alone would be 128 px.
  assert.ok(width > 150 && height > 150, `drawable ${width}x${height}`);
  // Neither the 192 px viewport nor the budget reaches 256 px, so no fine
  // tile may be painted: at most the coarse preview.
  assertCoarseOnly(drawn, fine, tiles);
  assert.equal(painted, false);
  assert.equal(preview, true);
  // Inspection reads what is shown: never a preview or unpainted texel.
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.equal(h.events.at(-1).gpu, null);
  // Back at the planned camera, they paint again.
  await h.send({ type: "camera", bounds: screenBounds });
  h.frame();
  assert.ok(h.g.draws > draws);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, true);
  await h.send({ type: "inspect", seq: 2, x: 1032, y: 1968 });
  assert.ok(h.events.at(-1).gpu);
  h.lose();
});

test("a zoomed-out replacement is charged only its own floor, not the outgoing one", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 256 * 1024 };
  delete mosaic.sources;
  await h.run(mosaic);
  const [x0, y0, x1, y1] = bounds, [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  const wide = [cx - 16 * (x1 - x0), cy - 16 * (y1 - y0), cx + 16 * (x1 - x0), cy + 16 * (y1 - y0)];
  await h.send({ type: "camera", bounds: wide });
  h.frame();
  // The same submission succeeds cold. The outgoing manifest's zoomed-out
  // floor stops mattering once the replacement takes over.
  await h.run({ ...mosaic, bounds: wide });
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, true);
  h.lose();
});

test("a planner budget error releases the tiles an earlier budget kept", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, mesh: true };
  delete mosaic.sources;
  await h.run(mosaic);
  h.frame();
  assert.ok(h.events.findLast(e => e.type === "manifestLabels").labels.length);
  const n = h.events.length, clears = h.g.clears;
  await h.send({ ...mosaic, gpuBytes: 4096 });
  await h.until(() => h.events.slice(n).some(e => e.type === "error")).catch(() => {});
  // The preserved drawing buffer no longer shows the released tiles.
  assert.ok(h.g.clears > clears);
  assert.match(h.events.slice(n).find(e => e.type === "error").message, /budget|IFD/);
  // Nothing replaces the old tiles, and the new cap is below them.
  assert.ok(h.g.bytes <= 4096, `${h.g.bytes} B resident over a 4096 B cap`);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).type, "pixelsUnavailable");
  // The disposed tiles' labels are retracted too.
  h.frame();
  assert.deepEqual(h.events.findLast(e => e.type === "manifestLabels").labels, []);
  h.lose();
});

test("a three-scene mosaic plans within the bytes its own floor leaves", async t => {
  const h = await worker(t);
  const scenes = ["a", "b", "c"].map(n => ({ url: `https://test.invalid/${n}.tif` }));
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 48 * 1024 };
  delete mosaic.sources;
  await h.run(mosaic);
  assert.ok(h.g.peak <= 48 * 1024);
  h.lose();
});

test("a mosaic fits a drawable that a zoomed-out camera floors on one axis", async t => {
  const h = await worker(t);
  const scenes = ["a", "b", "c"].map(n => ({ url: `https://test.invalid/${n}.tif` }));
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 48 * 1024 };
  delete mosaic.sources;
  const [x0, y0, x1, y1] = bounds, [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  const wide = [cx - 2 * (x1 - x0), cy - 2 * (y1 - y0), cx + 2 * (x1 - x0), cy + 2 * (y1 - y0)];
  const n = h.count("done");
  await h.send(mosaic);
  await h.send({ type: "camera", bounds: wide, width: 320, height: 160, dpr: 3 });
  await h.until(() => h.count("done") > n);
  assert.ok(h.g.peak <= 48 * 1024, `peak ${h.g.peak}`);
  h.lose();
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

test("a manifest finished by a retire mid-install keeps its plan's floor", async t => {
  // Retiring a run completes an interrupted install synchronously, so its
  // tiles become drawable without the install's own completion step. An
  // engine that does not certify the coarse preview leaves the frame blank.
  const h = await worker(t, {}, { intercept: { 43: c => { c.run(); c.body(c.body() & ~2); } } });
  const mosaic = { ...screenMosaic, sliceMs: 6 };
  h.g.textureCost = 10;
  await h.send(mosaic);
  // The renderer's own textures (LUT) exist already; wait for tile textures.
  const before = h.g.textures ?? 0;
  await h.until(() => (h.g.textures ?? 0) > before + 1 || h.count("nativeView"));
  assert.equal(h.count("nativeView"), 0, "the install should still be in progress");
  await h.send({ type: "cancel" });
  h.g.textureCost = 0;
  // 64 planned px at 32x zoom-out need 256 px; the viewport has 192.
  await h.send({ type: "camera", bounds: widened(screenBounds) });
  const draws = h.g.draws;
  h.frame();
  assert.equal(h.g.draws, draws, "tiles painted below the coverage floor");
  await h.send({ type: "camera", bounds: screenBounds });
  h.frame();
  assert.ok(h.g.draws > draws);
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
  // A third scene's tile textures are created one per slice.
  h.g.textureCost = 10;
  const views = h.count("nativeView");
  await h.send({ ...mosaic, scenes: [...scenes, { url: "https://test.invalid/c.tif" }] });
  const before = h.g.textures ?? 0;
  await h.until(() => (h.g.textures ?? 0) > before + 1 || h.count("nativeView") > views);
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

test("the floor stays within the hardware drawing-buffer limit, and tiles above it never paint", async t => {
  const h = await worker(t, { size: 2048 });
  await h.run(screenMosaic);
  await h.send({ type: "camera", bounds: screenBounds });
  const fine = await drawnTiles(h, () => h.frame());
  const [x0, y0, x1, y1] = screenBounds, cx = (x0 + x1) / 2;
  // 512x wider: 64 planned px need 4096 px, over the 2048 px limit.
  const wide = [cx - 256 * (x1 - x0), y0, cx + 256 * (x1 - x0), y1];
  await h.send({ type: "camera", bounds: wide, width: 4096, height: 192, dpr: 3 });
  const drawn = await drawnTiles(h, () => h.frame());
  await h.send({ type: "readPixels" });
  assert.ok(h.events.at(-1).width <= 2048, `drawable ${h.events.at(-1).width}`);
  assert.equal(h.events.at(-1).painted, false);
  assertCoarseOnly(drawn, fine, h.events.at(-1).tiles);
  h.lose();
});

test("inspection and labels follow what the last frame painted", async t => {
  const h = await worker(t);
  await h.run(screenMosaic);
  // A frame after the label interval publishes the finished tiles' labels.
  await h.send({ type: "camera", bounds: screenBounds });
  h.frame(200);
  const labels = () => h.events.findLast(e => e.type === "manifestLabels").labels;
  assert.ok(labels().length);
  await h.send({ type: "camera", bounds: widened(screenBounds) });
  h.frame();
  // The below-floor frame (a coarse preview) retracts the labels at once,
  // not at the next label tick.
  assert.deepEqual(labels(), []);
  // Back at the planned camera but before a frame: the screen still shows
  // the preview, which inspection never answers from.
  await h.send({ type: "camera", bounds: screenBounds });
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.equal(h.events.at(-1).gpu, null);
  h.frame();
  await h.send({ type: "inspect", seq: 2, x: 1032, y: 1968 });
  assert.ok(h.events.at(-1).gpu);
  assert.ok(labels().length);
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

test("a mosaic whose floor exceeds the largest drawing buffer fails instead of staying blank", async t => {
  const h = await worker(t, { size: 2048 });
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  // 18000 px at DPR 1 need a 2250 px floor; the device allows 2048.
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, width: 18000, height: 192, dpr: 1 };
  delete mosaic.sources;
  const n = h.events.length;
  await h.send(mosaic);
  await h.until(() => h.events.slice(n).some(e => e.type === "error" || e.type === "done")).catch(() => {});
  assert.match(h.events.slice(n).find(e => e.type === "error")?.message ?? "no error", /maximum size/);
  h.events.splice(n);
  h.lose();
});

test("inspection answers for the frame on screen across resizes and readbacks", async t => {
  const h = await worker(t);
  await h.run(screenMosaic);
  h.frame();
  const inspect = async () => (await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 }), h.events.at(-1).gpu);
  assert.ok(await inspect());
  // A resize reallocates (clears) the drawing buffer before the next frame.
  await h.send({ type: "camera", bounds: screenBounds, width: 100, height: 100, dpr: 3 });
  await h.send({ type: "readPixels" });
  assert.ok(await inspect(), "readback redrew the frame");
  // A below-floor readback ahead of the frame must still let it retract labels.
  await h.send({ type: "camera", bounds: screenBounds, width: 192, height: 192, dpr: 3 });
  h.frame(200);
  const labels = () => h.events.findLast(e => e.type === "manifestLabels").labels;
  assert.ok(labels().length);
  await h.send({ type: "camera", bounds: widened(screenBounds) });
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, false);
  assert.equal(await inspect(), null, "inspection answered from preview pixels");
  h.frame();
  assert.deepEqual(labels(), []);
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

test("a drawing buffer allocated below the planned floor fails the mosaic instead of finishing blank", async t => {
  const h = await worker(t, { size: 4096 });
  // The browser allocates at most 2048 px wide, below the requested size.
  h.g.gl.drawingBufferWidth = 2048;
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, width: 18000, height: 192, dpr: 1 };
  delete mosaic.sources;
  const n = h.events.length;
  await h.send(mosaic);
  await h.until(() => h.events.slice(n).some(e => e.type === "error" || e.type === "done")).catch(() => {});
  assert.match(h.events.slice(n).find(e => e.type === "error")?.message ?? "no error", /drawing buffer/);
  h.events.splice(n);
  h.lose();
});

test("a resize that crosses below the floor still retracts labels", async t => {
  const h = await worker(t);
  await h.run(screenMosaic);
  await h.send({ type: "camera", bounds: screenBounds });
  h.frame(200);
  const labels = () => h.events.findLast(e => e.type === "manifestLabels").labels;
  assert.ok(labels().length);
  await h.send({ type: "camera", bounds: widened(screenBounds), width: 100, height: 100, dpr: 3 });
  h.frame();
  assert.deepEqual(labels(), []);
  h.lose();
});

test("zooming in during a sliced install does not reject a drawable mosaic", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  // 1024 CSS px planned: a 128 px floor at the planned camera.
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, width: 3072, height: 3072, sliceMs: 6 };
  delete mosaic.sources;
  h.g.textureCost = 10;
  await h.send(mosaic);
  const before = h.g.textures ?? 0;
  await h.until(() => (h.g.textures ?? 0) > before + 1 || h.count("nativeView"));
  assert.equal(h.count("nativeView"), 0, "the install should still be in progress");
  const [x0, y0, x1, y1] = bounds, [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  const half = [cx - (x1 - x0) / 4, cy - (y1 - y0) / 4, cx + (x1 - x0) / 4, cy + (y1 - y0) / 4];
  // Half the span needs only 64 px; a 112 px viewport is enough.
  await h.send({ type: "camera", bounds: half, width: 112, height: 112, dpr: 1 });
  h.g.textureCost = 0;
  await h.until(() => h.count("done") === 1);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, true);
  for (let i = 0; i < 50; i++) await flush();
  h.lose();
});

test("the pan cache never re-presents mosaic tiles below the floor", async t => {
  const h = await worker(t);
  await h.run(screenMosaic);
  const [x0, y0, x1, y1] = screenBounds, px = (x1 - x0) / 192;
  const pan = (b, n) => [b[0] + n * px, b[1], b[2] + n * px, b[3]];
  await h.send({ type: "camera", bounds: screenBounds });
  const fine = await drawnTiles(h, () => h.frame());
  // Prime the ring with resident whole-pixel pans.
  for (let i = 1; i <= 3; i++) {
    await h.send({ type: "camera", bounds: pan(screenBounds, i) });
    h.frame();
  }
  assert.ok(h.g.presents > 0, "the ring presents resident pans");
  const wide = widened(screenBounds);
  const wpx = (wide[2] - wide[0]) / 192;
  const before = { draws: h.g.draws, presents: h.g.presents };
  // Below the floor: zoom out, then pan by whole pixels at that zoom.
  const drawn = await drawnTiles(h, async () => {
    await h.send({ type: "camera", bounds: wide });
    h.frame();
    for (let i = 1; i <= 3; i++) {
      await h.send({ type: "camera", bounds: [wide[0] + i * wpx, wide[1], wide[2] + i * wpx, wide[3]] });
      h.frame();
    }
  });
  assert.equal(h.g.presents, before.presents, "no cached frame re-presented below the floor");
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  assert.equal(h.events.at(-1).gpu, null);
  await h.send({ type: "readPixels" });
  assertCoarseOnly(drawn, fine, h.events.at(-1).tiles);
  // Back above the floor the next frame shades afresh instead of reusing the ring.
  await h.send({ type: "camera", bounds: pan(screenBounds, 3) });
  const after = await drawnTiles(h, () => h.frame());
  assert.ok([...fine].every(tex => after.has(tex)), "fine tiles were not shaded afresh");
  await h.send({ type: "inspect", seq: 2, x: 1032, y: 1968 });
  assert.ok(h.events.at(-1).gpu);
  h.lose();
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
  assert.ok(h.events.at(-1).tiles.length, "the resident tiles were kept");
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
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 32 * 1024 };
  delete mosaic.sources;
  const panned = [bounds[0] + 1, bounds[1], bounds[2] + 1, bounds[3]];
  await h.send(mosaic);
  await h.send({ type: "camera", bounds: panned });
  await h.until(() => h.count("done") === 1);
  await h.send({ type: "readPixels" });
  assert.deepEqual(h.events.at(-1).bounds, panned);
  h.lose();
});

test("fallback tiles of an outgoing plan are released below that plan's floor", async t => {
  const h = await worker(t);
  await h.run(screenMosaic);
  // 32x the span: the first plan's floor (8 px per planned span) exceeds the
  // 192 px viewport, the replacement's does not (it relies on no padded proof).
  const wide = widened(screenBounds);
  h.hold(true);
  const views = h.count("nativeView");
  // New scenes: every outgoing tile becomes fallback until the replacement settles.
  const next = [{ url: "https://test.invalid/c.tif" }, { inputs: [{ url: "https://test.invalid/d.tif" }] }];
  await h.send({ ...screenMosaic, bounds: wide, scenes: next });
  await h.until(() => h.count("nativeView") > views);
  h.frame();
  await h.send({ type: "readPixels" });
  const pixels = h.events.at(-1);
  t.diagnostic(JSON.stringify({ painted: pixels.painted, tiles: pixels.tiles }));
  await h.send({ type: "inspect", seq: 1, x: 1032, y: 1968 });
  const hit = h.events.at(-1);
  t.diagnostic(JSON.stringify(hit.gpu));
  assert.notEqual(hit.gpu?.fallback, true, "no fallback texel drawn below its plan's floor");
  for (const held of h.held.splice(0)) held.finish();
  h.lose();
});

test("coarse tiles the host drops under a tight budget void the coarse preview", async t => {
  // The engine certifies the screen-proof mosaic's coarse level, but at this
  // budget Rust's ledger skips an underlay it planned. Below the floor the
  // frame stays blank instead of "previewing" a coarse level with a hole.
  const h = await worker(t);
  await h.run({ ...screenMosaic, gpuBytes: 80 * 1024 });
  h.frame();
  await h.send({ type: "readPixels" });
  const planned = h.events.at(-1);
  assert.equal(planned.needsDrawFloor, true);
  assert.equal(planned.coarsePreview, true, "the engine certified the coarse level");
  assert.equal(planned.coarseDropped, true, "the host skipped a planned underlay");
  // The ledger keeps at most one of the two scenes' underlays at this cap.
  assert.ok(planned.tiles.filter(t => t.level === 1).length < 2, JSON.stringify(planned.tiles));
  await h.send({ type: "camera", bounds: widened(screenBounds) });
  const drawn = await drawnTiles(h, () => h.frame());
  assert.equal(drawn.size, 0, "tiles drawn below the floor");
  await h.send({ type: "readPixels" });
  const below = h.events.at(-1);
  assert.equal(below.painted, false);
  assert.equal(below.preview, false, "a coarse preview without its coarse tiles");
  // A budget that keeps the underlays previews them.
  await h.run({ ...screenMosaic, gpuBytes: 128 * 1024 });
  await h.send({ type: "camera", bounds: widened(screenBounds) });
  h.frame();
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).coarseDropped, false);
  assert.equal(h.events.at(-1).preview, true);
  h.lose();
});

test("a retained fine tile keeps its own plan's floor after later plans settle", async t => {
  // Plan A (screen proofs) settles; B (exact-only) replaces it and settles
  // while A's uncovered upper tile stays resident for later pans. C, zoomed
  // out with a new scene, paints fallback again: A's tile must not paint
  // below A's floor, although B, the plan it replaces, needs none.
  const h = await worker(t);
  const exactScenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const exact = { ...screenMosaic, scenes: exactScenes };
  await h.run({ ...screenMosaic, gpuBytes: 256 * 1024 });
  await h.send({ type: "camera", bounds: screenBounds });
  const a = await drawnTiles(h, () => h.frame());
  h.frame(200);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).needsDrawFloor, true);
  await h.run({ ...exact, gpuBytes: 256 * 1024 });
  await h.send({ type: "camera", bounds: screenBounds });
  const b = await drawnTiles(h, () => h.frame());
  h.frame(200);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).needsDrawFloor, false);
  const onlyA = [...a].filter(tex => !b.has(tex));
  assert.equal(onlyA.length, 1, "A's upper tile is no longer drawn by B");
  const wide = widened(screenBounds);
  h.hold(true);
  await h.send({ type: "camera", bounds: wide });
  const c = await drawnTiles(h, async () => {
    await h.send({ ...exact, gpuBytes: 256 * 1024, bounds: wide,
      scenes: [exactScenes[0], { url: "https://test.invalid/c.tif" }] });
    for (let i = 0; i < 5; i++) {
      await flush();
      h.frame();
    }
  });
  assert.ok(c.size > 0, "C paints at its own (absent) floor");
  assert.deepEqual(onlyA.filter(tex => c.has(tex)), [], "A's fine tile painted below A's floor");
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, true);
  for (const held of h.held.splice(0)) held.finish();
  h.lose();
});

test("a congruent pair holds the floor at publish and releases it once its overlap DAG is exact, in the same run", async t => {
  // Two copies of one raster: the static planner hides nothing, so the
  // overlap DAG decides. Until it is built the published manifest must assume
  // screen-grid cancellations; its exact witnesses then release the floor
  // for the same manifest, mid-run.
  const flags = [];
  const h = await worker(t, {}, { intercept: { 43: c => { c.run(); flags.push(c.body()); } } });
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 256 * 1024, sliceMs: 6 };
  delete mosaic.sources;
  // Slow texture creation spends the install's slice, so the engine is not
  // polled again before the readback below.
  h.g.textureCost = 10;
  const views = h.count("nativeView");
  await h.send(mosaic);
  for (let i = 0; i < 500 && h.count("nativeView") === views; i++) {
    await flush();
    h.frame();
  }
  await h.send({ type: "readPixels" });
  const published = h.events.at(-1);
  assert.equal(published.needsDrawFloor, true, "the pending DAG holds the floor");
  assert.equal(h.count("done"), 0);
  assert.ok(flags.length && flags.every(f => f & 1), JSON.stringify(flags));
  h.g.textureCost = 0;
  await h.send({ type: "camera", bounds: widened(bounds) });
  h.frame();
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).painted, false, "fine tiles painted below the held floor");
  await h.until(() => h.count("done") > 0);
  assert.equal(h.count("nativeView"), views + 1, "the same manifest");
  assert.equal(flags.at(-1) & 1, 0, JSON.stringify(flags));
  h.frame();
  await h.send({ type: "readPixels" });
  const released = h.events.at(-1);
  assert.equal(released.needsDrawFloor, false);
  assert.equal(released.painted, true, "the released floor paints the zoomed-out manifest");
  h.lose();
});

test("a cancelled run's plan stops flooring the drawable", async t => {
  const h = await worker(t);
  const scenes = [{ url: "https://test.invalid/a.tif" }, { inputs: [{ url: "https://test.invalid/b.tif" }] }];
  const mosaic = { ...query, type: "nativeMosaic3857", scenes, gpuBytes: 256 * 1024 };
  delete mosaic.sources;
  await h.run(mosaic);
  await h.send({ type: "readPixels" });
  // The budget fits a 128 px drawable at full quality.
  const before = h.events.at(-1).width;
  // A sharper plan (1365 CSS px, floor 171 px) is cancelled before its
  // manifest: a new scene's header is still in flight.
  const views = h.count("nativeView");
  await h.send({ ...mosaic, width: 4096, height: 4096, scenes: [...scenes, { url: "https://test.invalid/c.tif" }] });
  await h.send({ type: "cancel" });
  assert.equal(h.count("nativeView"), views);
  await h.send({ type: "camera", bounds, width: query.width, height: query.height, dpr: query.dpr });
  h.frame();
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).width, before);
  h.lose();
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
test("Chrome SwiftShader preserves pixels over five interrupted restores and accelerates 3x DPR motion", { timeout: 90000 }, async t => {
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
