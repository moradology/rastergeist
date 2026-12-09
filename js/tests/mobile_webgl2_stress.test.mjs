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
const query = { type: "nativeTiles3857", sources: ["https://test.invalid/seam.tif"],
  irBytes: compileFormula("b0", { b0: 0 }), bounds, width: 192, height: 192, dpr: 3,
  arenaBytes: 1 << 24, bandRows: 4, vmin: 0, vmax: 255, rampKind: 0, resample: 1, mesh: false };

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

async function worker(t, fault = {}) {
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
    const start = +a, end = Math.min(+b+1, tiff.length);
    const body = tiff.subarray(start, end);
    let source = body;
    if (hold && start > 0) {
      // Keep the body read outstanding even after abort, to exercise a late EOF.
      source = new ReadableStream({ start(c) {
        c.enqueue(body.subarray(0, Math.min(1024, body.length)));
        held.push({ signal: options.signal, finish() { c.enqueue(body.subarray(1024)); c.close(); } });
      } });
    }
    return new Response(source, { status: 206, headers: { "Content-Range": `bytes ${start}-${end-1}/${tiff.length}` } });
  });
  t.mock.method(performance, "addEventListener", () => {});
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
  await send({ type: "init", canvas, deviceProfile: { deviceMemory: 2, mobile: true }, testHooks: true });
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
    assert.ok(h.g.uploads >= cycle);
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
    assert.equal(h.g.reads, cycle + 1);
  }
  await h.until(() => h.count("done") === 1);
  assert.equal(h.count("nativeView"), 6);
  assert.equal(h.count("restored"), 5);
  await h.send({ type: "readPixels" });
  assert.equal(h.events.at(-1).activeControllers, 0);
  assert.ok(h.events.at(-1).tiles.every(t => t.rows === 32));
  assert.equal(h.events.at(-1).glError, 0);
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
  await h.run({});
  assert.ok(h.g.uploads >= 10);
  assert.equal(new Set(h.g.uploadFrames).size, h.g.uploads);
  await h.send({ type: "readPixels" });
  const pixels = h.events.at(-1);
  assert.equal(pixels.tiles.length, 5);
  assert.ok(pixels.tiles.every(t => t.rows === 32));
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
  h.g.load = 30;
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

// Mosaic manifest v2: [magic, version] + the single-view header, then 84 B records
// whose last word is the painter scene. Positions equal pixel coordinates.
function mosaicManifest(records, size = 4) {
  const nv = 4, ni = 6, vertices = 32 + 84*records.length;
  const bytes = new Uint8Array(vertices + records.length*(nv*24+ni*2));
  const dv = new DataView(bytes.buffer), word = (p, n) => dv.setUint32(p, n, true);
  word(0, 0x52474d32); word(4, 2); word(8, records.length); word(12, 1); word(28, records.length*nv);
  records.forEach(({ scene, tx = 0, level = 0 }, i) => {
    const p = 32+84*i;
    word(p, i); word(p+8, tx); word(p+16, size); word(p+20, size);
    word(p+40, i*nv); word(p+44, nv); word(p+48, i*ni); word(p+52, ni);
    [0, 0, size, size].forEach((v, j) => dv.setFloat32(p+56+4*j, v, true));
    word(p+72, level); word(p+76, 1); word(p+80, scene);
    [[0,0],[size,0],[0,size],[size,size]].forEach(([x, y], k) => {
      const v = vertices + 24*(i*nv+k);
      dv.setFloat32(v, x, true); dv.setFloat32(v+4, y, true);
      dv.setFloat32(v+16, x, true); dv.setFloat32(v+20, y, true);
    });
  });
  return bytes;
}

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
  r.setScenes(null);
  assert.equal(r.tiles.size, 0);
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
  assert.equal(h.g.reads, reads + 1);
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
