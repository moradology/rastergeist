// Sweep #5 explicit-FSM regressions of the WebGL2 renderer:
//  * raw pass: a mixed-arity GPU-expression mosaic whose first wire layer belongs to a culled
//    scene. The primary layer must be the first drawn scene's, and every program gets exactly
//    the sampler units of its own arity (a 3-binding program first bound with a 1-binding scene
//    left raw1/raw2/table1/table2 on unit 0: two sampler types on one unit, INVALID_OPERATION).
//  * analytics readback: only an R32UI pool holds words. RGBA8, R16I, R32F (and the other band
//    formats) answer null without touching GL instead of INVALID_OPERATION and zero words.
//  * pan ring: resize -> clear -> draw allocates no ring for an empty renderer.
// Each is proven on MockWebGL2 and on a real WebGL2 context (headless Chrome, SwiftShader).
// Run: node --test js/tests/sweep5_gl_fsm.test.mjs
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import test, { describe } from "node:test";
import { GpuLedger, NativeRenderer, createTexture } from "../host/gl_native.js";
import { MockWebGL2 } from "./maplibre_harness.mjs";
import { PagedFixture, V4, encodeV4, takeSeq } from "./paged_harness.mjs";

const f32Bits = (x) => new Uint32Array(Float32Array.of(x).buffer)[0];
const NO_WINDOW = 0xffffffff;
const POOL = 1;

// A scalar GPU layer summing `n` bindings of band pool 1, each reading `ifd` through window `win`.
function sumLayer(n, ifd, win, dtype) {
  const code = [], params = [];
  for (let i = 0; i < n; i++) {
    code.push(0 | (i << 8)); // BAND -> reg i
    params.push(i, f32Bits(1), 0);
  }
  // ADD chain: reg n = r0 + r1, reg n+1 = reg n + r2, ...
  for (let i = 1; i < n; i++) code.push(2 | ((n + i - 1) << 8) | ((i === 1 ? 0 : n + i - 2) << 12) | (i << 16));
  const count = code.length, regs = n === 1 ? 1 : 2 * n - 1;
  while (code.length % 4) code.push(0);
  while (params.length % 4) params.push(0);
  const segment = [count, regs - 1, 1, regs | (n << 8), ...code, ...params];
  const words = [n, 1];
  for (let i = 0; i < n; i++) words.push(POOL, 0, i, dtype, 0, 0, 0, f32Bits(1), 0, 1, ifd, win);
  words.push(segment.length, 1, ...segment, f32Bits(0), f32Bits(1000), 2);
  return words;
}

/**
 * A GPU-expression mosaic over one band pool (`format`: V4_FORMATS index, `dtype`: GPU_DTYPE):
 *   scene X  index 0, 3 bindings, culled: its layer leads the wire section, no scene record
 *   scene Y  index 1, 1 binding,  drawn at [0, 160] m, value 20
 *   scene Z  index 2, 3 bindings, drawn at [200, 360] m, value 20 + 20 + 20
 * `culled: false` drops X's layer (the control). Returns the blob and the two band strips.
 */
export function mixedArityManifest({ format = 3, dtype = 2, culled = true } = {}) {
  const fixture = (ifd, x, group) => new PagedFixture({
    levels: [{ ifd, dims: [16, 16], tile: [16, 16], value: () => 20 }],
    pageLog2: 4, atlasLog2: 1, origin: [x, 0], res: 10, group,
  });
  const y = { ...fixture(1, 0, 1).scene(), index: 1, group: 1 };
  const z = { ...fixture(2, 200, 2).scene(), index: 2, group: 2 };
  z.levels[0].window = 1;
  const layers = [[1, sumLayer(1, 1, 0, dtype)], [2, sumLayer(3, 2, 1, dtype)]];
  if (culled) layers.unshift([0, sumLayer(3, 0, NO_WINDOW, dtype)]);
  const section = Uint32Array.from(layers.flatMap(([index, words]) => [index, words.length, ...words]));
  const commands = [
    [(POOL << 8) | V4.POOL, 4 | (1 << 8) | (format << 16), 1, 1 | (1 << 16), 1],
    [(POOL << 8) | V4.WIN, 0 | (1 << 16), 0, 0, 0],
    [(POOL << 8) | V4.WIN, 1 | (2 << 16), 0, 0, 0],
    [(POOL << 8) | V4.MAP, 0, 0, 0, 0],
    [(POOL << 8) | V4.MAP, 1, 0, 0, 1],
  ];
  // MOSAIC | ROW_STREAMING | GPU_EXPR, with the layer section spliced in after the commands.
  const base = encodeV4({ seq: takeSeq(), flags: 1 | 4 | 16, commands, scenes: [y, z] });
  const at = 32 + 20 * commands.length;
  const bytes = new Uint8Array(base.byteLength + section.byteLength);
  bytes.set(base.subarray(0, at), 0);
  bytes.set(new Uint8Array(section.buffer), at);
  bytes.set(base.subarray(at), at + section.byteLength);
  new DataView(bytes.buffer).setUint32(28, section.length, true);
  const Samples = { 0: Uint8Array, 2: Uint16Array, 3: Int16Array, 4: Uint32Array, 6: Float32Array }[dtype];
  const strips = [1, 2].map((ifd) => [Uint32Array.from([1, 0, ifd, 0, 0, 0, 16, 16, 16, dtype, POOL]), new Samples(256).fill(20)]);
  return { bytes, strips };
}

const CAPS = { maxTextureSize: 8192, maxArrayTextureLayers: 2048, gpuBudgetBytes: 1 << 26, tested: true, reason: null, pagedNative: true };

// MockWebGL2 also enforces MapLibre's host blend/scissor rules, which the standalone
// renderer does not follow: only its uniform and sampler complaints apply here.
const samplerViolations = (gl) => gl.violations.filter((v) => /uniform|sampler|unit/i.test(v));

function mockRenderer(setup = false) {
  const rgba = setup === true, gl = new MockWebGL2();
  if (typeof setup === "function") setup(gl);
  const getParameter = gl.getParameter.bind(gl);
  gl.UNIFORM_BUFFER ??= 0x8a11;
  gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT ??= 0x8a34;
  gl.MAX_UNIFORM_BUFFER_BINDINGS ??= 0x8a2f;
  gl.getParameter = (p) => p === gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT ? 256 : p === gl.MAX_UNIFORM_BUFFER_BINDINGS ? 16 : getParameter(p);
  const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), CAPS, new GpuLedger(),
    { programs: false, pagedNative: true, rawCpuMirror: false });
  r.layer("src", "b0", rgba);
  r.style(0, 100, false, new Uint8Array(1024), false);
  return { gl, r };
}

function install(r, options) {
  const m = mixedArityManifest(options);
  r.manifest(m.bytes);
  for (const strip of m.strips) assert.equal(r.upload(...strip), true);
  return m;
}

// The sampler units a raw program was given: [raw0, table0, raw1, table1, ..., u_lut].
const samplerUnits = (pass) => [...Array.from({ length: pass.rawArity }, (_, i) => [pass.p.values["raw" + i], pass.p.values["table" + i]]).flat(),
  pass.p.values.u_lut];
const VIEW = [-50, -200, 400, 50];

describe("sweep 5 raw pass (mock WebGL2)", () => {
  test("culled 3-binding X, visible 1-binding Y, visible 3-binding Z: primary layer is Y's and Z's program gets all six units", () => {
    const { gl, r } = mockRenderer();
    install(r);
    const [y, z] = r.pagedScenes;
    assert.deepEqual([y.rawLayer.bindings.length, z.rawLayer.bindings.length], [1, 3]);
    assert.equal(r.gpuLayer, y.rawLayer, "the primary layer is the first drawn scene's, not the culled wire layer");
    assert.equal(r.rawPass.layer, y.rawLayer);
    assert.equal(r.paged, y);
    assert.equal(r.pool, r.pools.get(POOL));
    assert.equal(r.rawPass.tiers.size, 2, "one Tier-1 program per arity");

    for (let frame = 0; frame < 3; frame++) {
      gl.draws.length = 0;
      r.draw(VIEW, 90, 50, false);
      assert.equal(r.frame.scenesDrawn, 2);
      assert.equal(gl.draws.length, 2);
      const passes = [...r.rawPass.tiers.values()];
      const [one, three] = [1, 3].map((n) => passes.find((pass) => pass.rawArity === n));
      assert.deepEqual(gl.draws.map((d) => d.program), [one.p, three.p], "each scene draws with the program of its own arity");
      assert.deepEqual([one.rawUnits, three.rawUnits], [1, 3], "initialized arity is tracked per program");
      assert.deepEqual(samplerUnits(one), [0, 1, 14]);
      assert.deepEqual(samplerUnits(three), [0, 1, 2, 3, 4, 5, 14], "no sampler of the 3-binding program is left on unit 0");
      for (const draw of gl.draws) {
        const units = Object.entries(draw.uniforms).filter(([name]) => /^(raw|table)\d$|^u_lut$/.test(name)).map(([, unit]) => unit);
        assert.equal(new Set(units).size, units.length, "no two samplers of a drawn program share a unit");
      }
    }
    assert.deepEqual(samplerViolations(gl), []);
    r.dispose();
  });

  test("Tier 2 specializations carry their layer's arity and get their own sampler units", () => {
    const { gl, r } = mockRenderer((mock) => {
      const ext = { COMPLETION_STATUS_KHR: 0x91b1 };
      const getExtension = mock.getExtension.bind(mock), getProgramParameter = mock.getProgramParameter.bind(mock);
      mock.getExtension = (name) => (name === "KHR_parallel_shader_compile" ? ext : getExtension(name));
      mock.getProgramParameter = (p, pname) => (pname === ext.COMPLETION_STATUS_KHR ? true : getProgramParameter(p, pname));
    });
    install(r);
    // Frame 1 draws Tier 1, frame 2 starts both links, frame 3 draws the specializations.
    for (let frame = 0; frame < 3; frame++) {
      gl.draws.length = 0;
      r.draw(VIEW, 90, 50, false);
      assert.equal(r.frame.scenesDrawn, 2);
    }
    const ready = [...r.rawPass.cache.entries.values()].map((entry) => entry.ready);
    assert.deepEqual(ready.map((pass) => [pass.rawArity, pass.rawUnits]), [[1, 1], [3, 3]]);
    assert.deepEqual(gl.draws.map((d) => d.program), ready.map((pass) => pass.p), "the last frame drew the specializations");
    assert.deepEqual(samplerUnits(ready[1]), [0, 1, 2, 3, 4, 5, 14]);
    assert.deepEqual(samplerViolations(gl), []);
    r.dispose();
  });

  test("a pass is never bound with a scene of another arity", () => {
    const { r } = mockRenderer();
    install(r);
    const [y, z] = r.pagedScenes;
    const one = r.rawPass.pass(y.rawLayer), three = r.rawPass.pass(z.rawLayer);
    assert.deepEqual([one.rawArity, three.rawArity], [1, 3]);
    assert.throws(() => r.rawPass.bind(three, r.pools, y, r.lut), /built for 3 bindings cannot draw a scene with 1/);
    assert.throws(() => r.rawPass.bind(one, r.pools, z, r.lut), /built for 1 bindings cannot draw a scene with 3/);
    assert.equal(three.rawUnits, undefined, "a refused bind initializes nothing");
    r.dispose();
  });

  test("control: without the culled layer the same mosaic installs and draws identically", () => {
    const { gl, r } = mockRenderer();
    install(r, { culled: false });
    assert.equal(r.gpuLayer, r.pagedScenes[0].rawLayer);
    r.draw(VIEW, 90, 50, false);
    assert.equal(r.frame.scenesDrawn, 2);
    assert.deepEqual([...r.rawPass.tiers.values()].map((pass) => pass.rawUnits).sort(), [1, 3]);
    assert.deepEqual(samplerViolations(gl), []);
    r.dispose();
  });
});

describe("sweep 5 analytics readback guard (mock WebGL2)", () => {
  // [V4_FORMATS index, GPU_DTYPE] of every band pool format.
  for (const [name, format, dtype] of [["R8UI", 2, 0], ["R16UI", 3, 2], ["R16I", 4, 3], ["R32F", 5, 6]]) {
    test(`${name} band pool: readAnalytics, readRect and read answer null without a readback`, () => {
      const { gl, r } = mockRenderer();
      install(r, { format, dtype });
      assert.equal(r.pool.geometry.format, name);
      assert.equal(r.pool.wordReadable, false);
      assert.ok(r.pool.locate(1, 0, 0, 0), "the texel is resident: only the format refuses the read");
      const calls = gl.calls.length;
      assert.equal(r.readAnalytics([0, 1, 0, 0], 0, 16, 16), null);
      assert.equal(r.pool.readRect(0, 1, 0, 0, 16, 16), null);
      assert.equal(r.pool.readRect(0, 1, 0, 0, 4, 4, new Uint32Array(16), 0), null);
      assert.equal(r.pool.readRect(0, 1, 0, 0, 0, 0), null, "even an empty rectangle");
      assert.equal(r.pool.read(1, 0, 0, 0), null);
      assert.equal(gl.calls.length, calls, "no GL call at all");
      assert.deepEqual([gl.readbacks.length, r.pool.readFbo, r.pool.readScratch, r.pool.readFormat], [0, null, null, 0]);
      assert.deepEqual(gl.violations, []);
      r.dispose();
      assert.equal(r.cpuBytes, 0);
    });
  }

  test("RGBA8 pool answers null; the R32UI pool still reads its words", () => {
    const fixture = (rgba) => new PagedFixture({
      levels: [{ ifd: 0, dims: [16, 16], tile: [16, 16], value: (x, y) => (rgba ? [x, y, 7, 255] : 1 + x + 16 * y) }],
      pageLog2: 4, atlasLog2: 1, origin: [0, 0], res: 10, rgba,
    });
    for (const rgba of [true, false]) {
      const { gl, r } = mockRenderer(rgba), f = fixture(rgba);
      r.manifest(f.manifest());
      r.upload(...f.strip(0, 0, 0));
      assert.equal(r.pool.wordReadable, !rgba);
      const words = r.readAnalytics([0, 0, 0, 0], 0, 16, 16);
      if (rgba) {
        assert.equal(words, null);
        assert.equal(r.pool.readRect(0, 0, 0, 0, 16, 16), null);
        assert.equal(gl.readbacks.length, 0);
      } else {
        assert.equal(words.length, 256);
        assert.ok(words.every(Boolean), "real words, not zero fill");
        assert.equal(gl.readbacks.length, 1);
      }
      assert.deepEqual(gl.violations, []);
      r.dispose();
    }
  });
});

// ---- SwiftShader: the same three state machines on a real WebGL2 context -----------------------

async function swiftshaderSweep5(nativeUrl, harnessUrl, testUrl) {
  const { NativeRenderer, createTexture } = await import(nativeUrl);
  const { PagedFixture } = await import(harnessUrl);
  const { mixedArityManifest } = await import(testUrl);
  const W = 90, H = 50, VIEW = [-50, -200, 400, 50];
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: true, preserveDrawingBuffer: true });
  const live = new Set();
  for (const kind of ["Texture", "Framebuffer", "Renderbuffer"]) {
    const create = gl["create" + kind].bind(gl), remove = gl["delete" + kind].bind(gl);
    gl["create" + kind] = (...args) => { const o = create(...args); if (o) live.add(o); return o; };
    gl["delete" + kind] = (o) => { if (o) live.delete(o); return remove(o); };
  }
  const lut = new Uint8Array(1024);
  for (let i = 0; i < 256; i++) lut.set([i, i, i, 255], 4 * i);
  const make = (rgba, options = {}) => {
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), undefined, undefined,
      { pagedNative: true, rawCpuMirror: false, ...options });
    r.layer("src", "b0", rgba);
    r.style(0, 100, false, lut, false);
    return r;
  };
  const drain = () => { let last = 0, e; while ((e = gl.getError())) last = e; return last; };
  const pixel = (x, y) => {
    const p = new Uint8Array(4);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, p);
    return Array.from(p);
  };
  const out = { raw: { frames: [] }, analytics: [], pan: {} };

  // 1. Mixed-arity mosaic with a culled leading layer. Y (value 20) covers x 10..42 px,
  //    Z (20 + 20 + 20) covers x 50..82 px, both y 8..40 px; several frames let Tier 2 link.
  {
    const r = make(false), m = mixedArityManifest();
    r.manifest(m.bytes);
    for (const strip of m.strips) r.upload(...strip);
    out.raw.arity = { primary: r.gpuLayer.bindings.length, scenes: r.pagedScenes.map((s) => s.rawLayer.bindings.length) };
    drain();
    for (let i = 0; i < 8; i++) {
      const f = r.draw(VIEW, W, H, false);
      out.raw.frames.push({ drawn: f.scenesDrawn, error: drain(), y: pixel(26, 24), z: pixel(66, 24), gap: pixel(46, 24), corner: pixel(2, 2) });
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
    out.raw.parallel = Boolean(r.rawPass.cache.ext);
    out.raw.specialized = [...r.rawPass.cache.entries.values()].filter((e) => e.ready).map((e) => [e.ready.rawArity, e.ready.rawUnits]);
    out.raw.tiers = [...r.rawPass.tiers.values()].map((pass) => [pass.rawArity, pass.rawUnits]);
    r.dispose();
  }

  // 2. Analytics on every non-R32UI pool format, then the R32UI control.
  for (const [name, format, dtype] of [["R8UI", 2, 0], ["R16UI", 3, 2], ["R16I", 4, 3], ["R32F", 5, 6]]) {
    const r = make(false), m = mixedArityManifest({ format, dtype });
    r.manifest(m.bytes);
    for (const strip of m.strips) r.upload(...strip);
    drain();
    const resident = Boolean(r.pool.locate(1, 0, 0, 0));
    const words = r.readAnalytics([0, 1, 0, 0], 0, 16, 16), rect = r.pool.readRect(0, 1, 0, 0, 16, 16), one = r.pool.read(1, 0, 0, 0);
    out.analytics.push({ name, format: r.pool.geometry.format, resident, words: words && Array.from(words.subarray(0, 4)),
      rect: rect && rect.length, one, fbo: Boolean(r.pool.readFbo), error: drain() });
    r.dispose();
  }
  for (const rgba of [true, false]) {
    const f = new PagedFixture({ levels: [{ ifd: 0, dims: [16, 16], tile: [16, 16], value: (x, y) => (rgba ? [x, y, 7, 255] : 1 + x + 16 * y) }],
      pageLog2: 4, atlasLog2: 1, origin: [0, 0], res: 10, rgba });
    const r = make(rgba);
    r.manifest(f.manifest());
    r.upload(...f.strip(0, 0, 0));
    drain();
    const words = r.readAnalytics([0, 0, 0, 0], 0, 16, 16);
    out.analytics.push({ name: rgba ? "RGBA8" : "R32UI", resident: Boolean(r.pool.locate(0, 0, 0)), words: words && Array.from(words.subarray(0, 4)),
      nonZero: words ? words.reduce((n, w) => n + (w !== 0), 0) : 0, fbo: Boolean(r.pool.readFbo), error: drain() });
    r.dispose();
  }

  // 3. Pan ring: allocate, release by a resized floor frame (re-armed), clear, draw.
  {
    const fixture = () => new PagedFixture({ levels: [{ ifd: 0, dims: [64, 64], tile: [32, 32], value: (x, y) => 1 + ((x + y) % 90) }],
      pageLog2: 4, atlasLog2: 1, origin: [0, 0], res: 5 });
    const fill = (r) => { const f = fixture(); r.manifest(f.manifest()); for (const [tx, ty] of f.tiles(0)) r.upload(...f.strip(0, tx, ty)); };
    const before = live.size;
    const r = make(false, { panCache: true });
    const fixed = live.size - before;
    const at = (dx) => [-50 + 5 * dx, -300, 400 + 5 * dx, -50];
    fill(r);
    const p = out.pan;
    p.prime = [r.draw(at(0), W, H, false).miss, r.draw(at(1), W, H, false).kind, r.draw(at(2), W, H, false).kind];
    p.ringBytes = r.panCacheBytes;
    p.floor = r.draw(at(3), W / 2, H, false, { paint: false }).kind;
    p.afterFloor = { bytes: r.panCacheBytes, rearm: r.pan.rearm };
    r.clear();
    p.afterClear = { rearm: r.pan.rearm, sampled: r.pan.sampledScene, versions: r.pan.windowVersions, objects: live.size - before - fixed };
    p.empty = [3, 4, 5].map((dx) => { const f = r.draw(at(dx), W / 2, H, false); return [f.kind, f.miss, r.panCacheBytes]; });
    p.afterEmpty = { objects: live.size - before - fixed, ring: Boolean(r.pan.tex) };
    // A new view brings the ring back on its first pan.
    fill(r);
    p.again = [r.draw(at(5), W / 2, H, false).miss, r.draw(at(7), W / 2, H, false).kind, r.draw(at(9), W / 2, H, false).kind];
    p.againBytes = r.panCacheBytes;
    p.error = drain();
    r.dispose();
    p.leaked = live.size - before;
  }
  return out;
}

test("SwiftShader WebGL2: mixed-arity raw mosaic, non-R32UI analytics and resize -> clear -> draw", { timeout: 180000 }, async (t) => {
  const { sandbox, runInChrome } = await import("./swiftshader.mjs");
  const box = await sandbox(t);
  if (!box) return t.skip("Set CHROME_BIN to run the WebGL2 oracle");
  const urls = ["../host/gl_native.js", "./paged_harness.mjs", "./sweep5_gl_fsm.test.mjs"].map((u) => new URL(u, import.meta.url).href);
  const page = join(box.dir, "sweep5.html");
  // node:test is not loadable in the page; stub it so importing this file only yields mixedArityManifest.
  await writeFile(page, `<script type="importmap">{"imports":{"node:assert/strict":"data:text/javascript,export default {}",
    "node:fs/promises":"data:text/javascript,export const writeFile=0","node:path":"data:text/javascript,export const join=0",
    "node:test":"data:text/javascript,const t=()=>{};t.skip=t;export default t;export const describe=()=>{}"}}</script>
    <script type="module">
    try {
      const result = await (${swiftshaderSweep5})(...${JSON.stringify(urls)});
      console.log("RG_SWEEP5 " + JSON.stringify(result));
    } catch (err) {
      console.log("RG_SWEEP5 " + JSON.stringify({ error: String(err.stack ?? err) }));
    }
  </script>`);
  const out = await runInChrome(t, box.chrome, box.dir, page, "RG_SWEEP5");
  t.diagnostic(JSON.stringify(out));
  assert.ok(out, "Chrome exited before reporting");
  assert.ok(!out.error, out.error);

  // 1. Every frame draws both scenes without a GL error; Y shades 20 and Z shades 60 on the 0..100 grey ramp.
  assert.deepEqual(out.raw.arity, { primary: 1, scenes: [1, 3] });
  const near = (px, v) => px.slice(0, 3).every((c) => Math.abs(c - v) <= 1) && px[3] === 255;
  for (const [i, f] of out.raw.frames.entries()) {
    assert.equal(f.error, 0, `frame ${i}: no INVALID_OPERATION`);
    assert.equal(f.drawn, 2, `frame ${i}`);
    assert.ok(near(f.y, 51), `frame ${i}: the 1-binding scene shades 20, got ${f.y}`);
    assert.ok(near(f.z, 153), `frame ${i}: the 3-binding scene shades 60, got ${f.z}`);
    assert.deepEqual(f.gap, f.corner, `frame ${i}: background between the scenes`);
    assert.notDeepEqual(f.gap, f.y);
  }
  assert.deepEqual(out.raw.tiers.sort(), [[1, 1], [3, 3]]);
  for (const [arity, units] of out.raw.specialized) assert.equal(units, arity, "a specialization is initialized at its own arity");

  // 2. No readback, no framebuffer, no GL error on a pool that holds no words.
  for (const a of out.analytics.filter((a) => a.name !== "R32UI")) {
    assert.equal(a.resident, true, a.name);
    assert.deepEqual([a.words, a.rect ?? null, a.one ?? null, a.fbo, a.error], [null, null, null, false, 0], a.name);
  }
  const control = out.analytics.find((a) => a.name === "R32UI");
  assert.deepEqual([control.nonZero, control.error], [256, 0], "the R32UI pool reads back all of its words");

  // 3. The ring is freed by the resized floor frame, clear() disarms it, and an empty renderer never gets one.
  const p = out.pan;
  assert.deepEqual(p.prime, ["idle", "full", "pan"]);
  assert.equal(p.ringBytes, 90 * 50 * 4);
  assert.equal(p.floor, "floor");
  assert.deepEqual(p.afterFloor, { bytes: 0, rearm: true });
  assert.deepEqual(p.afterClear, { rearm: false, sampled: null, versions: null, objects: 0 });
  assert.deepEqual(p.empty, [["direct", "idle", 0], ["direct", "empty", 0], ["direct", "empty", 0]]);
  assert.deepEqual(p.afterEmpty, { objects: 0, ring: false });
  assert.deepEqual(p.again, ["idle", "full", "pan"]);
  assert.equal(p.againBytes, 45 * 50 * 4);
  assert.equal(p.error, 0);
  assert.equal(p.leaked, 0);
});
