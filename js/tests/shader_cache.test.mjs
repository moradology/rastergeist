import test from "node:test";
import assert from "node:assert/strict";
import { RawPass } from "../host/gl/raw_pass.js";
import { MockWebGL2 } from "./maplibre_harness.mjs";
import { ExpressionRing, ShaderCache } from "../host/gl/shader_cache.js";

function device(parallel) {
  const programs = new Set(),
    shaders = new Set(),
    polls = [];
  const gl = {
    VERTEX_SHADER: 1,
    FRAGMENT_SHADER: 2,
    LINK_STATUS: 3,
    getExtension: () => (parallel ? { COMPLETION_STATUS_KHR: 4 } : null),
    createProgram() {
      const p = { complete: false, success: true };
      programs.add(p);
      return p;
    },
    createShader() {
      const shader = {};
      shaders.add(shader);
      return shader;
    },
    shaderSource() {},
    compileShader() {},
    attachShader() {},
    linkProgram() {},
    deleteShader(s) {
      assert.ok(shaders.delete(s));
    },
    deleteProgram(p) {
      assert.ok(programs.delete(p));
    },
    getProgramParameter(p, query) {
      polls.push(query);
      if (query === 4) return p.complete;
      assert.equal(query, gl.LINK_STATUS);
      assert.ok(p.complete, "LINK_STATUS was queried while the program was pending");
      return p.success;
    },
  };
  return { gl, programs, shaders, polls };
}

test("Tier 2 polls completion before link status, caches failures, and releases its LRU", () => {
  const { gl, programs, shaders, polls } = device(true);
  const cache = new ShaderCache(gl, program => ({ program }), 2);
  const get = key => cache.get(key, "vertex", () => "fragment");
  assert.equal(get("a"), null);
  assert.deepEqual(polls, []);
  assert.equal(get("a"), null);
  assert.deepEqual(polls, [4]);
  const first = cache.entries.get("a").program;
  first.complete = true;
  assert.equal(get("a").program, first);
  get("b");
  const failed = cache.entries.get("b").program;
  Object.assign(failed, { complete: true, success: false });
  assert.equal(get("b"), null);
  assert.equal(get("b"), null);
  assert.equal(cache.links, 2);
  assert.ok(!programs.has(failed));
  get("c");
  assert.ok(!programs.has(first), "evicted linked program");
  const pending = cache.entries.get("c").program;
  get("b");
  get("d");
  assert.ok(!programs.has(pending), "evicted pending program");
  cache.dispose();
  assert.deepEqual([programs.size, shaders.size, cache.entries.size], [0, 0, 0]);
});

test("Tier 2 does no work when parallel compilation is unavailable", () => {
  const { gl, programs, polls } = device(false);
  const cache = new ShaderCache(gl, () => assert.fail());
  assert.equal(
    cache.get("a", "vertex", () => assert.fail("codegen ran")),
    null
  );
  assert.deepEqual([cache.links, programs.size, polls.length], [0, 0, 0]);
  cache.dispose();
});

test("expression UBO reuses identical bytes and rotates on a changed parameter", () => {
  const uploads = [], binds = [];
  const gl = {
    UNIFORM_BUFFER: 0x8a11,
    getParameter: () => 256, createBuffer: () => ({}),
    bindBuffer(target, buf) { binds.push([target, buf]); },
    bufferData() {},
    bufferSubData(target, offset, words, start, count) {
      uploads.push([offset, Array.from(words.subarray(start, start + count))]);
    },
  };
  const ring = new ExpressionRing(gl, 64);
  assert.equal(binds.at(-1)[1], null, "constructor unbinds UNIFORM_BUFFER");
  const update = (...segments) => Array.from(ring.update(segments.map(words => ({words}))));
  const words = Uint32Array.of(1, 2);
  assert.deepEqual(update(words, [3]), [0, 2, -1]);
  assert.equal(binds.at(-1)[1], null, "update unbinds UNIFORM_BUFFER");
  assert.deepEqual(update([1], [2, 3]), [0, 1, -1]);
  assert.deepEqual(uploads, [[0, [1, 2, 3]]]);
  words[1] = 0x80000000;
  update(words, [3]);
  update(words.slice(), [3]);
  assert.deepEqual(uploads, [[0, [1, 2, 3]], [256, [1, 0x80000000, 3]]]);
});

test("expression UBO guards lost-context alignment and overflows cleanly", () => {
  const gl = {
    UNIFORM_BUFFER: 0x8a11,
    getParameter: () => 0, createBuffer: () => ({}), bindBuffer() {}, bufferData() {}, bufferSubData() {},
  };
  const ring = new ExpressionRing(gl, 16);
  assert.equal(ring.stride, 256);
  assert.equal(ring.size, 768);
  assert.throws(() => ring.update([{ words: new Uint32Array(5) }]), /Expression UBO overflow/);
});

test("17 visible shapes stop linking at the Tier 2 limit and recover on cull", () => {
  const gl = new MockWebGL2();
  const ext = { COMPLETION_STATUS_KHR: 0x91b1 };
  const parameter = gl.getProgramParameter.bind(gl);
  gl.getExtension = name => name === "KHR_parallel_shader_compile" ? ext : null;
  gl.getProgramParameter = (p, key) => key === ext.COMPLETION_STATUS_KHR || parameter(p, key);
  const pass = new RawPass(gl);
  // One band followed by a different number of negations, all sharing Tier 1.
  const layers = Array.from({ length: 17 }, (_, n) => {
    const words = new Uint32Array(4 + Math.ceil((n + 1) / 4) * 4 + 4);
    words.set([n + 1, 0, 1, 0x101]);
    words.fill(4 << 8, 5, 5 + n);
    return { bindings: [{ dtype: 2 }], segments: [{ words }] };
  });
  pass.install(layers[0], layers);
  assert.equal(pass.shapes.size, 17);
  function frame(visible) {
    pass.beginFrame();
    for (const layer of visible) assert.ok(pass.pass(layer));
    return pass.pending;
  }
  assert.equal(frame(layers), true);
  assert.equal(frame(layers), true);
  for (let i = 0; i < 4; i++) assert.equal(frame(layers), false);
  assert.equal(pass.cache.links, 16);
  assert.equal(pass.cache.entries.size, 16);
  assert.equal(frame(layers.slice(1)), true);
  assert.equal(frame(layers.slice(1)), false);
  assert.equal(pass.cache.links, 17);
  pass.dispose();
});
