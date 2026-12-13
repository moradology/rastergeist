// Unit tests for the Screen Patches compositor state (js/host/patches.js). The GL
// mock fails on any use of a deleted object.
// Run: node --test js/tests/patches.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { createTexture, GpuLedger } from "../host/gl_native.js";
import { Patches } from "../host/patches.js";
import { gpu } from "./gl_mock.mjs";

const a = [0, 0, 1, 1], b = [1, 1, 2, 2];
function setup() {
  const g = gpu(), ledger = new GpuLedger();
  return { g, ledger, patches: new Patches(ledger, createTexture) };
}

test("empty -> streaming -> presented -> swapping -> presented", () => {
  const { g, ledger, patches } = setup();
  assert.deepEqual(patches.state, { name: "empty" });
  patches.allocate(g.gl, 8, 4, true);
  assert.deepEqual([ledger.bytes, patches.bytes, g.bytes], [288, 288, 288]);
  patches.stream(a);
  assert.deepEqual(patches.state, { name: "streaming", back: a });
  patches.upload(0, 0, 2, 2, new Uint8Array(16));
  patches.swap();
  assert.deepEqual(patches.state, { name: "presented", front: a });
  patches.allocate(g.gl, 8, 4, true);
  patches.stream(b);
  assert.deepEqual(patches.state, { name: "swapping", front: a, back: b });
  patches.bind();
  patches.swap();
  assert.deepEqual(patches.state, { name: "presented", front: b });
  assert.equal(ledger.bytes, 288, "reuse allocates nothing");
});

test("the front is dropped when not preserved, resized or cold", () => {
  const { g, ledger, patches } = setup();
  const present = () => {
    patches.allocate(g.gl, 8, 4, false);
    patches.stream(a);
    patches.swap();
  };
  present();
  patches.allocate(g.gl, 8, 4, false);
  assert.equal(patches.front, null);
  present();
  patches.allocate(g.gl, 4, 4, true);
  assert.equal(patches.front, null);
  assert.equal(ledger.bytes, 144);
  present();
  patches.stream(b);
  patches.dropFront();
  assert.deepEqual(patches.state, { name: "streaming", back: b });
});

test("a query without map bounds streams in empty", () => {
  const { g, patches } = setup();
  patches.allocate(g.gl, 8, 4, false);
  patches.stream(null);
  assert.deepEqual(patches.state, { name: "empty" });
});

test("release and failed allocation return every byte", () => {
  const { g, ledger, patches } = setup();
  patches.allocate(g.gl, 8, 4, false);
  patches.stream(a);
  patches.release();
  patches.release();
  assert.deepEqual([ledger.bytes, g.bytes, patches.bytes, patches.state.name], [0, 0, 0, "empty"]);
  g.gl.checkFramebufferStatus = () => "INCOMPLETE";
  assert.throws(() => patches.allocate(g.gl, 8, 4, false), /texture allocation failed for 8x4/);
  assert.deepEqual([ledger.bytes, g.bytes, patches.width], [0, 0, 0]);
  assert.equal(g.errors, 0);
});

test("bounds are tracked without textures (2D canvas fallback)", () => {
  const { patches } = setup();
  patches.stream(a);
  patches.bind();
  patches.upload(0, 0, 1, 1, new Uint8Array(4));
  patches.dropFront();
  assert.deepEqual(patches.state, { name: "streaming", back: a });
});

test("issue #125: interrupted first streaming render preserves partial back pixels as front", () => {
  const { g, patches } = setup();
  patches.allocate(g.gl, 8, 4, true);
  patches.stream(a);
  assert.equal(patches.hasBackPixels, false);
  patches.upload(0, 0, 2, 2, new Uint8Array(16));
  assert.equal(patches.hasBackPixels, true);
  assert.equal(patches.front, null);
  // Interrupted before completion: promote arrived back pixels to front before starting next zoom.
  patches.swap();
  assert.equal(patches.hasBackPixels, false);
  assert.deepEqual(patches.front, a);
  patches.allocate(g.gl, 8, 4, true);
  patches.stream(b);
  assert.deepEqual(patches.state, { name: "swapping", front: a, back: b });
});

test("failed #clear() in swap() releases invalid textures instead of committing a stale swap", () => {
  const { g, ledger, patches } = setup();
  patches.allocate(g.gl, 8, 4, true);
  patches.stream(a);
  patches.upload(0, 0, 2, 2, new Uint8Array(16));
  g.gl.checkFramebufferStatus = () => "INCOMPLETE";
  assert.equal(patches.swap(), false);
  assert.deepEqual(patches.state, { name: "empty" });
  assert.equal(patches.front, null);
  assert.equal(patches.back, null);
  assert.equal(patches.hasBackPixels, false);
  assert.deepEqual([ledger.bytes, g.bytes, patches.bytes], [0, 0, 0]);
});

test("failed #clear() during allocate() texture reuse throws and releases invalid textures", () => {
  const { g, ledger, patches } = setup();
  patches.allocate(g.gl, 8, 4, true);
  patches.stream(a);
  patches.swap();
  g.gl.checkFramebufferStatus = () => "INCOMPLETE";
  assert.throws(() => patches.allocate(g.gl, 8, 4, true), /texture clear failed for 8x4/);
  assert.deepEqual(patches.state, { name: "empty" });
  assert.deepEqual([ledger.bytes, g.bytes, patches.bytes], [0, 0, 0]);
});
