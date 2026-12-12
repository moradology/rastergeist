// Browser-free tests for the native renderer's CPU-side value @ cursor lookup.
// Run: node --test js/host/gl_native_lookup.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";

import { NativeRenderer, createTexture, decodeR32ui, meshFromVertices, meshPixel } from "./gl_native.js";

import { MockWebGL2 } from "../tests/maplibre_harness.mjs";
import { mosaicStack } from "../tests/paged_harness.mjs";

// rg_core::r32ui::encode
function encode(v) {
  const f = new Float32Array([v]);
  if (!Number.isFinite(f[0])) return 0;
  return (new Uint32Array(f.buffer)[0] ^ 0x7f800000) >>> 0;
}

// Split an f64 offset into the df64 (hi, lo) f32 words the manifest carries.
function split(v) {
  const hi = Math.fround(v);
  return [hi, Math.fround(v - hi)];
}

// A 2x2-cell regular grid covering `size` CSS pixels of a w x h tile, origin-relative 3857.
function tileVerts(x0, y0, x1, y1, w, h) {
  const verts = [];
  for (let j = 0; j <= 2; j++) {
    for (let i = 0; i <= 2; i++) {
      const [xh, xl] = split(x0 + ((x1 - x0) * i) / 2);
      const [yh, yl] = split(y1 - ((y1 - y0) * j) / 2);
      verts.push(xh, yh, xl, yl, (w * i) / 2, (h * j) / 2);
    }
  }
  const indices = [];
  for (let y = 0; y < 2; y++) {
    for (let x = 0; x < 2; x++) {
      const a = y * 3 + x, b = a + 1, c = b + 3, d = c - 1;
      indices.push(a, b, c, a, c, d);
    }
  }
  return { verts: new Float32Array(verts), indices: Uint16Array.from(indices) };
}

test("decodeR32ui inverts the R32UI encoding, 0 = nodata", () => {
  for (const v of [0, -0, 1.5, -1234.5678, 3.4e38, 1e-40, Math.fround(0.1)]) {
    const d = decodeR32ui(encode(v));
    assert.ok(Object.is(d, Math.fround(v)), `${v} -> ${d}`);
  }
  assert.ok(Number.isNaN(decodeR32ui(0)));
  assert.equal(encode(Infinity), 0);
});

test("meshFromVertices reconstructs hi + lo beyond f32 precision", () => {
  const off = 12345678.9123; // needs more than 24 mantissa bits
  const [h, l] = split(off);
  const mesh = meshFromVertices(new Float32Array([h, -h, l, -l, 7, 9]));
  assert.ok(Math.abs(mesh[0] - off) < 1e-6);
  assert.ok(Math.abs(mesh[1] + off) < 1e-6);
  assert.deepEqual([mesh[2], mesh[3]], [7, 9]);
  assert.ok(Math.abs(Math.fround(off) - off) > 1e-4, "f32 alone would be off");
});

test("meshPixel inverts the triangle mesh", () => {
  const { verts, indices } = tileVerts(1000, 2000, 1256, 2256, 256, 256);
  const mesh = meshFromVertices(verts);
  const [u, v] = meshPixel(mesh, indices, indices.length, 1000 + 10.25, 2256 - 200.5);
  assert.ok(Math.abs(u - 10.25) < 1e-9 && Math.abs(v - 200.5) < 1e-9);
  assert.equal(meshPixel(mesh, indices, indices.length, 999, 2100), null);
});

test("lookup reads the first valid page across holes and repeated worlds", () => {
  const gl = new MockWebGL2();
  const renderer = new NativeRenderer(gl, (...args) => createTexture(gl, ...args),
    { gpuBudgetBytes: 64 << 20 }, undefined, { programs: false });
  const stack = mosaicStack(4);
  try {
    renderer.manifest(stack.manifest);
    assert.equal(renderer.lookup(2.5, -2.5), null);
    for (const strip of stack.strips) renderer.upload(...strip);
    for (const copy of [0, 1]) {
      const x = copy * 2 * Math.PI * 6378137;
      assert.equal(renderer.lookup(x + 2.5, -2.5).value, 1);
      assert.equal(renderer.lookup(x + 1.5, -2.5).value, 4);
      assert.equal(renderer.lookup(x + 0.5, -2.5).valid, false);
      assert.equal(renderer.lookup(x - 10, -2.5), null);
    }
    renderer.isRgba = true;
    assert.equal(renderer.lookup(2.5, -2.5), null);
  } finally {
    renderer.dispose();
  }
});

test("large-mosaic budget only expands opted-in desktop contexts", () => {
  const budget = (profile) => NativeRenderer.capabilities(null, profile).gpuBudgetBytes >>> 20;
  assert.equal(budget({ deviceMemory: 8 }), 192);
  assert.equal(budget({ deviceMemory: 8, largeDesktopMosaic: true }), 512);
  assert.equal(budget({ deviceMemory: 4, largeDesktopMosaic: true }), 64);
  assert.equal(budget({ mobile: true, largeDesktopMosaic: true }), 48);
  assert.equal(budget({ deviceMemory: 2, largeDesktopMosaic: true }), 32);
});
