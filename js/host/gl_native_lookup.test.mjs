// Browser-free tests for the native renderer's CPU-side value @ cursor lookup.
// Run: node --test js/host/gl_native_lookup.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";

import { NativeRenderer, decodeR32ui, meshFromVertices, meshPixel } from "./gl_native.js";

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

test("lookup reads drawn R32UI words, honours the ready frontier, fine level first, and skips RGBA", () => {
  const r = Object.create(NativeRenderer.prototype);
  const make = (ifd, key, w, h, fill, readyRows) => {
    const { verts, indices } = tileVerts(0, 0, 400, 400, w, h);
    const values = new Uint32Array(w * h).fill(encode(fill));
    return { key, ifd, tx: 0, ty: 0, w, h, tex: {}, values, mesh: meshFromVertices(verts), indices,
      ni: indices.length, readyRows, origin: [5_000_000.5, -100.25], bbox: [0, 0, 400, 400] };
  };
  const fine = make(0, "0/0/0", 4, 4, 42.5, 2);
  fine.values[0] = 0; // nodata at col 0, row 0
  const coarse = make(1, "1/0/0", 2, 2, 7, 2);
  r.tiles = new Map([[coarse.key, coarse], [fine.key, fine]]);
  r.ifd = 0;
  r.underlayIfd = 1;
  r.isRgba = false;
  const ox = 5_000_000.5, oy = -100.25;
  // Row 0 of the fine tile (top 100 m).
  let hit = r.lookup(ox + 150, oy + 350);
  assert.deepEqual(hit, { value: 42.5, valid: true, ifd: 0, tx: 0, ty: 0, col: 1, row: 0 });
  hit = r.lookup(ox + 50, oy + 350);
  assert.equal(hit.valid, false);
  assert.ok(Number.isNaN(hit.value));
  // Fine row 3 has not arrived: the coarse underlay is what's drawn there.
  hit = r.lookup(ox + 150, oy + 50);
  assert.equal(hit.ifd, 1);
  assert.equal(hit.value, 7);
  // Periodic world copies and outside the tile.
  assert.equal(r.lookup(ox + 150 + 2 * Math.PI * 6378137, oy + 350).value, 42.5);
  assert.equal(r.lookup(ox - 10, oy + 350), null);
  r.isRgba = true;
  assert.equal(r.lookup(ox + 150, oy + 350), null);
});
