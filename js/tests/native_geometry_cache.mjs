// Run with node --test js/tests/native_geometry_cache.mjs.
import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer } from "../host/gl_native.js";
import { v3Wrap } from "./maplibre_harness.mjs";

// MeshVertex: [off_hi.x, off_hi.y, off_lo.x, off_lo.y, px.u, px.v] (24 B).
const VERTEX_FLOATS = 6;

function manifest(key, grid, zoom) {
  const verts = grid ? (key + 1) ** 2 : 3;
  const indices = grid ? 6 * key ** 2 : 3;
  const bytes = new Uint8Array(104 + 4 * VERTEX_FLOATS * verts + 2 * indices);
  const dv = new DataView(bytes.buffer);
  const word = (p, n) => dv.setUint32(p, n, true);
  word(0, 1);
  word(4, 8);
  word(20, verts);
  word(24 + 16, 64);
  word(24 + 20, 64);
  word(24 + 44, verts);
  word(24 + 52, indices);
  word(24 + 76, key);
  const vertices = new Float32Array(bytes.buffer, 104, VERTEX_FLOATS * verts);
  const elements = new Uint16Array(bytes.buffer, 104 + 4 * VERTEX_FLOATS * verts);
  if (grid) {
    for (let y = 0; y <= key; y++) {
      for (let x = 0; x <= key; x++) {
        const i = y * (key + 1) + x;
        vertices.set([x, y, 0, 0, x * 64 / key, y * 64 / key], VERTEX_FLOATS * i);
        if (x < key && y < key) {
          const j = i + key + 1;
          elements.set([i, i + 1, j + 1, i, j + 1, j], 6 * (y * key + x));
        }
      }
    }
  } else {
    vertices.set([0, 0, 0, 0, 0, 0, zoom, 0, 0, 0, 64, 0, 0, zoom, 0, 0, 0, 64]);
    elements.set([0, 1, 2]);
  }
  return bytes;
}

test("resident manifests reuse GPU buffers and adaptive zoom replaces both", () => {
  // Record calls at the GL upload boundary of the production manifest reader.
  const uploads = [];
  const gl = {
    ARRAY_BUFFER: 1, ELEMENT_ARRAY_BUFFER: 2,
    bufferData(target) { uploads.push(target); },
    createBuffer() { return {}; }, createVertexArray() { return {}; },
    deleteVertexArray() {}, deleteBuffer() {}, bindBuffer() {},
    bindVertexArray() {}, enableVertexAttribArray() {}, vertexAttribPointer() {},
  };
  const renderer = Object.assign(Object.create(NativeRenderer.prototype), {
    gl, tiles: new Map(), shared: new Map(), bytes: 0, byteCap: 1 << 20,
    lastSeq: 0, groupIndex: new Map(), v3: { manifests: 0, commands: 0, divergences: 0 },
    coarseDroppedViews: new Set(), viewSerial: 0,
    texture: () => ({}),
    grid(n) {
      assert.ok([8, 16, 32].includes(n), "content key reached shared grid creation");
      return NativeRenderer.prototype.grid.call(this, n);
    },
  });

  // Rust's ledger allocates the tile once; later views keep its texture (no command) while its mesh changes.
  let seq = 0;
  const v3 = (blob, commands) => v3Wrap(++seq, commands, blob);
  for (const [key, grid, zoom] of [[0x80000001, false, 1], [0x80000002, false, 2], [8, true, 3]]) {
    uploads.length = 0;
    renderer.manifest(v3(manifest(key, grid, zoom), seq ? [] : [[4, 0, 0, 0, 0]]));
    assert.deepEqual(uploads, [gl.ARRAY_BUFFER, gl.ELEMENT_ARRAY_BUFFER]);
    assert.deepEqual([...renderer.shared.keys()], grid ? [8] : []);
    const resident = renderer.visible[0];
    const [vbo, ebo, texture] = [resident.vbo, resident.ebo, resident.tex];
    uploads.length = 0;
    renderer.manifest(v3(manifest(key, grid, zoom), []));
    assert.deepEqual(uploads, []);
    assert.equal(renderer.visible[0].vbo, vbo);
    assert.equal(renderer.visible[0].ebo, ebo);
    assert.equal(renderer.visible[0].tex, texture);
  }
});
