// Run with node --test js/tests/native_geometry_cache.mjs.
import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer, createTexture, sceneGeometryBytes } from "../host/gl_native.js";
import { gpu } from "./gl_mock.mjs";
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

test("resident manifests reuse the scene's buffers and an adaptive zoom re-packs both", () => {
  const driver = gpu(), gl = driver.gl;
  const renderer = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  renderer.layer("src", "b0");

  // Rust's ledger allocates the tile once; later views keep its texture (no command) while its mesh changes.
  let seq = 0, packs = 0;
  const v3 = (blob, commands) => v3Wrap(++seq, commands, blob);
  const scene = () => renderer.visible[0].geometry;
  for (const [key, grid, zoom] of [[0x80000001, false, 1], [0x80000002, false, 2], [8, true, 3]]) {
    renderer.manifest(v3(manifest(key, grid, zoom), seq ? [] : [[4, 0, 0, 0, 0]]));
    // One vertex array and buffer pair for the scene, re-specified in place by each new mesh.
    const { vao, vbo, ibo } = scene(), texture = renderer.visible[0].tex;
    assert.deepEqual([vbo.uploads, ibo.uploads], [++packs, packs]);
    const [vertices, indices] = grid ? [(key + 1) ** 2, 6 * key ** 2] : [3, 3];
    assert.equal(scene().bytes, sceneGeometryBytes(vertices, indices));
    assert.deepEqual([vbo.bytes, ibo.bytes], [24 * vertices, 2 * indices]);
    renderer.manifest(v3(manifest(key, grid, zoom), []));
    assert.deepEqual([vbo.uploads, ibo.uploads], [packs, packs], "a resident mesh uploads nothing");
    assert.deepEqual([scene().vao, scene().vbo, scene().ibo], [vao, vbo, ibo]);
    assert.equal(renderer.visible[0].tex, texture);
  }
  renderer.dispose();
  assert.deepEqual([driver.live.size, driver.bytes], [0, 0]);
});
