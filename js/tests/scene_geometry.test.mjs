// Instanced world copies and per-scene merged geometry of the native renderer (issue #68, PR 1):
//  * every visible world copy of a tile is one instance of a single drawElementsInstanced call,
//    with its camera-relative df64 origin streamed through one shared buffer;
//  * each scene's tiles live in one vertex array / vertex buffer / index buffer that always fit
//    them exactly, are re-packed when Rust evicts or adds a tile, and die with their last tile;
//  * the renderer's GPU ledger, the mock context and Rust's residency ledger agree to the byte.
// Run: node --test js/tests/scene_geometry.test.mjs (after scripts/build-pages.sh, for the WASM engine).
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { CAP, WORLD, worldCopyRange } from "../geo/mercator.js";
import { Abi, POLL } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";
import { MAX_INSTANCES } from "../host/gl/scene_geometry.js";
import { NativeRenderer, RENDERER_BYTES, createTexture, sceneGeometryBytes } from "../host/gl_native.js";
import { gpu, mosaicManifest } from "./gl_mock.mjs";
import { buildManifest, v3Wrap } from "./maplibre_harness.mjs";

const ALLOC = 4, EVICT = 2, RESUME = 5;
const alloc = (id, group = 0) => [ALLOC, id, group, 0, 0];

function setup(t, options) {
  const driver = gpu(), gl = driver.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), undefined, undefined, options);
  t.after(() => {
    r.dispose();
    assert.deepEqual([driver.live.size, driver.bytes], [0, 0], "dispose() leaves no GL object behind");
  });
  // One frame: what it reports, its data-pass draws, and how often it called each GL function.
  const frame = (bounds, width, height, mesh = false) => {
    const before = { ...driver.calls };
    driver.log = [];
    const { draws, instances } = r.draw(bounds, width, height, mesh);
    const log = driver.log.filter((e) => e.op === "draw");
    driver.log = null;
    return { draws, instances, log, calls: (name) => (driver.calls[name] ?? 0) - (before[name] ?? 0) };
  };
  return { r, driver, frame };
}

// The renderer's ledger equals what the context holds, at every moment so far (peak), and its
// tile bytes follow Rust's model: padded four-byte texels plus each scene's merged geometry.
function assertExactBytes(r, driver) {
  assert.equal(r.gpuBytes, driver.bytes, "ledger vs GL");
  assert.equal(r.peakGpuBytes, driver.peak, "ledger peak vs GL peak");
  assert.equal(r.fixedGpuBytes(), RENDERER_BYTES, "LUT and world-copy origins");
  let model = 0;
  for (const t of r.tiles.values()) if (t.tex) model += (t.w + 2) * (t.h + 2) * 4;
  for (const scene of r.scenes.values()) {
    assert.ok(!scene.stale, "every scene is packed");
    assert.deepEqual([scene.vbo.bytes, scene.ibo.bytes], [scene.vertexBytes, scene.indexBytes]);
    assert.equal(scene.bytes, sceneGeometryBytes(scene.vertices, scene.indices));
    model += scene.bytes;
  }
  assert.equal(r.bytes, model, "tile bytes vs Rust's model");
}

const live = (driver, kind) => [...driver.live].filter((o) => o.kind === kind).length;
// The df64 words the renderer stages for a camera-relative origin.
const split = (dx, dy) => [Math.fround(dx), Math.fround(dy), Math.fround(dx - Math.fround(dx)), Math.fround(dy - Math.fround(dy))];

// Two tiles of half a world each: a camera 3.8 worlds wide sees four copies of both.
const halfWorld = (tx) => ({ id: tx, ifd: 0, tx, ty: 0, w: 4, h: 4, origin: [(tx - 1) * CAP, CAP], extent: [0, -WORLD, CAP, 0] });

test("every visible world copy of a tile is one instance of a single draw call", (t) => {
  const { r, driver, frame } = setup(t);
  r.layer("world", "b0");
  const tiles = [halfWorld(0), halfWorld(1)];
  r.manifest(v3Wrap(1, tiles.map((tile) => alloc(tile.id)), buildManifest(tiles)));
  const view = [-1.9 * WORLD, -CAP, 1.9 * WORLD, CAP];
  const copiesOf = (tile, [x0, , x1]) => {
    const [k0, k1] = worldCopyRange(tile.origin[0], tile.extent[0], tile.extent[2], x0, x1);
    return Array.from({ length: k1 - k0 + 1 }, (_, i) => k0 + i);
  };
  assert.deepEqual(tiles.map((tile) => copiesOf(tile, view)), [[-1, 0, 1, 2], [-2, -1, 0, 1]]);
  // Each instance carries the exact df64 split of its copy's origin relative to the camera centre.
  const assertOrigins = (log, bounds) => log.forEach((draw, i) => {
    const [ox, oy] = tiles[i].origin, mx = (bounds[0] + bounds[2]) / 2, my = (bounds[1] + bounds[3]) / 2;
    assert.deepEqual(draw.origins, copiesOf(tiles[i], bounds).map((k) => split(ox + k * WORLD - mx, oy - my)));
  });

  const f = frame(view, 76, 20);
  assert.deepEqual([f.draws, f.instances], [2, 8], "two tiles, four copies each");
  // One drawElements per copy would have been 8 calls: at least 3x fewer with 3+ copies visible.
  assert.ok(f.instances >= 3 * f.draws);
  assert.deepEqual([f.calls("drawElementsInstanced"), f.calls("drawElements"), f.calls("drawArrays")], [2, 0, 0]);
  assert.equal(f.calls("bufferSubData"), 1, "the frame's origins upload once");
  assert.equal(f.calls("bindVertexArray"), 2, "the scene's vertex array is bound once, then unbound");
  assertOrigins(f.log, view);

  // The same camera again: the buffer already holds these origins.
  const again = frame(view, 76, 20);
  assert.deepEqual([again.draws, again.instances, again.calls("bufferSubData")], [2, 8, 0]);
  // The overlay pass draws the same instances: twice the draws, still no upload.
  const overlay = frame(view, 76, 20, true);
  assert.deepEqual([overlay.draws, overlay.instances, overlay.calls("bufferSubData")], [4, 16, 0]);
  assert.deepEqual([r.frame.draws, r.frame.instances], [4, 16], "the frame reports its draws");
  // A moved camera streams new origins once: still one draw per tile, here for nine copies.
  const panned = [view[0] + CAP / 2, view[1], view[2] + CAP / 2, view[3]];
  const pan = frame(panned, 76, 20);
  assert.deepEqual([pan.draws, pan.instances, pan.calls("bufferSubData")], [2, 9, 1]);
  assertOrigins(pan.log, panned);
  assert.deepEqual([driver.draws, driver.instances], [10, 41], "the mock counted the same draws and instances");
});

test("tiles sharing an origin and its copies share one staged run and never move the instance pointer", (t) => {
  const { r, frame } = setup(t);
  r.layer("anchored", "b0");
  // Regular tiles of one IFD are offsets from a shared anchor origin.
  const tiles = [0, 1, 2].map((tx) => ({ id: tx, ifd: 0, tx, ty: 0, w: 4, h: 4, origin: [100, 50], extent: [4 * tx, -4, 4 * tx + 4, 0] }));
  r.manifest(v3Wrap(1, tiles.map((tile) => alloc(tile.id)), buildManifest(tiles)));
  const view = [98, 44, 114, 52];
  const f = frame(view, 16, 8);
  assert.deepEqual([f.draws, f.instances], [3, 3]);
  assert.equal(r.origins.count, 1, "three tiles, one origin record");
  assert.deepEqual(f.log.map((draw) => draw.origins), Array(3).fill([split(100 - 106, 50 - 48)]));
  assert.deepEqual([f.calls("bufferSubData"), f.calls("vertexAttribPointer"), f.calls("bindVertexArray")], [1, 0, 2]);
  const steady = frame(view, 16, 8);
  assert.deepEqual([steady.calls("bufferSubData"), steady.calls("vertexAttribPointer"), steady.calls("bufferData")], [0, 0, 0]);
});

test("a tile with more copies than the origin window draws them all in consecutive windows", (t) => {
  const { r, frame } = setup(t);
  r.layer("world", "b0");
  const tile = { id: 0, ifd: 0, tx: 0, ty: 0, w: 4, h: 4, origin: [-CAP, CAP], extent: [0, -WORLD, WORLD, 0] };
  r.manifest(v3Wrap(1, [alloc(0)], buildManifest([tile])));
  const f = frame([-150 * WORLD, -CAP, 150 * WORLD, CAP], 600, 2);
  assert.ok(f.instances > MAX_INSTANCES);
  assert.deepEqual([f.instances, f.draws, f.calls("bufferSubData")], [301, 2, 2]);
  assert.deepEqual(f.log.map((draw) => draw.origins.length), [MAX_INSTANCES, 301 - MAX_INSTANCES]);
  const expected = Array.from({ length: 301 }, (_, i) => split(-CAP + (i - 150) * WORLD, CAP));
  assert.deepEqual(f.log.flatMap((draw) => draw.origins), expected, "every copy exactly once, in order");
});

test("a scene's tiles share one vertex array that is re-packed on eviction and released with its last tile", (t) => {
  const { r, driver, frame } = setup(t);
  r.layer("mosaic", "b0");
  r.setScenes(["A", "B"]);
  const rect = (x0, x1, y0 = 0, y1 = 4) => [[x0, y0], [x1, y0], [x0, y1], [x1, y1]];
  const a = (tx) => ({ scene: 0, tx, corners: rect(4 * tx, 4 * tx + 4) });
  const b = (tx) => ({ scene: 1, tx, corners: rect(4 * tx, 4 * tx + 4, 4, 8) });
  // Each draw's index range of the merged buffers fetches exactly its own tile's corners.
  const assertOwnVertices = (records) => {
    const f = frame([0, 0, 12, 8], 12, 8);
    assert.deepEqual([f.draws, f.instances], [records.length, records.length]);
    const drawn = new Map(f.log.map((draw) => [draw.tile, draw.vertices.map(([x, y]) => [x, y])]));
    records.forEach((record, id) => {
      assert.deepEqual(drawn.get(r.visible[id].tex), [0, 1, 3, 0, 3, 2].map((i) => record.corners[i]), "tile " + r.visible[id].key);
    });
    return f;
  };

  const first = [a(0), a(1), a(2), b(0), b(1)];
  r.manifest(mosaicManifest(first));
  assert.deepEqual([...r.scenes.keys()], ["A", "B"]);
  const [sceneA, sceneB] = [r.scenes.get("A"), r.scenes.get("B")];
  // Two scenes: two vertex arrays and two buffer pairs for five tiles, plus the origin buffer.
  assert.deepEqual([live(driver, "VertexArray"), live(driver, "Buffer")], [2, 5]);
  assert.deepEqual([sceneA.bytes, sceneB.bytes], [sceneGeometryBytes(12, 18), sceneGeometryBytes(8, 12)]);
  assert.deepEqual(r.visible.map((tile) => [tile.geometry === sceneA ? "A" : "B", tile.indexOffset]),
    [["A", 0], ["A", 12], ["A", 24], ["B", 0], ["B", 12]]);
  assertExactBytes(r, driver);
  // Scene A's three tiles draw under one vertex array bind, scene B's two under another.
  assert.equal(assertOwnVertices(first).calls("bindVertexArray"), 3);

  // Rust evicts A's middle tile: the scene shrinks to its two survivors, in the same GL objects.
  const { vao, vbo, ibo } = sceneA;
  const second = [a(0), a(2), b(0), b(1)].map((record) => ({ ...record, alloc: false }));
  r.manifest(mosaicManifest(second, 4, { evict: [[0, 0, 1, 0]] }));
  assert.deepEqual([sceneA.vao, sceneA.vbo, sceneA.ibo], [vao, vbo, ibo]);
  assert.deepEqual([vbo.uploads, ibo.uploads, vbo.bytes, ibo.bytes], [2, 2, 8 * 24, 12 * 2], "one exact-fit re-pack");
  assert.equal(sceneA.bytes, sceneGeometryBytes(8, 12));
  assert.deepEqual([r.visible[0].indexOffset, r.visible[1].indexOffset], [0, 12], "the survivor moved into the gap");
  assert.deepEqual([sceneB.vbo.uploads, sceneB.ibo.uploads], [1, 1], "scene B was not touched");
  assertExactBytes(r, driver);
  assertOwnVertices(second);

  // Rust evicts every tile of B: its vertex array and buffers go with the last one.
  const third = second.slice(0, 2);
  r.manifest(mosaicManifest(third, 4, { evict: [[1, 0, 0, 0], [1, 0, 1, 0]] }));
  assert.deepEqual([...r.scenes.keys()], ["A"]);
  assert.deepEqual([live(driver, "VertexArray"), live(driver, "Buffer")], [1, 3]);
  assertExactBytes(r, driver);
  assertOwnVertices(third);
  assert.equal(r.v3.divergences, 0);

  // clear() drops every tile and with them every scene; only the LUT and the origin buffer remain.
  r.clear();
  assert.equal(r.scenes.size, 0);
  assert.deepEqual([live(driver, "VertexArray"), live(driver, "Buffer"), live(driver, "Texture")], [0, 1, 1]);
  assert.equal(driver.bytes, RENDERER_BYTES);
  assertExactBytes(r, driver);
});

// A single-view manifest of explicit meshes on 1x1 textures: `vertices` vertices each (their x
// offset is the vertex number, y the tile) and 300 indices that reach the tile's last vertex.
function meshManifest(tiles) {
  const nv = tiles.reduce((sum, tile) => sum + tile.vertices, 0), ni = 300;
  const vertexBase = 24 + 80 * tiles.length, indexBase = vertexBase + 24 * nv;
  const bytes = new Uint8Array(indexBase + 2 * ni * tiles.length);
  const dv = new DataView(bytes.buffer), word = (p, v) => dv.setUint32(p, v >>> 0, true);
  word(0, tiles.length); word(4, 8); word(20, nv);
  let first = 0;
  tiles.forEach(({ tx, vertices }, id) => {
    const p = 24 + 80 * id;
    word(p, id); word(p + 8, tx); word(p + 16, 1); word(p + 20, 1);
    word(p + 40, first); word(p + 44, vertices); word(p + 48, ni * id); word(p + 52, ni);
    [0, tx, vertices, tx].forEach((v, j) => dv.setFloat32(p + 56 + 4 * j, v, true));
    word(p + 76, 0x80000000 | (tx + 1));
    const words = new Float32Array(bytes.buffer, vertexBase + 24 * first, 6 * vertices);
    for (let i = 0; i < vertices; i++) words.set([i, tx], 6 * i);
    const indices = new Uint16Array(bytes.buffer, indexBase + 2 * ni * id, ni);
    for (let i = 0; i < ni; i += 3) indices.set([0, 1, vertices - 1], i);
    first += vertices;
  });
  return bytes;
}

test("a scene past 65535 vertices is indexed with 32 bits, and with 16 again once it shrinks", (t) => {
  // The byte totals are those of rg-exec's `index_width_is_priced_per_scene_and_follows_its_vertex_count`.
  const { r, driver, frame } = setup(t);
  r.layer("big", "b0");
  const gl = driver.gl, view = [-10, -10, 70000, 10];
  const [small, extra] = [{ tx: 0, vertices: 40_000 }, { tx: 1, vertices: 25_536 }];
  r.manifest(v3Wrap(1, [alloc(0)], meshManifest([small])));
  const scene = r.scenes.get(null);
  assert.deepEqual([scene.indexType, scene.bytes], [gl.UNSIGNED_SHORT, 40_000 * 24 + 300 * 2]);
  assert.equal(r.bytes, 36 + 40_000 * 24 + 300 * 2);

  // 65536 vertices: index 65535 would restart the primitive in 16 bits, so every index widens.
  r.manifest(v3Wrap(2, [alloc(1)], meshManifest([small, extra])));
  assert.deepEqual([scene.indexType, scene.bytes], [gl.UNSIGNED_INT, 65_536 * 24 + 600 * 4]);
  assert.equal(r.bytes, 2 * 36 + 65_536 * 24 + 600 * 4);
  assert.deepEqual(r.visible.map((tile) => tile.indexOffset), [0, 300 * 4]);
  assertExactBytes(r, driver);
  // The second tile's indices are rebased past the first: its last index is vertex 65535 of the scene.
  const wide = frame(view, 16, 16);
  assert.deepEqual(wide.log.map((draw) => draw.vertices.slice(0, 3).map(([x, y]) => [x, y])),
    [[[0, 0], [1, 0], [39_999, 0]], [[0, 1], [1, 1], [25_535, 1]]]);

  // Rust evicts the second tile: the scene fits 16-bit indices again.
  r.manifest(v3Wrap(3, [[EVICT, 0, 0, 1, 0]], meshManifest([small])));
  assert.deepEqual([scene.indexType, scene.bytes], [gl.UNSIGNED_SHORT, 40_000 * 24 + 300 * 2]);
  assert.equal(r.bytes, 36 + 40_000 * 24 + 300 * 2);
  assertExactBytes(r, driver);
  assert.deepEqual(frame(view, 16, 16).log.map((draw) => draw.vertices[2].slice(0, 2)), [[39_999, 0]]);
  assert.equal(r.v3.divergences, 0);
});

test("a failed install leaves no evicted tile in the draw list", (t) => {
  const { r, driver, frame } = setup(t);
  r.layer("world", "b0");
  const tiles = [0, 1].map((tx) => ({ id: tx, ifd: 0, tx, ty: 0, w: 4, h: 4, origin: [4 * tx, 4], extent: [0, -4, 4, 0] }));
  r.manifest(v3Wrap(1, tiles.map((tile) => alloc(tile.id)), buildManifest(tiles)));
  assert.equal(frame([0, 0, 8, 4], 8, 4).draws, 2);
  // The manifest evicts tile 1, then fails: it resumes rows tile 0 never received.
  const commands = [[EVICT, 0, 0, 1, 0], [RESUME, 0, 3, 0, 0]];
  assert.throws(() => r.manifest(v3Wrap(2, commands, buildManifest([tiles[0]]))), /resumes 3 rows/);
  assert.equal(r.installing, false);
  assert.deepEqual(r.drawTiles.map((tile) => tile.key), ["0/0/0"]);
  assert.equal(frame([0, 0, 8, 4], 8, 4).draws, 1, "the survivor still draws");
  assert.equal(driver.gl.getError(), 0);
});

// The production engine (release WASM) decides residency against a byte cap; the renderer executes
// its Manifest v3 on the mock context. Returns the renderer's bytes, or the engine's error.
const wasmBytes = await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url));
const fixture = new Uint8Array(await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url)));
async function streamView(t, cap) {
  const { instance: { exports: wasm } } = await WebAssembly.instantiate(wasmBytes, {});
  const { r, driver } = setup(t);
  r.layer("seam", "b0");
  const abi = new Abi(wasm, wasm.rg_engine_new(1 << 24, 8)), scratch = wasm.rg_alloc(fixture.length);
  // The planner's budget is generous: only the ledger's exact bytes meet the cap.
  abi.setPagedNative(false, 0); // Exercise the per-tile v3 charge model.
  abi.setNativeGpuBudget(1 << 26);
  abi.setNativeResidencyCap(cap);
  abi.setNativeFixedGpuBytes(r.fixedGpuBytes());
  // The whole 64x64 raster at its own resolution: four 32x32 fine tiles over one overview tile.
  abi.submit("nativeCamera", { bindings: [1, 0], bounds: [1000, 1936, 1064, 2000], width: 64, height: 64,
    ir: compileFormula("b0", { b0: 0 }) });
  for (;;) {
    const rec = abi.poll(1_000_000);
    if (rec.code === POLL.fetch) {
      const chunk = fixture.subarray(Number(rec.offset), Number(rec.offset + rec.len));
      new Uint8Array(wasm.memory.buffer, scratch, chunk.length).set(chunk);
      abi.responseBegin(rec.fetchId, 206, rec.offset);
      assert.equal(wasm.rg_ingest_bytes(abi.handle, rec.fetchId, scratch, chunk.length), 0);
      abi.fetchEnd(rec.fetchId, true);
    } else if (rec.code === POLL.view) {
      r.manifest(abi.view(rec.query));
    } else if (rec.code === POLL.strip) {
      r.upload(rec.desc, new Uint32Array(wasm.memory.buffer, abi.fragmentPtr(rec.token), rec.len / 4));
      abi.releaseFrag(rec.token);
    } else if (rec.code === POLL.done) {
      r.commit();
      assertExactBytes(r, driver);
      assert.equal(r.v3.divergences, 0);
      return { bytes: r.gpuBytes, tiles: r.visible.filter(Boolean).length, skipped: r.skipped.size };
    } else if (rec.code === POLL.failed) {
      return { error: rec.message };
    } else {
      assert.equal(rec.code, POLL.yield);
    }
  }
}

test("Rust's residency ledger prices the renderer's allocations to the byte", async (t) => {
  // Unconstrained, the view installs all five tiles: this is what the renderer really allocates.
  const free = await streamView(t, 1 << 26);
  assert.deepEqual([free.tiles, free.skipped], [5, 0]);
  // A cap of exactly those bytes still fits every tile: the ledger counts no byte more ...
  assert.deepEqual(await streamView(t, free.bytes), free);
  // ... and one byte less does not: it counts no byte fewer, and gives up the underlay to fit.
  const tight = await streamView(t, free.bytes - 1);
  assert.deepEqual([tight.tiles, tight.skipped], [4, 1]);
  assert.ok(tight.bytes < free.bytes);
});
