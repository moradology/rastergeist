// Manifest v4 (the GPU virtual page pool) on the direct renderer and the MapLibre renderer:
// the wire codec, the command executor, strip routing into page slots, exact byte accounting,
// the one-draw scene pass and failure recovery. Pixel output is proven in SwiftShader by
// js/tests/paged_sampling.test.mjs; the Rust side of every command by rg-sim's page_pool_tests.
// Run: node --test js/tests/paged_manifest.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { describe } from "node:test";

import {
  GpuAllocationError, GpuLedger, INSTANCE_BUFFER_BYTES, LUT_BYTES, ManifestSequenceError, NativeRenderer,
  PAGED_RGBA_SAMPLING_GLSL, PAGED_SAMPLING_GLSL, RENDERER_STATE, UPLOAD_STATUS, createTexture,
  manifestVersion, pageTableBytes, poolBytes, poolCommand, poolGeometry, sceneGeometryBytes,
} from "../host/gl_native.js";
import { V4_FLAG_MOSAIC, V4_FLAG_STACK, V4_FREE_POOL, readV4 } from "../host/gl/manifest_codec.js";
import { GLStateGuard, LAYER_PAGED_DATA_SHADER, SharedTileRenderer } from "../maplibre/internals.js";
import { gpu } from "./gl_mock.mjs";
import { MockWebGL2 } from "./maplibre_harness.mjs";
import { PT_VALID, PagedFixture, V4, encodeR32ui, encodeV4, takeSeq } from "./paged_harness.mjs";

const CAPS = { maxTextureSize: 8192, maxArrayTextureLayers: 2048, gpuBudgetBytes: 1 << 26, tested: true, reason: null, pagedNative: true };
const FIXED = LUT_BYTES + INSTANCE_BUFFER_BYTES;
const WORLD = 2 * Math.PI * 6378137;

// A 64 x 64 gradient in 32-texel tiles over a 32 x 32 overview, cut into 16-texel pages: page
// boundaries fall inside every tile, and four fine tiles share no page. One texel is nodata.
const value = (x, y) => (x === 21 && y === 37 ? null : 1 + x + 64 * y);
const levels = () => [
  { ifd: 0, dims: [64, 64], tile: [32, 32], value },
  { ifd: 1, dims: [32, 32], tile: [64, 64], value: (x, y) => 10000 + x + 32 * y },
];
const fixture = (options = {}) => new PagedFixture({ levels: levels(), pageLog2: 4, atlasLog2: 1, origin: [1000, 2000], res: 10, ...options });

function direct(gl = new MockWebGL2(), options = {}) {
  const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), CAPS, new GpuLedger(),
    { programs: false, pagedNative: true, ...options });
  r.layer("src", "b0", false);
  r.style(0, 1, false, new Uint8Array(1024), false);
  return r;
}

// What the mock context holds: every live buffer and texture (array textures count their layers).
const glBytes = (gl) => gl.objects.filter((o) => gl.alive(o))
  .reduce((sum, o) => sum + (o.type === "Buffer" ? o.bytes ?? 0 : o.type === "Texture" ? (o.w ?? 0) * (o.h ?? 0) * (o.depth ?? 1) * 4 : 0), 0);
const liveObjects = (gl) => gl.objects.filter((o) => gl.alive(o) && ["Texture", "Buffer", "VertexArray", "Framebuffer"].includes(o.type));

// Rust's byte model (rg-exec page_residency.rs): pool texStorage3D + page table + scene mesh.
function assertExactBytes(r, f, scene = true) {
  const mesh = scene ? sceneGeometryBytes(r.paged.vertices.length / 6, r.paged.indices.length) : 0;
  assert.equal(r.bytes, f.poolBytes + f.tableBytes + mesh, "pool + page table + scene mesh, to the byte");
  assert.equal(r.fixedGpuBytes(), FIXED, "everything else is fixed");
  assert.equal(r.gpuBytes, glBytes(r.gl), "the ledger counts exactly what GL holds");
}

// The host's page-table mirror and pool texels against the fixture, for every page and texel.
function assertLockstep(r, f) {
  const pool = r.pool, g = pool.geometry;
  f.levels.forEach((level, l) => {
    const size = 1 << g.pageLog2;
    for (let py = 0; py * size < level.dims[1]; py++) {
      for (let px = 0; px * size < level.dims[0]; px++) {
        assert.equal(pool.mirror[pool.texel(l, px, py)], f.entry(l, px, py), `page table entry of level ${l} page ${px},${py}`);
      }
    }
    for (let y = 0; y < level.dims[1]; y++) {
      for (let x = 0; x < level.dims[0]; x++) {
        const state = f.texel(l, x, y), at = pool.locate(level.ifd, x, y);
        if (state === "absent") { assert.equal(at, null, `texel ${x},${y} of level ${l} is not resident`); continue; }
        assert.deepEqual(at, f.poolTexel(l, x, y), `pool address of texel ${x},${y} of level ${l}`);
        const word = pool.tex.image[(at[2] * pool.tex.h + at[1]) * pool.tex.w + at[0]];
        assert.equal(word, encodeR32ui(level.value(x, y)), `pool word of texel ${x},${y} of level ${l}`);
      }
    }
  });
}

// Stream every tile of level l in strips of `rows` rows.
function stream(r, f, l, rows = Infinity, check = null) {
  for (const [tx, ty] of f.tiles(l)) {
    const h = f.tileRect(l, tx, ty)[3] - f.tileRect(l, tx, ty)[1];
    for (let start = 0; start < h; start += Math.min(rows, h)) {
      r.upload(...f.strip(l, tx, ty, start, rows));
      check?.();
    }
  }
}

describe("wire codec", () => {
  test("readV4 round-trips a manifest and refuses stale, truncated or foreign blobs", () => {
    const f = fixture(), bytes = f.manifest(), plan = readV4(bytes, 0);
    assert.equal(manifestVersion(bytes), 4);
    const foreign = new Uint8Array(new Uint32Array([0x52474d33, 1, 0, 0, 0, 0, 0, 0]).buffer);
    assert.equal(manifestVersion(foreign), 0);
    assert.equal(manifestVersion(new Uint8Array(8)), 0);
    assert.deepEqual(poolCommand(bytes), f.poolCommand());
    assert.equal(poolCommand(f.update([])), null, "a manifest that keeps the pool names none");
    assert.deepEqual(plan.commands[0], f.poolCommand());
    assert.deepEqual(poolGeometry(plan.commands[0]), { pageLog2: 4, atlasLog2: 1, rgba: false, layers: f.layers,
      sideLog2: f.sideLog2, colsLog2: 1, rows: 1 });
    assert.equal(plan.scenes[0].lodBias, 0, "older v4 records have zero in the reserved word");
    const lodBias = Math.fround(Math.log2(1.15));
    assert.equal(readV4(fixture({ lodBias }).manifest(), 0).scenes[0].lodBias, lodBias);
    assert.throws(() => readV4(fixture({ lodBias: Infinity }).manifest(), 0), /LOD bias/);
    assert.equal(plan.rowStreaming, true);
    assert.equal(plan.rgba, false);
    const scene = plan.scenes[0], sent = f.scene();
    assert.deepEqual(scene.origin, [1000, 2000]);
    assert.deepEqual(scene.size, [64, 64]);
    assert.deepEqual(scene.levels.map((l) => [l.ifd, l.dims, l.window, l.tile, l.scale]),
      [[0, [64, 64], 0, [32, 32], [1, 1]], [1, [32, 32], 1, [64, 64], [0.5, 0.5]]]);
    assert.deepEqual(scene.vertices, sent.vertices);
    assert.deepEqual(scene.indices, sent.indices);
    assert.throws(() => readV4(bytes, plan.seq), ManifestSequenceError);
    assert.throws(() => readV4(bytes.subarray(0, bytes.length - 2), 0), /length differs/);
    assert.throws(() => readV4(bytes.subarray(0, 40), 0), /Truncated/);
    assert.throws(() => readV4(foreign, 0), /Not a Manifest v4/);
  });
});

describe("direct executor", () => {
  test("POOL, WIN and MAP allocate exactly what Rust's ledger charges; strips land in the slots their pages map to", () => {
    const r = direct(), gl = r.gl, f = fixture();
    r.manifest(f.manifest());
    assert.equal(r.pagedView, true);
    assert.equal(liveObjects(gl).filter(o => o.type === "Texture").length, 3, "pool, table and ramp");
    assertExactBytes(r, f);
    assert.deepEqual([r.pool.tex.w, r.pool.tex.h, r.pool.tex.depth], [32, 32, f.layers], "2 x 2 pages of 16 texels per layer");
    assert.equal(f.layers, Math.ceil((16 + 4) / 4));
    assertLockstep(r, f);
    // The root first, then the fine level in 5-row strips: after every strip the mirror, the
    // row frontiers and every resident texel agree with the reference.
    stream(r, f, 1);
    assertLockstep(r, f);
    stream(r, f, 0, 5, () => assertLockstep(r, f));
    for (const [key, page] of f.mapped) assert.equal(page.ready, page.rows, key + " is complete");
    assertExactBytes(r, f);
    const stats = r.pagedStats;
    assert.equal(stats.divergences, 0);
    assert.equal(stats.maps, 20);
    assert.equal(stats.segmentsSkipped, 0);
    assert.deepEqual(stats.pool, { pageSize: 16, atlas: 2, layers: f.layers, slots: 4 * f.layers, used: 20, parked: 0, rgba: false });
    assert.deepEqual(stats.pageTable, { windows: 2, bytes: f.tableBytes });
    assert.deepEqual(gl.violations, [], "no upload saw dirty unpack state");
    assert.deepEqual(Object.values(gl.s.pixel).slice(1, 4), [0, 0, 0], "the strip segmentation left the unpack state at its defaults");
  });

  test("worker-owned strip uploads read no GL state and restore row length after errors", () => {
    const gl = new MockWebGL2(), f = fixture();
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const r = direct(gl, { privateUnpack: true });
    r.manifest(f.manifest());
    const prior = { ...gl.s.pixel };
    gl.getParameter = () => { throw Error("synchronous GL query during strip upload"); };
    stream(r, f, 0, 5);
    assertLockstep(r, f);
    assert.deepEqual(gl.s.pixel, prior);
    gl.texSubImage3D = () => { throw Error("injected upload failure"); };
    assert.throws(() => stream(r, f, 1, 5), /injected upload failure/);
    assert.deepEqual(gl.s.pixel, prior);
  });

  test("the page table reaches the GPU once per frame: only the rows that changed, never per strip", () => {
    const r = direct(), gl = r.gl, f = fixture();
    r.manifest(f.manifest());
    const tableUploads = () => gl.uploads.filter((u) => u.texture === r.pool.table);
    assert.equal(tableUploads().length, 0, "installing a manifest uploads no page table");
    const first = r.flushPages();
    assert.ok(first > 0 && first <= f.tableBytes);
    assert.equal(tableUploads().length, 2, "one upload per dirty window");
    assert.equal(r.flushPages(), 0, "nothing changed: nothing uploaded");
    stream(r, f, 0, 8);
    assert.equal(tableUploads().length, 2, "strips only dirty the mirror");
    assert.ok(r.flushPages() > 0);
    assert.equal(tableUploads().length, 3, "the fine window, once");
    assert.equal(r.pagedStats.ptFlushes, 2);
  });

  test("UNMAP parks a page, a warm MAP brings its rows back without an upload, EVICT frees the slot", () => {
    const r = direct(), f = fixture();
    r.manifest(f.manifest());
    stream(r, f, 1);
    stream(r, f, 0);
    const pool = r.pool, slot = f.mapped.get("0/1/2").slot, uploads = r.gl.uploads.length;
    r.manifest(f.update([[V4.UNMAP, 0, 1, 2, 0]]));
    assert.equal(pool.mirror[pool.texel(0, 1, 2)], 0, "the entry is cleared");
    assert.equal(pool.locate(0, 20, 40), null, "a parked page is not addressable");
    assert.deepEqual([pool.used, pool.parked], [20, 1], "it keeps its slot");
    assert.equal(r.lookup(1000 + 205, 2000 - 405).ifd, 1, "its fragments fall back to the root level");
    r.manifest(f.update([[V4.MAP, 0, 1, 2, slot | 16 << 16]]));
    assert.equal(pool.mirror[pool.texel(0, 1, 2)], (slot | 16 << 15 | PT_VALID) >>> 0, "the warm map carries its rows");
    assert.equal(r.gl.uploads.length, uploads, "no texel was uploaded again");
    assert.equal(r.pagedStats.warmMaps, 1);
    assertLockstep(r, f);
    r.manifest(f.update([[V4.EVICT, slot]]));
    f.mapped.delete("0/1/2");
    assert.deepEqual([pool.used, pool.parked], [19, 0]);
    assertLockstep(r, f);
    // The page is mapped cold again: its tile streams once more, and only the segments of the
    // incomplete page are written (the tile's three complete pages are skipped).
    r.manifest(f.update([[V4.MAP, 0, 1, 2, slot]]));
    f.mapped.set("0/1/2", { slot, ready: 0, rows: 16 });
    const skipped = r.pagedStats.segmentsSkipped, written = r.gl.uploads.length;
    assert.equal(r.upload(...f.strip(0, 0, 1, 0, 32)), true);
    assert.equal(r.pagedStats.segmentsSkipped - skipped, 3);
    assert.equal(r.gl.uploads.length - written, 1, "one segment, into the page's slot");
    assert.equal(r.upload(...f.strip(0, 0, 1, 0, 32)), false, "a replayed strip writes nothing");
    assertLockstep(r, f);
    assert.equal(r.pagedStats.divergences, 0);
    assertExactBytes(r, f);
  });

  test("commands naming what the pool does not hold are divergences; rows it does not hold are refused", () => {
    const r = direct(), f = fixture();
    r.manifest(f.manifest({ mapLevels: [1] }));
    r.manifest(f.update([[V4.EVICT, 9], [V4.UNMAP, 0, 0, 0, 0], [V4.COMMIT, 0]]));
    assert.equal(r.pagedStats.divergences, 3, "an empty slot, an unmapped page and an incomplete page");
    assert.equal(r.pool.used, 4);
    // A warm map may never promise rows the host lacks: unwritten texels would be shown.
    assert.throws(() => r.manifest(f.update([[V4.MAP, 0, 0, 0, 7 | 4 << 16]])), /resumes 4 rows/);
    assert.equal(r.takeResidencyLost(), true, "the failed manifest left nothing behind");
    assert.equal(r.takeResidencyLost(), false);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.gpuBytes, FIXED);
    assert.deepEqual(liveObjects(r.gl).length, 2, "only the LUT and the origin buffer remain");
  });

  test("a moved window re-addresses its level; WIN_FREE, DROP_PAGES and CLEAR_LAYER free pages but keep the pool", () => {
    const r = direct(), f = fixture();
    r.manifest(f.manifest({ mapLevels: [1] }));
    stream(r, f, 1);
    const pool = r.pool, before = r.gpuBytes;
    // The fine window moves to page (1, 1): pages outside [1, 1 + side) are no longer addressable.
    r.manifest(f.update([[V4.WIN, 0 | 0 << 16, 0, 1, 1], [V4.MAP, 0, 1, 1, 8]]));
    assert.equal(r.pagedStats.windowMoves, 1);
    assert.deepEqual(pool.windows[0], { group: 0, ifd: 0, ox: 1, oy: 1 });
    assert.equal(pool.mirror[pool.texel(0, 1, 1)], (8 | PT_VALID) >>> 0);
    assert.deepEqual(Array.from(r.paged.uniforms.window.subarray(0, 4)), [0, 0, 1, 1], "the shader's range check follows the window");
    assert.throws(() => r.manifest(f.update([[V4.MAP, 0, 0, 0, 9]])), /outside its window/);
    assert.equal(r.takeResidencyLost(), true);

    const s = direct(), g = fixture();
    s.manifest(g.manifest());
    stream(s, g, 1);
    const bytes = s.gpuBytes;
    // The fine level loses its window: its scene record names none.
    g.levels[0].window = -1;
    s.manifest(g.update([[V4.WIN_FREE, 0]]));
    assert.equal(s.pool.windows[0], null);
    assert.deepEqual([s.pool.used, s.pool.parked], [20, 16], "the level's pages are parked, not freed");
    assert.deepEqual(Array.from(s.paged.uniforms.window.subarray(0, 4)), [-1, 0, 0, 0], "a level without a window resolves nothing");
    g.levels[0].window = 0;
    s.manifest(encodeV4({ seq: takeSeq(), commands: [[V4.DROP_PAGES], ...g.windowCommands()], scene: g.scene() }));
    assert.equal(s.pool.used, 0);
    assert.equal(s.gpuBytes, bytes, "DROP_PAGES keeps the pool, the page table and the mesh");
    assert.ok(s.paged);
    s.manifest(encodeV4({ seq: takeSeq(), commands: [[V4.CLEAR_LAYER]] }));
    assert.equal(s.paged, null, "CLEAR_LAYER drops the scene mesh");
    assert.equal(s.gpuBytes, FIXED + g.poolBytes + g.tableBytes, "and keeps the pool unless POOL follows");
    assert.equal(s.drawsData, false);
    assert.ok(before > 0);
  });

  test("a POOL re-init deletes before it allocates: the peak is max(old, new), never their sum", () => {
    const r = direct(), small = fixture({ atlasLog2: 0 }), big = fixture({ pageLog2: 5, atlasLog2: 0 });
    r.manifest(small.manifest());
    const first = r.gpuBytes;
    r.manifest(big.manifest());
    assertExactBytes(r, big);
    assert.equal(r.pagedStats.pools, 2);
    assert.equal(r.peakGpuBytes, Math.max(first, r.gpuBytes), "the old pool was gone before the new one was allocated");
    assert.equal(liveObjects(r.gl).filter((o) => o.type === "Texture").length, 3, "the pool, the page table and the LUT");
  });

  test("FREE_POOL then POOL for another and the same id in one manifest never holds the old storage beside new", () => {
    const r = direct(), f = fixture(), next = fixture();
    // The old pool is larger than its successor, so holding it beside pool 1 would show.
    f.layers = 8;
    r.manifest(f.manifest());
    stream(r, f, 1);
    const before = r.gpuBytes;
    assert.ok(f.poolBytes > next.poolBytes);
    // Pool 1 stands for a band that joins the view: allocated first, it fits only once pool 0 is gone.
    const [, ...geometry] = next.poolCommand(), other = [1 << 8 | V4.POOL, ...geometry];
    r.manifest(encodeV4({ seq: takeSeq(), flags: V4.FLAG_ROW_STREAMING, scene: next.scene(),
      commands: [[V4_FREE_POOL], other, next.poolCommand(), ...next.windowCommands(), ...next.mapCommands(1)] }));
    assert.equal(r.gpuBytes, before - f.poolBytes + 2 * next.poolBytes + next.tableBytes);
    assert.equal(r.peakGpuBytes, r.gpuBytes, "the peak is the final state");
    stream(r, next, 1);
    assertLockstep(r, next);
    assert.equal(r.pagedStats.divergences, 0);
  });

  test("geometry the manifest does not reuse is gone before its first POOL allocates", () => {
    const r = direct(), old = fixture({ cells: 16 }), next = fixture();
    old.layers = 2;
    r.manifest(old.manifest({ mapLevels: [1] }));
    const before = r.gpuBytes, mesh = r.paged.geometry.bytes;
    r.manifest(next.manifest());
    assertExactBytes(r, next);
    assert.ok(mesh > r.paged.geometry.bytes && r.gpuBytes > before);
    assert.equal(r.peakGpuBytes, r.gpuBytes, "the old mesh was never held beside the new pool");
    assert.equal(r.gpuBytes, glBytes(r.gl));

    // The same mesh survives a POOL with its buffers, but not a CLEAR_LAYER before it.
    const { geometry } = r.paged, again = fixture();
    r.manifest(again.manifest());
    assert.equal(r.paged.geometry, geometry);
    const cleared = fixture();
    r.manifest(encodeV4({ seq: takeSeq(), scene: cleared.scene(), commands: [[V4.CLEAR_LAYER],
      cleared.poolCommand(), ...cleared.windowCommands(), ...cleared.mapCommands(1)] }));
    assert.notEqual(r.paged.geometry, geometry);
    assertExactBytes(r, cleared);

    // A failure after the release still leaves nothing behind.
    r.gl.createTexture = () => null;
    assert.throws(() => r.manifest(old.manifest()), GpuAllocationError);
    assert.equal(r.takeResidencyLost(), true);
    assert.equal(r.gpuBytes, FIXED);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.cpuBytes, 0);
  });

  test("scenes that trade large and small meshes never hold both large ones", () => {
    const r = direct(), pools = fixture();
    const scenes = (cells) => cells.map((n, i) => {
      const f = fixture({ group: i, cells: n });
      // Both scenes resolve through group 0's windows only; the meshes are what is measured.
      if (i) for (const level of f.levels) level.window = -1;
      return { ...f.scene(), index: i };
    });
    const manifest = (cells, commands = []) => encodeV4({ seq: takeSeq(), flags: V4.FLAG_ROW_STREAMING | V4_FLAG_MOSAIC,
      scenes: scenes(cells), commands });
    r.manifest(manifest([1, 24], [pools.poolCommand(), ...pools.windowCommands()]));
    const before = r.gpuBytes;
    r.manifest(manifest([24, 1]));
    assert.equal(r.gpuBytes, before);
    assert.equal(r.peakGpuBytes, before);
    assert.equal(r.gpuBytes, glBytes(r.gl));
  });

  test("CLEAR_LAYER empties the pool and clear() and dispose() release its storage", () => {
    const r = direct(), gl = r.gl, f = fixture();
    r.manifest(f.manifest());
    stream(r, f, 1);
    r.manifest(encodeV4({seq: takeSeq(), commands: [[V4.CLEAR_LAYER]]}));
    assert.equal(r.pagedScenes.length, 0);
    assert.equal(r.pool.used, 0);
    assert.equal(r.gpuBytes, FIXED + f.poolBytes + f.tableBytes);
    assert.equal(r.pagedStats.divergences, 0);
    r.setScenes(null);
    r.layer("src", "b0", false);
    const g = fixture();
    r.manifest(g.manifest());
    assertExactBytes(r, g);
    r.clear();
    assert.equal(r.gpuBytes, FIXED);
    assert.equal(r.holdsResidency, false);
    r.manifest(fixture().manifest());
    r.dispose();
    assert.equal(r.gpuBytes, 0);
    assert.deepEqual(liveObjects(gl), [], "every texture, buffer, vertex array and framebuffer is deleted");
    assert.deepEqual(gl.violations, []);
  });

  test("a renderer without pagedNative refuses Manifest v4 before touching anything", () => {
    const gl = new MockWebGL2(), r = direct(gl, { pagedNative: false });
    assert.throws(() => r.manifest(fixture().manifest()), /not created with pagedNative/);
    assert.equal(r.takeResidencyLost(), false, "nothing changed: the ledger may roll the manifest back");
    assert.equal(r.gpuBytes, FIXED);
    assert.throws(() => new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h),
      { ...CAPS, pagedNative: false, pagedReason: "MAX_ARRAY_TEXTURE_LAYERS below 256" }, new GpuLedger(), { programs: false, pagedNative: true }),
    /pagedNative is unavailable: MAX_ARRAY_TEXTURE_LAYERS below 256/);
  });

  test("a failed pool allocation is a GpuAllocationError that leaves the renderer and its ledger empty", () => {
    const r = direct(), gl = r.gl, f = fixture();
    gl.createTexture = () => null;
    assert.throws(() => r.manifest(f.manifest()), GpuAllocationError);
    assert.equal(r.takeResidencyLost(), true);
    assert.equal(r.gpuBytes, FIXED);
    assert.equal(r.holdsResidency, false);
  });

  test("lookup() resolves a point like a fragment: finest arrived level, authoritative nodata, root fallback", () => {
    const r = direct(), f = fixture();
    r.manifest(f.manifest());
    const at = (x, y) => r.lookup(1000 + (x + 0.5) * 10, 2000 - (y + 0.5) * 10);
    assert.equal(at(5, 5), null, "nothing resident");
    stream(r, f, 1);
    assert.deepEqual(at(5, 5), { value: 10000 + 2 + 32 * 2, valid: true, ifd: 1, tx: 0, ty: 0, col: 2, row: 2 });
    r.upload(...f.strip(0, 0, 0, 0, 8));
    r.upload(...f.strip(0, 1, 0, 0, 8));
    assert.equal(at(5, 5).ifd, 0, "rows above the frontier come from the fine level");
    assert.equal(at(5, 5).value, value(5, 5));
    assert.equal(at(5, 9).ifd, 1, "rows below it from the root");
    stream(r, f, 0);
    assert.deepEqual(at(21, 37), { value: NaN, valid: false, ifd: 0, tx: 0, ty: 1, col: 21, row: 5 }, "nodata does not fall through to the overview");
    assert.deepEqual(at(63, 63), { value: value(63, 63), valid: true, ifd: 0, tx: 1, ty: 1, col: 31, row: 31 });
    assert.equal(r.lookup(1000 - 5, 2000 - 5), null, "outside the scene");
    f.levels[0].window = -1;
    r.manifest(f.update());
    assert.equal(at(5, 5).ifd, 1, "an unbound fine window cannot answer even if its slots still hold data");
    assert.equal(r.cpuBytes, r.paged.mesh.byteLength + r.paged.vertices.byteLength + r.paged.indices.byteLength,
      "no CPU copy of the texels is kept");
  });
});

describe("one draw per frame", () => {
  // The standalone renderer on the worker tests' mock: draw calls, instances and GL calls.
  const PAGED = { pagedNative: true };
  function standalone() {
    const g = gpu(), gl = g.gl;
    const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
    const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), caps, undefined, PAGED);
    r.layer("src", "b0", false);
    r.style(0, 20000, true, new Uint8Array(1024), false);
    return { g, r, caps };
  }

  test("the capability probe verifies the page-table and atlas addressing with production shader code", () => {
    const { caps } = standalone();
    assert.equal(caps.reason, null);
    assert.equal(caps.pagedNative, true);
    assert.equal(caps.maxArrayTextureLayers, 2048);
    // A driver that mis-addresses the array layer fails the paged probe only: the per-tile path stays usable.
    const broken = NativeRenderer.capabilities(gpu({ atlas: true }).gl, {}, new GpuLedger(), PAGED);
    assert.equal(broken.reason, null);
    assert.equal(broken.tested, true);
    assert.equal(broken.pagedNative, false);
    assert.match(broken.pagedReason, /TEXTURE_2D_ARRAY page lookup readback failed/);
    const noFallback = NativeRenderer.capabilities(gpu({ levelWalk: true }).gl, {}, new GpuLedger(), PAGED);
    assert.equal(noFallback.pagedNative, false);
    assert.match(noFallback.pagedReason, /TEXTURE_2D_ARRAY page lookup readback failed/);
    const few = NativeRenderer.capabilities(gpu({ layers: 128 }).gl, {}, new GpuLedger(), PAGED);
    assert.equal(few.pagedNative, false);
    assert.match(few.pagedReason, /MAX_ARRAY_TEXTURE_LAYERS below 256/);
  });

  test("a host that did not ask for the pool runs the probe it always ran", () => {
    const asked = gpu(), plain = gpu();
    NativeRenderer.capabilities(asked.gl, {}, new GpuLedger(), PAGED);
    const caps = NativeRenderer.capabilities(plain.gl, {}, new GpuLedger(), { pagedNative: false });
    assert.equal(caps.pagedNative, false);
    assert.equal(caps.pagedReason, null);
    assert.equal(plain.reads, 1, "one readback: the decode and LUT probe");
    assert.equal(plain.calls.texStorage3D ?? 0, 0);
    assert.ok(asked.reads > plain.reads && asked.glCalls > plain.glCalls);
    // Asking for the pool on capabilities probed without it is an error, not a silent per-tile path.
    assert.throws(() => new NativeRenderer(plain.gl, (f, w, h) => createTexture(plain.gl, f, w, h), caps, undefined, PAGED),
      /pagedNative is unavailable/);
  });

  // SwiftShader, ANGLE and FXC inline every call: a second call site of the sampler is a
  // second copy of it in the compiled fragment (measured: 915 ms against 178 ms to the first
  // SwiftShader frame). The centre, footprint and hillshade samples each loop over one site.
  test("the paged shaders hold one copy of each sampler", () => {
    const body = (source, signature) => {
      const start = source.indexOf(signature);
      assert.ok(start >= 0, signature);
      let depth = 0, i = source.indexOf("{", start);
      for (const open = i; i < source.length; i++) {
        if (source[i] === "{") depth++;
        else if (source[i] === "}" && --depth === 0) return source.slice(open, i + 1);
      }
      assert.fail("unterminated " + signature);
    };
    const calls = (text, name) => text.match(new RegExp("\\b" + name + "\\(", "g"))?.length ?? 0;
    assert.equal(calls(body(PAGED_SAMPLING_GLSL, "float footprintAt("), "bilinear"), 1);
    assert.equal(calls(body(PAGED_SAMPLING_GLSL, "vec2 bilinear("), "tap"), 1);
    assert.equal(calls(body(PAGED_SAMPLING_GLSL, "vec2 bilinear("), "entryFor"), 1);
    assert.equal(calls(body(PAGED_RGBA_SAMPLING_GLSL, "vec4 bilinear("), "texelFetch"), 1);
    assert.equal(calls(body(LAYER_PAGED_DATA_SHADER, "float relief("), "centerValue"), 1);
    assert.equal(calls(body(LAYER_PAGED_DATA_SHADER, "void main("), "sampleLevels"), 1);
    assert.equal(calls(body(PAGED_SAMPLING_GLSL, "int sampleLevels("), "footprintAt"), 1);
    assert.equal(calls(body(PAGED_RGBA_SAMPLING_GLSL, "int sampleLevels("), "footprintAt"), 1);
    assert.equal(calls(body(PAGED_RGBA_SAMPLING_GLSL, "vec3 footprintAt("), "bilinear"), 1);
  });

  test("the probe leaks no GL object or byte", () => {
    const g = gpu(), ledger = new GpuLedger();
    NativeRenderer.capabilities(g.gl, {}, ledger, PAGED);
    assert.equal(ledger.bytes, 0);
    assert.equal(g.bytes, 0);
    assert.equal(g.live.size, 0);
  });

  test("a four-tile, two-level view is one data-pass draw, whatever the tiles, levels and world copies", () => {
    const { g, r } = standalone(), f = fixture({ origin: [-320, 320] });
    const probed = g.segments;
    r.manifest(f.manifest());
    stream(r, f, 1);
    stream(r, f, 0, 8);
    r.commit(64, 64);
    const frame = (bounds) => {
      const before = { draws: g.draws, calls: g.glCalls, instances: g.instances };
      const out = r.draw(bounds, 64, 64, false);
      return { draws: g.draws - before.draws, calls: g.glCalls - before.calls, instances: g.instances - before.instances,
        frame: { ...out } };
    };
    const one = frame([-320, -320, 320, 320]);
    assert.deepEqual([one.draws, one.instances, one.frame.draws, one.frame.scenesDrawn], [1, 1, 1, 1]);
    // Zoomed out over three worlds: still one draw, one instance per copy.
    const wide = frame([-1.5 * WORLD, -0.5 * WORLD, 1.5 * WORLD, 0.5 * WORLD]);
    assert.deepEqual([wide.draws, wide.instances], [1, 3]);
    // A steady frame re-sends no scene or style uniform and uploads no page table.
    const steady = frame([-320, -320, 320, 320]);
    assert.equal(steady.draws, 1);
    assert.ok(steady.calls <= 25, `a steady single-view frame costs ${steady.calls} GL calls`);
    assert.equal(r.pagedStats.divergences, 0);
    // The texture objects: the pool, the page table and the LUT.
    assert.equal([...g.live].filter((o) => o.kind === "Texture").length, 3);
    assert.equal(g.segments - probed, r.pagedStats.stripSegments - r.pagedStats.segmentsSkipped, "one texSubImage3D per segment written");
    r.dispose();
    assert.equal(g.bytes, 0);
    assert.equal(g.live.size, 0, "dispose deletes every GL object");
  });

  test("an off-raster first view clears the frame and allocates its first pool only when data enters", () => {
    const g = gpu(), gl = g.gl;
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), CAPS, undefined, { pagedNative: true });
    r.layer("src", "b0");
    const empty = () => encodeV4({ seq: takeSeq(), commands: [] });
    r.manifest(empty());
    r.commit(64, 64);
    const bounds = [1000, 1360, 1640, 2000], draw = () => r.draw(bounds, 64, 64, false);
    assert.equal(r.pagedStats.pool, null);
    assert.equal(draw().draws, 0);
    assert.equal(r.lookup(1205, 1595), null);
    const f = fixture();
    r.manifest(f.manifest());
    stream(r, f, 0);
    assert.equal(draw().draws, 1);
    assert.equal(r.lookup(1205, 1595).value, value(20, 40));
    r.manifest(empty());
    assert.equal(draw().draws, 0);
    assert.equal(r.lookup(1205, 1595), null);
    r.dispose();
    assert.equal(g.live.size, 0);
  });

  test("the pan cache follows the pool: a strip, a page-table change or a new mesh re-shades, a steady pan does not", () => {
    const g = gpu(), gl = g.gl, caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), PAGED);
    const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), caps, undefined, { pagedNative: true, panCache: true });
    r.layer("src", "b0", false);
    r.style(0, 20000, true, new Uint8Array(1024), false);
    const f = fixture({ origin: [-320, 320] });
    r.manifest(f.manifest());
    stream(r, f, 1);
    r.upload(...f.strip(0, 0, 0, 0, 32));
    r.commit(64, 64);
    assert.ok(r.panCacheBytes > 0, "a settled paged view reserves the ring");
    assert.equal(r.draw([-320, -320, 320, 320], 64, 64, false).kind, "full");
    assert.equal(r.draw([-310, -320, 330, 320], 64, 64, false).kind, "pan", "a one-pixel pan shifts the ring");
    const presented = g.presents;
    const repeat = r.draw([-310, -320, 330, 320], 64, 64, false);
    assert.equal(repeat.kind, "pan");
    assert.equal(repeat.scenesDrawn, 0, "the cached pixels need no new scene shading");
    assert.equal(g.presents, presented + 1, "the ring still reaches the canvas");
    const signature = r.pan.signature;
    r.upload(...f.strip(0, 1, 0, 0, 32));
    assert.equal(r.pan.valid, false, "new texels invalidate the ring");
    assert.equal(r.draw([-310, -320, 330, 320], 64, 64, false).kind, "full");
    assert.notEqual(r.pan.signature, signature, "the signature carries the pool's version");
    r.manifest(f.update([[V4.UNMAP, 0, 0, 0, 0]]));
    assert.equal(r.pan.valid, false, "a page-table change invalidates the ring");
    r.dispose();
    assert.equal(g.live.size, 0);
  });
});

describe("MapLibre renderer", () => {
  const frame = (opacity = 1) => {
    const u64 = new Float64Array(16);
    u64[0] = u64[5] = 1 / 1000; u64[10] = u64[15] = 1;
    return { u64, u32: Float32Array.from(u64), center: [1320, 1680], x0: -Infinity, x1: Infinity, opacity,
      hillshade: { enabled: false, strength: 0, exaggeration: 1 }, light: [0, 0, 1], showMesh: false, maxCopies: 4 };
  };

  test("a paged view draws once under MapLibre's blend state and restores every binding it touched", () => {
    const gl = new MockWebGL2(), guard = new GLStateGuard(gl);
    const r = guard.run(() => new SharedTileRenderer(gl, CAPS, new GpuLedger(), { pagedNative: true }));
    const f = fixture(), manifest = f.manifest();
    assert.equal(SharedTileRenderer.wireBytes({ op: "manifest", bytes: manifest }), manifest.byteLength);
    assert.equal(SharedTileRenderer.cost({ op: "manifest", bytes: manifest }), manifest.byteLength + f.poolBytes + f.tableBytes,
      "a POOL-bearing manifest is charged the pool it allocates");
    const later = f.update([]);
    assert.equal(SharedTileRenderer.cost({ op: "manifest", bytes: later }), later.byteLength);
    const before = gl.state();
    guard.save();
    guard.prepareUploads();
    r.apply({ op: "layer", sources: "src", expr: "b0", rgba: false });
    r.apply({ op: "style", min: 0, max: 20000, bilinear: true, lut: new Uint8Array(1024), discrete: false });
    r.apply({ op: "manifest", bytes: manifest });
    for (const l of [1, 0]) for (const [tx, ty] of f.tiles(l)) {
      const [desc, values] = f.strip(l, tx, ty);
      r.apply({ op: "strip", desc, values });
    }
    assert.ok(r.flushPages() > 0);
    guard.prepareDraw();
    const stats = r.drawLayer(frame(0.5));
    assert.deepEqual(guard.restore(true), [], "no state leaked");
    assert.deepEqual(gl.state(), before);
    assert.deepEqual([stats.draws, stats.instances, stats.scenesDrawn], [1, 1, 1]);
    const draw = gl.draws.at(-1);
    assert.equal(draw.pool, r.pool.tex);
    assert.equal(draw.pageTable, r.pool.table);
    assert.equal(draw.uniforms.u_opacity, 0.5);
    assert.deepEqual([draw.uniforms.u_pool, draw.uniforms.u_lut, draw.uniforms.u_pt], [0, 1, 2]);
    assert.deepEqual(draw.uniforms.u_pool_geometry, [4, 1, f.sideLog2]);
    assert.equal(draw.uniforms.u_levels, 2);
    assert.deepEqual(gl.violations, []);
    assertLockstep(r, f);
    guard.run(() => r.dispose());
    assert.deepEqual(liveObjects(gl), []);
    assert.equal(gl.objects.filter((o) => gl.alive(o) && o.type === "Program").length, 0);
  });

  test("the guard tracks TEXTURE_2D_ARRAY bindings and unit 2", () => {
    const gl = new MockWebGL2(), guard = new GLStateGuard(gl);
    assert.deepEqual(guard.units, Array.from({length:15}, (_,i)=>i));
    const foreign = gl.createTexture(), table = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, foreign);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, table);
    guard.save();
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    assert.deepEqual(GLStateGuard.diff(gl, guard.saved), ["activeTexture", "textures[2]", "arrayTextures[0]"]);
    assert.deepEqual(guard.restore(true), []);
    assert.equal(gl.s.arrayTextures[0], foreign);
    assert.equal(gl.s.textures[2], table);
  });
});

test("scoped POOL words preserve native format and exact slot bytes", () => {
  for (const [tag, format, bytes] of [[0,"R32UI",4],[2,"R8UI",1],[3,"R16UI",2],[4,"R16I",2],[5,"R32F",4]]) {
    const f = fixture();
    const blob = f.manifest();
    const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
    dv.setUint32(32, (17 << 8) | 1, true);
    dv.setUint32(36, (tag << 16) | (1 << 8) | 4, true);
    const g = poolGeometry(readV4(blob, 0).commands[0]);
    assert.deepEqual([g.poolId, g.format, poolBytes(g)], [17, format, g.layers * 32 * 32 * bytes]);
  }
});

for (const rawCpuMirror of [undefined, false]) {
  test(`GPU mosaic shares a pool and binds per-scene UBOs (rawCpuMirror=${rawCpuMirror ?? "default"})`,
    () => checkSharedBandPool(rawCpuMirror));
}

function checkSharedBandPool(rawCpuMirror) {
  const gl = new MockWebGL2();
  const uboUploads = [], uboBinds = [];
  gl.UNIFORM_BUFFER ??= 0x8a11;
  gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT ??= 0x8a34;
  gl.MAX_UNIFORM_BUFFER_BINDINGS ??= 0x8a2f;
  gl.getUniformBlockIndex ??= () => 0;
  gl.uniformBlockBinding ??= () => {};
  gl.uniform3ui ??= () => {};
  gl.uniform3iv ??= () => {};
  const origGetParam = gl.getParameter.bind(gl);
  gl.getParameter = (p) => p === gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT ? 256 : p === gl.MAX_UNIFORM_BUFFER_BINDINGS ? 16 : origGetParam(p);
  const origSubData = gl.bufferSubData?.bind(gl);
  gl.bufferSubData = (target, offset, data, srcOffset = 0, length = data.length - srcOffset) => {
    if (target === gl.UNIFORM_BUFFER) {
      uboUploads.push([offset, Array.from(data.subarray(srcOffset, srcOffset + length))]);
      return;
    }
    return origSubData?.(target, offset, data, srcOffset, length);
  };
  const origBindRange = gl.bindBufferRange?.bind(gl);
  gl.bindBufferRange = (target, index, buffer, offset, size) => {
    if (target === gl.UNIFORM_BUFFER) uboBinds.push(offset);
    return origBindRange?.(target, index, buffer, offset, size);
  };
  const r = direct(gl, { rawCpuMirror });
  const f0 = new PagedFixture({
    levels: [{ ifd: 0, dims: [16, 16], tile: [16, 16], value: () => 10 }],
    pageLog2: 4, atlasLog2: 1, origin: [0, 0], res: 10, group: 0,
  });
  const f1 = new PagedFixture({
    levels: [{ ifd: 1, dims: [16, 16], tile: [16, 16], value: () => 20 }],
    pageLog2: 4, atlasLog2: 1, origin: [200, 0], res: 10, group: 1,
  });
  const s0 = { ...f0.scene(), index: 0, group: 0 };
  const s1 = { ...f1.scene(), index: 1, group: 1 };
  s1.levels[0].window = 1;

  // Encode a per-scene GPU layer section with shared poolId=1 (R16UI, dtype=2) and distinct UBO words.
  const f32Bits = x => new Uint32Array(Float32Array.of(x).buffer)[0];
  function encodeSceneLayer(ifd, win, scale, addOffset) {
    // 1 BAND instruction (op=0, dst=0) reading input 0 with per-scene (scale, addOffset) params.
    const segWords = Uint32Array.of(
      1, 0, 1, (1 << 8) | 1, // header: count=1, outputs=reg0, channels=1, numInputs=1, numRegs=1
      0, 0, 0, 0,            // code: 1x BAND(dst=0) + 3 padding words
      0, f32Bits(scale), f32Bits(addOffset), 0, // params: inputIdx=0, scale, addOffset + 1 pad
    );
    const words = [];
    words.push(1, 1); // inputCount=1, segmentCount=1
    // binding: poolId=1, source=0, band=0, dtype=2 (U16), flags=0, nodata(2 words), scale, addOffset, levels=1, (ifd, win)
    words.push(1, 0, 0, 2, 0, 0, 0, f32Bits(scale), f32Bits(addOffset), 1, ifd, win);
    // segment: count=12, channels=1, segWords..., output interval (lo, hi, flags)
    words.push(segWords.length, 1, ...segWords, f32Bits(0), f32Bits(100), 2);
    return Uint32Array.from(words);
  }
  const l0 = encodeSceneLayer(0, 0, 1.5, 10.0);
  const l1 = encodeSceneLayer(1, 1, 2.5, -5.0);
  const layerSection = Uint32Array.from([0, l0.length, ...l0, 1, l1.length, ...l1]);

  // Build mosaic Manifest v4 with V4_FLAG_MOSAIC (1) | V4_FLAG_ROW_STREAMING (4) | V4_FLAG_GPU_EXPR (16).
  const poolId = 1;
  const commands = [
    [(poolId << 8) | V4.POOL, 4 | (1 << 8) | (3 << 16), 1, 1 | (1 << 16), 1], // R16UI poolId=1
    [(poolId << 8) | V4.WIN, 0 | (0 << 16), 0, 0, 0],
    [(poolId << 8) | V4.WIN, 1 | (1 << 16), 0, 0, 0],
    [(poolId << 8) | V4.MAP, 0, 0, 0, 0],
    [(poolId << 8) | V4.MAP, 1, 0, 0, 1],
  ];
  const base = encodeV4({ seq: takeSeq(), flags: 1 | 4 | 16, commands, scenes: [s0, s1] });
  const cmdEnd = 32 + 20 * commands.length;
  const blob = new Uint8Array(base.byteLength + layerSection.byteLength);
  blob.set(base.subarray(0, cmdEnd), 0);
  blob.set(new Uint8Array(layerSection.buffer), cmdEnd);
  blob.set(base.subarray(cmdEnd), cmdEnd + layerSection.byteLength);
  new DataView(blob.buffer).setUint32(28, layerSection.length, true);

  r.manifest(blob);
  const bandPool = r.pools.get(1);
  assert.ok(bandPool, "shared band pool created");
  assert.ok(bandPool.sceneLevels.get(0)?.has(0), "scene 0 IFD preserved in shared pool");
  assert.ok(bandPool.sceneLevels.get(0)?.has(1), "scene 1 IFD preserved in shared pool");
  assert.equal(r.rawPass.tiers.size, 1, "identical scene signatures share one tier-1 shader");

  const meshBytes = r.cpuBytes;
  // Upload a U16 strip for each scene's IFD into the shared pool.
  assert.equal(r.upload(Uint32Array.from([1, 0, 0, 0, 0, 0, 16, 16, 16, 2, 1]), new Uint16Array(256).fill(10)), true);
  assert.equal(r.upload(Uint32Array.from([1, 0, 1, 0, 0, 0, 16, 16, 16, 2, 1]), new Uint16Array(256).fill(20)), true);

  const expected = rawCpuMirror === false ? 0 : 2 * 256 * 2;
  assert.equal(bandPool.sampleBytes, expected);
  assert.equal(r.cpuBytes - meshBytes, expected);
  assert.equal(bandPool.rawWord(1, 0, 0, 0), expected ? 20 : null);
  assert.ok(bandPool.locate(1, 0, 0, 0));
  uboUploads.length = 0;
  uboBinds.length = 0;
  r.draw([-50, -200, 400, 50], 64, 64, false);
  assert.equal(r.frame.scenesDrawn, 2, "both mosaic scenes drew");
  assert.equal(r.rawPass.tiers.size, 1, "no extra tier-1 link during draw");
  // Scene 0 was already loaded in the ring from install(); drawing scene 1 must upload scene 1's UBO words and bind a rotated offset.
  assert.equal(uboUploads.length, 1, "scene 1 uploaded its distinct UBO parameters");
  assert.equal(uboUploads[0][1][9], f32Bits(2.5), "scene 1 scale uploaded");
  assert.equal(uboUploads[0][1][10], f32Bits(-5.0), "scene 1 addOffset uploaded");
  assert.notEqual(uboBinds[0], uboBinds.at(-1), "scene 0 and scene 1 bound distinct UBO ring offsets");
  r.dispose();
  assert.equal(r.cpuBytes, 0);
}

test("PagePool.read, PagePool.readRect and NativeRenderer.lookup return null on lost WebGL2 context", () => {
  const gl = new MockWebGL2();
  const r = direct(gl);
  const f = fixture();
  r.manifest(f.manifest());
  stream(r, f, 1);
  r.beginViewportComposite([0, 0, 100, 100], 4, 4); // a lost context now refuses allocations (#269)
  gl.isContextLost = () => true;
  assert.equal(r.pool.read(1, 0, 0), null);
  assert.equal(r.pool.readRect(0, 1, 0, 0, 4, 4), null);
  assert.equal(r.lookup(50, 50), null);
  gl.isContextLost = () => false;
  r.dispose();
});

test("bitmap upload uses mapped RGBA layers, commits atomically and releases GL staging", () => {
  const gl = new MockWebGL2(), r = direct(gl), f = fixture({ rgba: true });
  r.layer("src", "RGB", true);
  r.manifest(f.manifest());
  const before = liveObjects(gl), bytes = r.gpuBytes;
  const desc = [1, 0, 0, 0, 0, 0, 32, 32, 32, 0, 0];
  const bitmap = { width: 48, height: 48 };
  // Unavailable GL API asks for a byte fallback without advancing.
  assert.equal(r.uploadBitmap(desc, bitmap), UPLOAD_STATUS.FALLBACK);
  const pixels = new Uint8Array(bitmap.width * bitmap.height * 4).map((_, i) => i * 7 + (i >> 7));
  gl.texImage2D = (target, level, internal, format, type, source) => {
    assert.equal(source, bitmap);
    for (const [param, val] of [[gl.UNPACK_FLIP_Y_WEBGL, false], [gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false],
      [gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE]]) assert.equal(gl.getParameter(param), val);
  };
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  const priorColor = gl.getParameter(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL);
  let error = gl.NO_ERROR, copies = 0, fail = true;
  gl.getError = () => { const e = error; error = gl.NO_ERROR; return e; };
  gl.copyTexSubImage3D = (target, level, x, y, z, sx, sy, w, h) => {
    copies++;
    if (fail && copies === 2) error = 0x0502;
    const tex = r.pool.tex;
    assert.equal(target, gl.TEXTURE_2D_ARRAY);
    assert.deepEqual([w, h], [16, 16]);
    for (let dy = 0; dy < h; dy++) {
      tex.image.set(pixels.subarray(((sy + dy) * bitmap.width + sx) * 4, ((sy + dy) * bitmap.width + sx + w) * 4),
        ((z * tex.h + y + dy) * tex.w + x) * 4);
    }
  };
  assert.equal(r.uploadBitmap(desc, bitmap), UPLOAD_STATUS.FALLBACK);
  assert.equal(r.pool.tileRows(0, 0, 0, 32, 32, 0), 0);
  assert.deepEqual(liveObjects(gl), before);
  fail = false;
  error = 0x0502; // Left by another caller before staging.
  assert.equal(r.uploadBitmap(desc, bitmap), UPLOAD_STATUS.WRITTEN);
  assert.equal(r.uploadBitmap(desc, bitmap), UPLOAD_STATUS.SKIPPED, "replaying a completed bitmap tile returns SKIPPED");
  assert.equal(r.pool.tileRows(0, 0, 0, 32, 32, 0), 32);
  for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
    const [sx, sy, layer] = r.pool.locate(0, x, y);
    const off = ((layer * r.pool.tex.h + sy) * r.pool.tex.w + sx) * 4;
    assert.deepEqual([...r.pool.tex.image.subarray(off, off + 4)], [...pixels.subarray((y*bitmap.width+x)*4, (y*bitmap.width+x+1)*4)]);
  }
  assert.equal(gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL), true);
  assert.equal(gl.getParameter(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL), true);
  assert.equal(gl.getParameter(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL), priorColor);
  assert.equal(copies, 8);
  assert.equal(r.gpuBytes, bytes + bitmap.width * bitmap.height * 4);
  const scratch = [r.pool._bitmapTex, r.pool._bitmapFbo];
  assert.ok(scratch.every(Boolean));
  let reusedStorage = 0;
  gl.texSubImage2D = (_target, _level, _x, _y, _format, _type, source) => {
    assert.equal(source, bitmap);
    reusedStorage++;
  };
  const adjacent = [...desc];
  adjacent[3] = 1;
  assert.equal(r.uploadBitmap(adjacent, bitmap), UPLOAD_STATUS.WRITTEN);
  assert.equal(reusedStorage, 1);
  assert.equal(r.pool._bitmapTex, scratch[0]);
  assert.equal(r.pool._bitmapFbo, scratch[1]);
  r.dispose();
  assert.deepEqual(liveObjects(gl), []);
});

test("lost WebGL context never commits an unwritten bitmap tile", () => {
  const gl = new MockWebGL2(), r = direct(gl), f = fixture({ rgba: true });
  r.layer("src", "RGB", true);
  r.manifest(f.manifest());
  const desc = [1, 0, 0, 0, 0, 0, 32, 32, 32, 0, 0];
  const bitmap = { width: 48, height: 48 };
  const CONTEXT_LOST_WEBGL = 0x9242;
  let error = CONTEXT_LOST_WEBGL;
  gl.getError = () => { const e = error; error = gl.NO_ERROR; return e; };
  gl.texImage2D = () => {};
  gl.copyTexSubImage3D = () => {};

  let commits = 0;
  const workerUpload = () => {
    const status = r.uploadBitmap(desc, bitmap);
    if ((status !== UPLOAD_STATUS.WRITTEN && status !== UPLOAD_STATUS.SKIPPED) || gl.isContextLost?.()) return false;
    commits++;
    return true;
  };

  // Case 1: context is already lost before uploadBitmap starts.
  gl.lost = true;
  assert.equal(r.uploadBitmap(desc, bitmap), UPLOAD_STATUS.CONTEXT_LOST);
  assert.equal(workerUpload(), false);
  assert.equal(commits, 0);
  assert.equal(r.pool.tileRows(0, 0, 0, 32, 32, 0), 0);
  assert.equal(r.pool.prefix.size, 0);

  // Case 2: context is lost mid-upload after getError() drained and before commit.
  gl.lost = false;
  error = gl.NO_ERROR;
  gl.copyTexSubImage3D = () => { gl.lost = true; };
  assert.equal(r.uploadBitmap(desc, bitmap), UPLOAD_STATUS.CONTEXT_LOST);
  gl.lost = false;
  assert.equal(workerUpload(), false);
  assert.equal(commits, 0);
  assert.equal(r.pool.tileRows(0, 0, 0, 32, 32, 0), 0);
  assert.equal(r.pool.prefix.size, 0);

  // Worker's externalDecode commits only on WRITTEN or SKIPPED and guards lost context.
  const workerSrc = readFileSync(new URL("../host/worker.js", import.meta.url), "utf8");
  assert.match(workerSrc, /const status = native\.uploadBitmap\(desc, bitmap\);\s*if \(\(status !== UPLOAD_STATUS\.WRITTEN && status !== UPLOAD_STATUS\.SKIPPED\) \|\| gl\?\.isContextLost\?\.\(\)\) return false;\s*if \(!abi\.bitmapTile\(run\.qid, rec, true\)\)/);
  r.dispose();
});

test("bitmap staging notifies fixedChanged on grow, shrink, and release; PBO is saved and restored", () => {
  const gl = new MockWebGL2(), r = direct(gl), f = fixture({ rgba: true });
  r.layer("src", "RGB", true);
  r.manifest(f.manifest());
  let fixedCalls = 0;
  r.fixedChanged = () => { fixedCalls++; };
  const pbo = gl.createBuffer();
  gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, pbo);

  // Client-array upload saves, unbinds, and restores PIXEL_UNPACK_BUFFER.
  assert.equal(r.upload(...f.strip(1, 0, 0, 0, 32)), true);
  assert.equal(gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING), pbo);
  assert.deepEqual(gl.violations, []);

  // Bitmap upload saves, unbinds, and restores PIXEL_UNPACK_BUFFER and fires fixedChanged on staging grow/shrink/release.
  gl.texImage2D = () => { assert.equal(gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING), null); };
  gl.texSubImage2D = () => { assert.equal(gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING), null); };
  gl.copyTexSubImage3D = () => {};
  const desc0 = [1, 0, 0, 0, 0, 0, 32, 32, 32, 0, 0];
  assert.equal(r.uploadBitmap(desc0, { width: 48, height: 48 }), UPLOAD_STATUS.WRITTEN);
  assert.equal(gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING), pbo);
  assert.equal(fixedCalls, 1, "grow staging fires fixedChanged");
  const desc1 = [1, 0, 0, 1, 0, 0, 32, 32, 32, 0, 0];
  assert.equal(r.uploadBitmap(desc1, { width: 48, height: 48 }), UPLOAD_STATUS.WRITTEN);
  assert.equal(fixedCalls, 1, "unchanged staging size does not fire fixedChanged");
  const desc2 = [1, 0, 0, 0, 1, 0, 32, 32, 32, 0, 0];
  assert.equal(r.uploadBitmap(desc2, { width: 32, height: 48 }), UPLOAD_STATUS.WRITTEN);
  assert.equal(fixedCalls, 2, "shrink staging fires fixedChanged");
  r.pool.releaseBitmap();
  assert.equal(fixedCalls, 3, "releaseBitmap fires fixedChanged");
  r.pool.releaseBitmap();
  assert.equal(fixedCalls, 3, "redundant releaseBitmap does not fire fixedChanged");
  assert.deepEqual(gl.violations, []);
  gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
  gl.deleteBuffer(pbo);
  r.dispose();
});

test("Stack (duplicate group) -> Non-Stack transition releases extra SceneGeometry with zero GL or ledger leaks", () => {
  const gl = new MockWebGL2(), r = direct(gl), f = fixture();
  const s0 = { ...f.scene(), index: 0, group: 0 };
  const s1 = { ...f.scene(), index: 1, group: 0 };
  // Build a valid Stack manifest (V4_FLAG_MOSAIC | V4_FLAG_STACK) with 8-byte stack header [op=1, q=0].
  const commands = [f.poolCommand(), ...f.windowCommands(), ...f.mapCommands(1)];
  const base = encodeV4({
    seq: takeSeq(),
    flags: V4.FLAG_ROW_STREAMING | V4_FLAG_MOSAIC | V4_FLAG_STACK,
    commands,
    scenes: [s0, s1],
  });
  const headerAndCmds = 32 + 20 * commands.length;
  const stackManifest = new Uint8Array(base.length + 8);
  stackManifest.set(base.subarray(0, headerAndCmds), 0);
  new DataView(stackManifest.buffer).setUint32(headerAndCmds, 1, true); // op = Min
  new DataView(stackManifest.buffer).setFloat32(headerAndCmds + 4, 0, true); // q = 0
  stackManifest.set(base.subarray(headerAndCmds), headerAndCmds + 8);

  r.manifest(stackManifest);
  assert.equal(r.pagedScenes.length, 2);
  const meshBytes = sceneGeometryBytes(s0.vertices.length / 6, s0.indices.length);
  const singleCpuBytes = r.pagedScenes[0].mesh.byteLength + r.pagedScenes[0].vertices.byteLength + r.pagedScenes[0].indices.byteLength;
  assert.equal(r.bytes, f.poolBytes + f.tableBytes + 2 * meshBytes);
  assert.equal(r.cpuBytes, 2 * singleCpuBytes);
  assert.equal(r.gpuBytes, glBytes(gl));

  // Transition from Stack (two scenes sharing group 0) to Non-Stack (one scene at group 0).
  const nonStack = encodeV4({
    seq: takeSeq(),
    flags: V4.FLAG_ROW_STREAMING,
    commands: [],
    scene: { ...f.scene(), index: 0, group: 0 },
  });
  r.manifest(nonStack);
  assert.equal(r.pagedScenes.length, 1);
  assert.equal(r.bytes, f.poolBytes + f.tableBytes + meshBytes, "extra SceneGeometry GPU bytes released");
  assert.equal(r.cpuBytes, singleCpuBytes, "extra SceneGeometry CPU bytes released");
  assert.equal(r.gpuBytes, glBytes(gl), "ledger matches live GL bytes with zero leak");
  assert.equal(liveObjects(gl).filter(o => o.type === "VertexArray").length, 1, "only one VAO remains live");

  // Non-stack duplicate group must still throw.
  const dupNonStack = encodeV4({
    seq: takeSeq(),
    flags: V4.FLAG_ROW_STREAMING | V4_FLAG_MOSAIC,
    commands: [],
    scenes: [s0, s1],
  });
  assert.throws(() => r.manifest(dupNonStack), /Duplicate scene binding/);
  r.dispose();
  assert.deepEqual(liveObjects(gl), [], "zero GL objects leaked after dispose");
});

test("PagePool.upload unconditionally saves and restores UNPACK_ALIGNMENT (e.g. 8) on 4-byte pools", () => {
  const gl = new MockWebGL2(), r = direct(gl), f = fixture();
  r.manifest(f.manifest());
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 8);
  assert.equal(r.upload(...f.strip(1, 0, 0, 0, 32)), true);
  assert.equal(gl.getParameter(gl.UNPACK_ALIGNMENT), 8, "UNPACK_ALIGNMENT restored after upload");
  assert.deepEqual(gl.violations, []);
  r.dispose();
});

test("paged and raw-band lookup return null when GL context is lost", () => {
  const gl = new MockWebGL2(), r = direct(gl), f = fixture();
  r.manifest(f.manifest());
  stream(r, f, 0);
  const x = 1000 + 10.5 * 10, y = 2000 - 12.5 * 10;

  let lost = false;
  gl.isContextLost = () => lost;

  // Legacy scalar pool path.
  const scalarHit = r.lookup(x, y);
  assert.equal(scalarHit?.valid, true);
  lost = true;
  assert.equal(r.lookup(x, y), null, "scalar lookup must return null on lost GL context");
  lost = false;
  assert.equal(r.lookup(x, y)?.valid, true);

  // Raw-band GPU layer path (uses CPU mirrors in PagePool.rawWord).
  const savedPools = r.pools;
  r.gpuLayer = { kind: "scalar" };
  r.pools = new Map([[0, { rawWord: () => 42 }]]);
  r.pagedScenes[0].rawLayer = { bindings: [{ poolId: 0, windows: [{ ifd: 0 }, { ifd: 1 }] }] };
  r.evalLane = () => Uint32Array.of(encodeR32ui(123));

  const rawHit = r.lookup(x, y);
  assert.equal(rawHit?.valid, true);
  assert.equal(rawHit?.value, 123);
  lost = true;
  assert.equal(r.lookup(x, y), null, "raw-band lookup must return null on lost GL context");
  lost = false;
  assert.equal(r.lookup(x, y)?.valid, true);

  r.gpuLayer = null;
  r.pools = savedPools;
  r.dispose();
});

describe("renderer installation availability", () => {
  const fullRenderer = (options = {}, fault = {}) => {
    const g = gpu(fault), gl = g.gl;
    const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
    const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), caps, new GpuLedger(),
      { pagedNative: true, ...options });
    r.layer("src", "b0", false);
    r.style(0, 20000, true, new Uint8Array(1024), false);
    return { g, gl, r, fault };
  };

  test("empty -> installing (mid-manifestSteps yield) -> installed gates draw, lookup and uploads", () => {
    const { g, r } = fullRenderer();
    const f = fixture({ origin: [-320, 320] });
    const bounds = [-320, -320, 320, 320];
    const [sampleDesc, sampleValues] = f.strip(1, 0, 0, 0, 32);

    // 1. empty state
    assert.equal(r.availability, RENDERER_STATE.EMPTY);
    assert.equal(r.installing, false);
    assert.equal(r.installed, false);
    assert.equal(r.pagedView, false);
    assert.equal(r.drawsPaged, false);
    assert.equal(r.drawsData, false);
    assert.equal(r.lookup(0, 0), null);
    assert.equal(r.readAnalytics([0, 1, 0, 0], 0, 4, 4), null);
    assert.deepEqual(r.frameLabels(), []);
    assert.equal(r.draw(bounds, 64, 64, false).draws, 0);
    assert.throws(() => r.upload(sampleDesc, sampleValues), /installed manifest/);
    assert.equal(r.uploadBitmap([1, 0, 0, 0, 0, 0, 32, 32, 32, 0, 0], { width: 32, height: 32 }), UPLOAD_STATUS.FALLBACK);

    // 2. installing state across manifestSteps() yield
    const firstManifest = f.manifest();
    const steps = r.manifestSteps(firstManifest);
    const first = steps.next();
    assert.equal(first.done, false, "POOL command yields mid-install");
    assert.equal(r.availability, RENDERER_STATE.INSTALLING);
    assert.equal(r.installing, true);
    assert.equal(r.installed, false);
    assert.equal(r.pagedView, false);
    assert.equal(r.drawsPaged, false);
    assert.equal(r.drawsData, false);
    assert.equal(r.lookup(0, 0), null);
    assert.equal(r.readAnalytics([0, 1, 0, 0], 0, 4, 4), null);
    assert.deepEqual(r.frameLabels(), []);
    assert.equal(r.flushPages(), 0);
    const callsBeforeDraw = g.glCalls;
    const midDraw = r.draw(bounds, 64, 64, false);
    assert.equal(midDraw.kind, RENDERER_STATE.INSTALLING);
    assert.equal(midDraw.draws, 0);
    assert.equal(midDraw.scenesDrawn, 0);
    assert.equal(g.glCalls, callsBeforeDraw, "draw() during installing touches no GL state");
    assert.throws(() => r.upload(sampleDesc, sampleValues), /installed manifest/);
    assert.throws(() => r.manifestSteps(f.manifest()).next(), /already in progress/);
    assert.throws(() => r.beginViewportComposite(bounds, 4, 4), /during manifest installation/);

    // 3. finish install -> installed
    for (const _ of steps) { /* drain remaining steps */ }
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.installing, false);
    assert.equal(r.installed, true);
    assert.equal(r.pagedView, true);
    assert.equal(r.drawsPaged, true);
    assert.equal(r.drawsData, true);
    stream(r, f, 1);
    assert.equal(r.lookup(-320 + 55, 320 - 55)?.valid, true);
    const drawn = r.draw(bounds, 64, 64, false);
    assert.equal(drawn.draws, 1);
    assert.equal(drawn.scenesDrawn, 1);

    // 4. pre-mutation validation error (stale seq) preserves installed state without residencyLost
    assert.throws(() => r.manifest(firstManifest), ManifestSequenceError);
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.takeResidencyLost(), false);
    assert.equal(r.drawsPaged, true);

    // 5. second manifestSteps() hides prior installed state while installing
    const f2 = fixture({ origin: [-320, 320] });
    const steps2 = r.manifestSteps(f2.manifest());
    assert.equal(steps2.next().done, false);
    assert.equal(r.availability, RENDERER_STATE.INSTALLING);
    assert.equal(r.pagedView, false);
    assert.equal(r.drawsPaged, false);
    assert.equal(r.lookup(-320 + 55, 320 - 55), null);
    assert.equal(r.draw(bounds, 64, 64, false).kind, RENDERER_STATE.INSTALLING);
    for (const _ of steps2) { /* finish */ }
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.drawsPaged, true);

    r.dispose();
  });

  test("mid-install abort and command-time failure transition to residencyLost and recover cleanly", () => {
    const r = direct(), gl = r.gl, f = fixture();
    const steps = r.manifestSteps(f.manifest());
    assert.equal(steps.next().done, false);
    assert.equal(r.availability, RENDERER_STATE.INSTALLING);
    // Abort the generator mid-install without exhausting it.
    steps.return();
    assert.equal(r.availability, RENDERER_STATE.RESIDENCY_LOST);
    assert.equal(r.residencyLost, true);
    assert.equal(r.installing, false);
    assert.equal(r.drawsPaged, false);
    assert.equal(r.drawsData, false);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.gpuBytes, FIXED);
    assert.equal(r.lookup(1055, 1945), null);
    assert.equal(r.takeResidencyLost(), true);
    assert.equal(r.availability, RENDERER_STATE.EMPTY);
    assert.equal(r.takeResidencyLost(), false);

    // Command-time OOM transitions to residencyLost; next clean install recovers even without takeResidencyLost().
    const origCreate = gl.createTexture.bind(gl);
    gl.createTexture = () => null;
    assert.throws(() => r.manifest(fixture().manifest()), GpuAllocationError);
    gl.createTexture = origCreate;
    assert.equal(r.availability, RENDERER_STATE.RESIDENCY_LOST);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.drawsPaged, false);

    const clean = fixture();
    r.manifest(clean.manifest());
    stream(r, clean, 1);
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.drawsPaged, true);
    assert.equal(r.lookup(1055, 1945)?.valid, true);
    r.dispose();
  });

  test("context loss during installing or installed transitions to residencyLost and recovers on clean install", () => {
    const { fault, r } = fullRenderer();
    const f = fixture({ origin: [-320, 320] });
    const bounds = [-320, -320, 320, 320];

    // Context lost mid-install between yields.
    const steps = r.manifestSteps(f.manifest());
    assert.equal(steps.next().done, false);
    assert.equal(r.availability, RENDERER_STATE.INSTALLING);
    fault.lost = true;
    assert.throws(() => steps.next(), /context lost/);
    assert.equal(r.availability, RENDERER_STATE.RESIDENCY_LOST);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.drawsPaged, false);
    assert.equal(r.lookup(0, 0), null);

    // Recover on next clean install once context is restored.
    fault.lost = false;
    const f2 = fixture({ origin: [-320, 320] });
    r.manifest(f2.manifest());
    stream(r, f2, 1);
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.lookup(-320 + 55, 320 - 55)?.valid, true);

    // Context lost while installed: draw() reports lost and transitions to residencyLost.
    fault.lost = true;
    const lostFrame = r.draw(bounds, 64, 64, false);
    assert.equal(lostFrame.kind, "lost");
    assert.equal(lostFrame.miss, "contextLost");
    assert.equal(r.availability, RENDERER_STATE.RESIDENCY_LOST);
    assert.equal(r.drawsPaged, false);
    assert.equal(r.drawsData, false);
    assert.equal(r.lookup(-320 + 55, 320 - 55), null);

    // Even after fault clears, renderer stays residencyLost until clean install.
    fault.lost = false;
    assert.equal(r.availability, RENDERER_STATE.RESIDENCY_LOST);
    assert.equal(r.lookup(-320 + 55, 320 - 55), null);
    assert.equal(r.draw(bounds, 64, 64, false).draws, 0);
    assert.equal(r.takeResidencyLost(), true);
    assert.equal(r.availability, RENDERER_STATE.EMPTY);

    const f3 = fixture({ origin: [-320, 320] });
    r.manifest(f3.manifest());
    stream(r, f3, 1);
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.draw(bounds, 64, 64, false).draws, 1);
    r.dispose();
  });

  test("beginViewportComposite transitions cleanly without autonomously releasing paged residency", () => {
    const r = direct(), gl = r.gl, f = fixture();
    r.manifest(f.manifest());
    stream(r, f, 1);
    const pagedBytes = r.bytes;
    const gpuBefore = r.gpuBytes;
    const poolCountBefore = r.pools.size;

    // Transition to viewport composite without clear(): must preserve paged pools for Rust ledger sync.
    r.beginViewportComposite([0, 0, 100, 100], 4, 4);
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.pools.size, poolCountBefore, "paged pools stay intact to preserve Rust ledger accounting");
    assert.equal(r.bytes, pagedBytes, "paged tile byte accounting is unchanged");
    assert.equal(r.gpuBytes, gpuBefore + 4 * 4 * 4, "composite bytes added on top of intact paged bytes");
    assert.equal(r.gpuBytes, glBytes(gl), "ledger matches live GL bytes");
    assert.equal(r.drawsData, true);
    assert.equal(r.drawsPaged, false, "active viewport composite supersedes paged draw");
    assert.equal(r.holdsResidency, true);

    r.uploadCompositePatch([0, 0, 4, 4], new Uint32Array(16).fill(encodeR32ui(42)));
    assert.equal(r.lookup(25, 75)?.valid, true);

    // Explicit clear() releases both composite and paged residency back to empty.
    r.clear();
    assert.equal(r.availability, RENDERER_STATE.EMPTY);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.gpuBytes, FIXED);

    // Failed beginViewportComposite (over budget) from empty stays empty.
    r.byteCap = FIXED + 8;
    assert.throws(() => r.beginViewportComposite([0, 0, 10, 10], 4, 4), /exceeds GPU budget/);
    assert.equal(r.availability, RENDERER_STATE.EMPTY);
    assert.equal(r.drawsData, false);
    r.dispose();
  });

  test("dispose() is idempotent and gates all subsequent operations", () => {
    const { g, r } = fullRenderer();
    const f = fixture({ origin: [-320, 320] });
    const bounds = [-320, -320, 320, 320];
    r.manifest(f.manifest());
    stream(r, f, 1);
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);

    r.dispose();
    assert.equal(r.availability, RENDERER_STATE.DISPOSED);
    assert.equal(r.disposed, true);
    assert.equal(r.installed, false);
    assert.equal(r.drawsPaged, false);
    assert.equal(r.drawsData, false);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.gpuBytes, 0);
    assert.equal(g.live.size, 0);

    // Idempotent second dispose()
    const callsAfterDispose = g.glCalls;
    r.dispose();
    assert.equal(r.availability, RENDERER_STATE.DISPOSED);
    assert.equal(r.gpuBytes, 0);
    assert.equal(g.glCalls, callsAfterDispose);

    // Subsequent operations safely refuse or no-op without touching GL
    assert.throws(() => r.manifest(fixture().manifest()), /disposed/);
    assert.throws(() => r.manifestSteps(fixture().manifest()).next(), /disposed/);
    assert.throws(() => r.beginViewportComposite(bounds, 4, 4), /disposed/);
    assert.throws(() => r.uploadCompositePatch([0, 0, 2, 2], new Uint32Array(4)), /disposed/);
    assert.throws(() => r.upload(...f.strip(1, 0, 0, 0, 32)), /disposed/);
    assert.equal(r.uploadBitmap([1, 0, 0, 0, 0, 0, 32, 32, 32, 0, 0], { width: 32, height: 32 }), UPLOAD_STATUS.FALLBACK);
    assert.equal(r.lookup(0, 0), null);
    assert.equal(r.readAnalytics([0, 1, 0, 0], 0, 4, 4), null);
    assert.deepEqual(r.frameLabels(), []);
    assert.equal(r.flushPages(), 0);
    const postDraw = r.draw(bounds, 64, 64, false);
    assert.equal(postDraw.kind, RENDERER_STATE.DISPOSED);
    assert.equal(postDraw.draws, 0);
    assert.equal(postDraw.scenesDrawn, 0);
    r.clear();
    r.commit(64, 64);
    r.layer("other", "b1", true);
    r.style(0, 1, false, new Uint8Array(1024), false);
    r.setScenes(["a"]);
    assert.equal(r.takeResidencyLost(), false);
    assert.equal(r.availability, RENDERER_STATE.DISPOSED);
    assert.equal(g.glCalls, callsAfterDispose, "no GL calls after dispose()");

    // dispose() while paused mid-manifestSteps() keeps disposed terminal state
    const r2 = direct();
    const steps = r2.manifestSteps(fixture().manifest());
    assert.equal(steps.next().done, false);
    assert.equal(r2.availability, RENDERER_STATE.INSTALLING);
    r2.dispose();
    assert.equal(r2.availability, RENDERER_STATE.DISPOSED);
    assert.equal(r2.gpuBytes, 0);
    assert.equal(steps.next().done, true);
    assert.equal(r2.availability, RENDERER_STATE.DISPOSED);
  });

  test("stale installation generator return() cannot clobber a replacement installation", () => {
    const r = direct();
    const f1 = fixture({ seq: 1 });
    const f2 = fixture({ seq: 2 });
    const genA = r.manifestSteps(f1.manifest());
    assert.equal(genA.next().done, false);
    assert.equal(r.availability, RENDERER_STATE.INSTALLING);

    // Clear and begin replacement installation B.
    r.clear();
    assert.equal(r.availability, RENDERER_STATE.EMPTY);
    const genB = r.manifestSteps(f2.manifest());
    assert.equal(genB.next().done, false);
    assert.equal(r.availability, RENDERER_STATE.INSTALLING);

    // Finalizing stale generator A must not wipe B or set residencyLost.
    genA.return();
    assert.equal(r.availability, RENDERER_STATE.INSTALLING);
    assert.equal(r.residencyLost, false);

    // Replacement installation B completes cleanly with live residency.
    for (const _ of genB) { /* drain */ }
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.drawsPaged, true);
    assert.equal(r.holdsResidency, true);
    r.dispose();
  });

  test("context loss during draw() clears paged residency so incremental manifests cannot resurrect old pools", () => {
    const { fault, r } = fullRenderer();
    const f1 = fixture({ seq: 1, origin: [-320, 320] });
    const bounds = [-320, -320, 320, 320];
    r.manifest(f1.manifest());
    assert.equal(r.availability, RENDERER_STATE.INSTALLED);
    assert.equal(r.holdsResidency, true);
    assert.ok(r.bytes > 0);

    // Lose context on draw().
    fault.lost = true;
    const lostFrame = r.draw(bounds, 64, 64, false);
    assert.equal(lostFrame.kind, "lost");
    assert.equal(r.availability, RENDERER_STATE.RESIDENCY_LOST);
    assert.equal(r.holdsResidency, false);
    assert.equal(r.bytes, 0);

    assert.equal(r.takeResidencyLost(), true);
    assert.equal(r.availability, RENDERER_STATE.EMPTY);
    assert.equal(r.holdsResidency, false);

    // Even if context is later restored, a commandless incremental manifest cannot resurrect the old pool.
    fault.lost = false;
    assert.throws(() => r.manifest(f1.update([])), /before any POOL/);
    assert.equal(r.availability, RENDERER_STATE.RESIDENCY_LOST);
    r.dispose();
  });

  test("usedPages sums used pages across evaluated and raw band pools", () => {
    const r = direct();
    assert.equal(r.usedPages, 0);
    const f = fixture({ seq: 1 });
    r.manifest(f.manifest());
    assert.ok(r.usedPages > 0, "mapped evaluated pool pages are counted");
    const evaluatedCount = r.usedPages;
    // Clearing drops all pools and resets usedPages to 0.
    r.clear();
    assert.equal(r.usedPages, 0);
    // Re-installing restores the same count.
    r.manifest(fixture({ seq: 2 }).manifest());
    assert.equal(r.usedPages, evaluatedCount);
    r.dispose();
    assert.equal(r.usedPages, 0);
  });

  test("RawPass.pending ignores culled secondary mosaic shapes and settles to false", () => {
    const gl = new MockWebGL2();
    const ext = { COMPLETION_STATUS_KHR: 0x91b1 };
    const origGetExt = gl.getExtension.bind(gl);
    gl.getExtension = (name) => (name === "KHR_parallel_shader_compile" ? ext : origGetExt(name));
    let ready = false;
    const origGetProgParam = gl.getProgramParameter.bind(gl);
    gl.getProgramParameter = (prog, pname) =>
      pname === ext.COMPLETION_STATUS_KHR ? ready : origGetProgParam(prog, pname);

    const r = direct(gl, { rawCpuMirror: false });
    const f0 = new PagedFixture({
      levels: [{ ifd: 0, dims: [16, 16], tile: [16, 16], value: () => 10 }],
      pageLog2: 4, atlasLog2: 1, origin: [0, 0], res: 10, group: 0,
    });
    const f1 = new PagedFixture({
      levels: [{ ifd: 1, dims: [16, 16], tile: [16, 16], value: () => 20 }],
      pageLog2: 4, atlasLog2: 1, origin: [5000, 0], res: 10, group: 1,
    });
    const s0 = { ...f0.scene(), index: 0, group: 0 };
    const s1 = { ...f1.scene(), index: 1, group: 1 };
    s1.levels[0].window = 1;

    const f32Bits = (x) => new Uint32Array(Float32Array.of(x).buffer)[0];
    function encodeSceneLayer(ifd, win, extraOp) {
      const segWords = extraOp
        ? Uint32Array.of(
            2, 1, 1, (1 << 8) | 2, // count=2, output=reg1, channels=1, numInputs=1, numRegs=2
            0, (4 << 8) | 1, 0, 0, // inst0: BAND(dst=0), inst1: NEG(op=4, dst=1, a=0)
            0, f32Bits(1), f32Bits(0), 0,
            0, 0, 0, 0,
          )
        : Uint32Array.of(
            1, 0, 1, (1 << 8) | 1,
            0, 0, 0, 0,
            0, f32Bits(1), f32Bits(0), 0,
          );
      const words = [
        1, 1,
        1, 0, 0, 2, 0, 0, 0, f32Bits(1), f32Bits(0), 1, ifd, win,
        segWords.length, 1, ...segWords, f32Bits(0), f32Bits(100), 2,
      ];
      return Uint32Array.from(words);
    }
    // Distinct expression shapes give scene 0 and scene 1 distinct RawPass shapes.
    const l0 = encodeSceneLayer(0, 0, false);
    const l1 = encodeSceneLayer(1, 1, true);
    const layerSection = Uint32Array.from([0, l0.length, ...l0, 1, l1.length, ...l1]);
    const poolId = 1;
    const commands = [
      [(poolId << 8) | V4.POOL, 4 | (1 << 8) | (3 << 16), 1, 1 | (1 << 16), 1],
      [(poolId << 8) | V4.WIN, 0 | (0 << 16), 0, 0, 0],
      [(poolId << 8) | V4.WIN, 1 | (1 << 16), 0, 0, 0],
      [(poolId << 8) | V4.MAP, 0, 0, 0, 0],
      [(poolId << 8) | V4.MAP, 1, 0, 0, 1],
    ];
    const base = encodeV4({ seq: takeSeq(), flags: 1 | 4 | 16, commands, scenes: [s0, s1] });
    const cmdEnd = 32 + 20 * commands.length;
    const blob = new Uint8Array(base.byteLength + layerSection.byteLength);
    blob.set(base.subarray(0, cmdEnd), 0);
    blob.set(new Uint8Array(layerSection.buffer), cmdEnd);
    blob.set(base.subarray(cmdEnd), cmdEnd + layerSection.byteLength);
    new DataView(blob.buffer).setUint32(28, layerSection.length, true);

    r.manifest(blob);
    assert.equal(r.rawPass.shapes.size, 2, "two distinct shapes installed");
    assert.equal(r.rawPass.pending, false, "nothing pending before any draw requests a shape");

    // Draw only scene 0 (scene 1 at x=5000 is culled).
    const viewS0 = [-50, -200, 250, 50];
    r.draw(viewS0, 64, 64, false);
    assert.equal(r.frame.scenesDrawn, 1);
    assert.equal(r.rawPass.pending, true, "frame 1 defers compile of requested primary shape");

    r.draw(viewS0, 64, 64, false);
    assert.equal(r.rawPass.pending, true, "frame 2 starts async compile of requested primary shape");

    ready = true;
    r.draw(viewS0, 64, 64, false);
    assert.equal(r.rawPass.pending, false, "culled secondary shape must not keep pending=true");
    assert.equal(r.rawPass.cache.entries.size, 1, "culled secondary shape was never compiled");

    // Pan to include scene 1: pending becomes true until scene 1 compiles, then settles to false.
    ready = false;
    const viewBoth = [-50, -200, 5250, 50];
    r.draw(viewBoth, 64, 64, false);
    assert.equal(r.frame.scenesDrawn, 2);
    assert.equal(r.rawPass.pending, true);
    r.draw(viewBoth, 64, 64, false);
    assert.equal(r.rawPass.pending, true);
    ready = true;
    r.draw(viewBoth, 64, 64, false);
    assert.equal(r.rawPass.pending, false);
    assert.equal(r.rawPass.cache.entries.size, 2);
    r.dispose();
  });

  test("RawPass.beginFrame runs at draw() entry so pan-cache hits never retain stale pending shapes", () => {
    const g = gpu(), gl = g.gl;
    const ext = { COMPLETION_STATUS_KHR: 0x91b1 };
    const origGetExt = gl.getExtension.bind(gl);
    gl.getExtension = (name) => (name === "KHR_parallel_shader_compile" ? ext : origGetExt(name));
    const origGetProgParam = gl.getProgramParameter.bind(gl);
    gl.getProgramParameter = (prog, pname) =>
      pname === ext.COMPLETION_STATUS_KHR ? false : origGetProgParam(prog, pname);

    const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
    const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), caps, undefined, {
      pagedNative: true, panCache: true, rawCpuMirror: false,
    });
    r.layer("src", "b0", false);
    r.style(0, 100, true, new Uint8Array(1024), false);
    const f0 = new PagedFixture({
      levels: [{ ifd: 0, dims: [16, 16], tile: [16, 16], value: () => 10 }],
      pageLog2: 4, atlasLog2: 1, origin: [0, 0], res: 10, group: 0,
    });
    const s0 = { ...f0.scene(), index: 0, group: 0 };
    const f32Bits = (x) => new Uint32Array(Float32Array.of(x).buffer)[0];
    const segWords = Uint32Array.of(
      1, 0, 1, (1 << 8) | 1,
      0, 0, 0, 0,
      0, f32Bits(1), f32Bits(0), 0,
    );
    const l0 = Uint32Array.from([
      1, 1,
      1, 0, 0, 2, 0, 0, 0, f32Bits(1), f32Bits(0), 1, 0, 0,
      segWords.length, 1, ...segWords, f32Bits(0), f32Bits(100), 2,
    ]);
    const layerSection = l0;
    const poolId = 1;
    const commands = [
      [(poolId << 8) | V4.POOL, 4 | (1 << 8) | (3 << 16), 1, 1 | (1 << 16), 1],
      [(poolId << 8) | V4.WIN, 0 | (0 << 16), 0, 0, 0],
      [(poolId << 8) | V4.MAP, 0, 0, 0, 0],
    ];
    const base = encodeV4({ seq: takeSeq(), flags: 4 | 16, commands, scenes: [s0] });
    const cmdEnd = 32 + 20 * commands.length;
    const blob = new Uint8Array(base.byteLength + layerSection.byteLength);
    blob.set(base.subarray(0, cmdEnd), 0);
    blob.set(new Uint8Array(layerSection.buffer), cmdEnd);
    blob.set(base.subarray(cmdEnd), cmdEnd + layerSection.byteLength);
    new DataView(blob.buffer).setUint32(28, layerSection.length, true);

    r.manifest(blob);
    const view = [-50, -200, 250, 50];
    // Commit arms the pan cache; first draw populates the ring and requests the shape (pending=true).
    r.commit(64, 64);
    assert.ok(r.panCacheBytes > 0, "pan cache reserved");
    assert.equal(r.draw(view, 64, 64, false).kind, "full");
    assert.equal(r.rawPass.pending, true);

    // Stationary second draw hits the pan cache without shading any new strips:
    // beginFrame() at draw() entry must clear stale _requested so pending is false!
    const repeat = r.draw(view, 64, 64, false);
    assert.equal(repeat.kind, "pan");
    assert.equal(repeat.scenesDrawn, 0);
    assert.equal(r.rawPass.pending, false, "pan-cache hit must not retain stale _requested shapes");
    r.dispose();
  });
});
