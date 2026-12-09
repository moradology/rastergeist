import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer, createTexture } from "../host/gl_native.js";
import { gpu, mosaicManifest } from "./gl_mock.mjs";

const rect = (x0, x1, y0 = 0, y1 = 4) => [[x0,y0],[x1,y0],[x0,y1],[x1,y1]];
const word = value => (new Uint32Array(Float32Array.of(value).buffer)[0] ^ 0x7f800000) >>> 0;

function setup(t) {
  const driver = gpu(), gl = driver.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  r.layer("mosaic", "b0");
  t.after(() => {
    r.dispose();
    assert.equal(driver.live.size, 0);
    assert.equal(driver.bytes, 0);
  });
  const view = (keys, records, commands) => {
    r.setScenes(keys);
    r.manifest(mosaicManifest(records, 4, commands));
  };
  const fill = (id, value, y = 0, rows = 4) => {
    const tile = r.visible[id];
    const words = new Uint32Array(4 * rows).fill(value == null ? 0 : word(value));
    r.upload([1, id, tile.ifd, tile.tx, 0, y, rows, 4, 4, 3], words);
  };
  const pool = () => r.fallbackTiles.map(t => t.prefix);
  return { r, driver, view, fill, pool };
}

test("completed fine tiles retire just the covered fallback during a pan", t => {
  const { r, view, fill, pool } = setup(t);
  view(["old"], [{ scene: 0, corners: rect(0,4) }, { scene: 0, tx: 1, corners: rect(4,8) }]);
  fill(0, 10); fill(1, 20); r.commit();

  view(["new"], [
    { scene: 0, corners: rect(0,3) },
    { scene: 0, tx: 1, corners: rect(2,4) },
    { scene: 0, tx: 2, corners: rect(4,8), level: 1 },
    { scene: 0, tx: 3, corners: rect(4,8) },
  ]);
  fill(0, 30);
  assert.equal(pool().length, 2);
  assert.equal(r.lookup(3.5,.5).value, 10);
  fill(1, 40, 0, 2);
  assert.equal(pool().length, 2, "a partial row frontier leaves old pixels exposed");
  assert.equal(r.lookup(3.5,3.5).value, 10);
  fill(1, 40, 2, 2);
  assert.deepEqual(r.fallbackTiles.map(t => t.tx), [1], "the union covers the entire left tile");
  fill(2, 50);
  assert.equal(pool().length, 1, "an underlay cannot retire a fine fallback");
  fill(3, 60, 0, 3); fill(3, null, 3, 1);
  assert.equal(pool().length, 1, "nodata leaves the previous painter in the pool");
  r.commit();
  assert.equal(pool().length, 1);
  assert.equal(r.lookup(7.5,3.5).valid, false, "settled nodata is authoritative");
  view(["pending"], [{ scene: 0, corners: rect(0,4) }]);
  const hit = r.lookup(7.5,3.5);
  assert.equal(hit.value, 20);
  assert.equal(hit.fallback, true);
  assert.equal(hit.sceneKey, "old");
  assert.equal(hit.scene, undefined);
});

test("a rotated footprint cannot retire the corners of its bounding box", t => {
  const { r, view, fill, pool } = setup(t);
  view(["old"], [{ scene: 0 }]);
  fill(0, 10); r.commit();
  const diamond = [[2,0],[4,2],[0,2],[2,4]];
  view(["rotated"], [{ scene: 0, corners: diamond }]);
  fill(0, 20);
  assert.deepEqual(pool(), ["old"]);
  assert.equal(r.lookup(.5,.5).value, 10);
  assert.equal(r.lookup(2,2).value, 20);
  r.commit();
  assert.equal(r.lookup(.5,.5), null);
  // The old square is still resident. Reinstalling it retires the diamond at
  // manifest completion, before another upload or Done notification.
  view(["old"], [{ scene: 0 }]);
  assert.deepEqual(pool(), []);
  assert.equal(r.lookup(2,2).value, 10);
});

test("consecutive drops retain historical priority for overlapping fallback scenes", t => {
  const { r, view, fill, pool } = setup(t);
  view(["A", "B"], [{ scene: 0, corners: rect(0,4) }, { scene: 1, corners: rect(2,6) }]);
  fill(0, 1); fill(1, 2); r.commit();
  view(["A", "C"], [{ scene: 0, corners: rect(0,4) }, { scene: 1, corners: rect(6,10) }]);
  assert.deepEqual(pool(), ["B"]);
  // Drop A in a second pan before C has uploaded a pixel.
  view(["D"], [{ scene: 0, corners: rect(7,11) }]);
  assert.deepEqual(pool(), ["A", "B"]);
  const hit = r.lookup(3,.5);
  assert.equal(hit.value, 2);
  assert.equal(hit.sceneKey, "B");
  assert.equal(r.lookup(1,.5).sceneKey, "A");
});

test("fallback draws the 64 most recently drawn tiles and only Rust's EVICT releases them", t => {
  const { r, driver, view, fill } = setup(t);
  view(["old"], Array.from({ length: 70 }, (_, i) => ({ scene: 0, group: 1, tx: i, corners: rect(5*i, 5*i+4) })));
  for (let i = 0; i < 70; i++) fill(i, i+1);
  r.commit();
  // Only the oldest tile is visible in this draw, promoting it over old tiles 1–6.
  r.draw([.1,.1,3.9,3.9], 8, 8, false);
  const held = driver.bytes;
  view(["pending"], [{ scene: 0, group: 2, corners: rect(-8,-4) }]);
  assert.equal(r.fallbackTiles.length, 64);
  assert.ok(r.fallbackTiles.some(t => t.tx === 0));
  for (let i = 1; i <= 6; i++) assert.ok(!r.fallbackTiles.some(t => t.tx === i));
  // Residency is Rust's: the renderer drops tiles from its draw list, never from the GPU.
  assert.equal(r.tiles.size, 71);
  for (let i = 1; i <= 6; i++) assert.ok(r.tiles.get("old|0/"+i+"/0").tex);
  assert.equal(r.lookup(2,2).value, 1);
  assert.equal(r.gpuBytes, driver.bytes);
  // The ledger evicts the old view to fit the next one; its fallbacks go with the textures.
  view(["last"], [{ scene: 0, group: 3 }], { evict: Array.from({ length: 70 }, (_, i) => [1, 0, i, 0]) });
  assert.equal(r.fallbackTiles.length, 0);
  assert.equal(r.tiles.size, 2);
  assert.ok(driver.bytes < held);
  assert.equal(r.v3.divergences, 0);
});

test("duplicate scene keys A/B/A follow the manifest resolved painter order", t => {
  const { r, view, fill } = setup(t);
  // Planner deduplicates A/B/A to its last visible occurrence: B at 1, A at 2.
  view(["A", "B", "A"], [
    { scene: 1, corners: rect(0, 4) },
    { scene: 2, corners: rect(0, 4) },
  ]);
  fill(0, 1); // B = 1
  fill(1, 2); // A = 2
  r.commit();
  assert.deepEqual(r.paintTiles.map(tile => tile.prefix), ["B", "A"]);
  const hit = r.lookup(2, 2);
  assert.equal(hit.value, 2);
  assert.equal(hit.scene, 2);
});

test("pan-cache invalidates on warm Re-rank fallback commit and mosaic drawList changes", t => {
  const driver = gpu(), gl = driver.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), undefined, undefined, { panCache: true });
  r.layer("mosaic", "b0");
  t.after(() => {
    r.dispose();
    assert.equal(driver.live.size, 0);
    assert.equal(driver.bytes, 0);
  });
  const view = (keys, records) => {
    r.setScenes(keys);
    r.manifest(mosaicManifest(records));
  };
  const fill = (id, value, y = 0, rows = 4) => {
    const tile = r.visible[id];
    const words = new Uint32Array(4 * rows).fill(value == null ? 0 : word(value));
    r.upload([1, id, tile.ifd, tile.tx, 0, y, rows, 4, 4, 3], words);
  };

  // Seed scene A (opaque) and scene B (has nodata hole on row 3).
  view(["A", "B"], [{ scene: 0, corners: rect(0, 4) }, { scene: 1, corners: rect(0, 4) }]);
  fill(0, 10);
  fill(1, 20, 0, 3);
  fill(1, null, 3, 1);
  r.commit(8, 8);
  // Anchor the pan cache ring on the settled view.
  const f0 = r.draw([0, 0, 4, 4], 8, 8, false);
  assert.equal(f0.kind, "full");
  assert.equal(r.pan.valid, true);

  // Warm Re-rank drops A, leaving only B (already resident, zero uploads).
  // While pendingView is true, A stays in paintTiles as fallback underneath B's nodata.
  view(["B"], [{ scene: 0, corners: rect(0, 4) }]);
  assert.equal(r.fallbackTiles.length, 1);
  assert.deepEqual(r.paintTiles.map(tile => tile.prefix), ["A", "B"]);
  // Draw preview into the ring (baking fallback A through B's nodata hole).
  const fPreview = r.draw([0, 0, 4, 4], 8, 8, false);
  assert.equal(fPreview.kind, "full");
  assert.equal(r.pan.valid, true);

  // Zero-upload commit settles the view and hides fallback A.
  // The ring MUST invalidate so the next pan never shifts ghost pixels from A.
  r.commit(8, 8);
  assert.deepEqual(r.paintTiles.map(tile => tile.prefix), ["B"]);
  assert.equal(r.pan.valid, false, "commit hiding fallback must invalidate pan cache");
  const fAfter = r.draw([0.5, 0, 4.5, 4], 8, 8, false);
  assert.equal(fAfter.kind, "full");
  assert.equal(fAfter.miss, "drawList");

  // Mosaic drawList invalidation: reorder scenes warm (both resident) and pan.
  view(["A", "B"], [{ scene: 0, corners: rect(0, 4) }, { scene: 1, corners: rect(0, 4) }]);
  r.commit(8, 8);
  r.draw([0, 0, 4, 4], 8, 8, false);
  assert.equal(r.pan.valid, true);
  // Swap painter order B underneath A -> setScenes invalidates with "scenes".
  view(["B", "A"], [{ scene: 0, corners: rect(0, 4) }, { scene: 1, corners: rect(0, 4) }]);
  r.commit(8, 8);
  assert.equal(r.pan.valid, false);
  const fReorder = r.draw([0.5, 0, 4.5, 4], 8, 8, false);
  assert.equal(fReorder.kind, "full");
  assert.equal(fReorder.miss, "scenes");

  // Mosaic drawList invalidation: same scenes, manifest changes drawn tiles -> "drawList".
  assert.equal(r.pan.valid, true);
  r.manifest(mosaicManifest([{ scene: 0, corners: rect(0, 4) }]));
  assert.equal(r.pan.valid, false, "mosaic rebuildDrawTiles must invalidate pan cache");
  const fDrawList = r.draw([1.0, 0, 5.0, 4], 8, 8, false);
  assert.equal(fDrawList.kind, "full");
  assert.equal(fDrawList.miss, "drawList");
});

test("Manifest v3 RESUME keeps exactly the partial rows Rust names; others restart at row 0", t => {
  const { r, view, fill } = setup(t);
  view(["a"], [{ scene: 0 }]);
  fill(0, 10, 0, 2);
  assert.equal(r.visible[0].genRows, 2);
  // A superseding view resumes the prefix: the next strip continues at row 2, and a
  // replayed retained row (the final row keeps its block dependency) is trimmed, not rewritten.
  view(["a"], [{ scene: 0, alloc: false, resume: 2 }]);
  assert.equal(r.visible[0].genRows, 2);
  fill(0, 20, 1, 3);
  const tile = r.visible[0];
  assert.equal(tile.genRows, 4);
  assert.equal(r.lookup(1, 0.5).value, 10, "retained rows keep their pixels");
  assert.equal(r.lookup(1, 3.5).value, 20);
  // Without RESUME an incomplete texture restarts its sequence at row 0.
  view(["a"], [{ scene: 0, alloc: false }]);
  assert.equal(r.visible[0].genRows, 0);
  assert.throws(() => fill(0, 30, 2, 2), /row sequence/);
  // Resuming rows the renderer does not hold is drift Rust must never produce.
  assert.throws(() => view(["a"], [{ scene: 0, alloc: false, resume: 3 }]), /resumes 3 rows/);
  assert.equal(r.v3.divergences, 1);
});
