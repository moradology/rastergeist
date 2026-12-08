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
  const view = (keys, records) => {
    r.setScenes(keys);
    r.manifest(mosaicManifest(records));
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

test("fallback uses a 64-tile display LRU inside the shared byte ledger", t => {
  const { r, driver, view, fill } = setup(t);
  view(["old"], Array.from({ length: 70 }, (_, i) => ({ scene: 0, tx: i, corners: rect(5*i, 5*i+4) })));
  for (let i = 0; i < 70; i++) fill(i, i+1);
  r.commit();
  // Only the oldest tile is visible in this draw, promoting it over old tiles 1–6.
  r.draw([.1,.1,3.9,3.9], 8, 8, false);
  const peak = driver.bytes;
  r.byteCap = peak;
  view(["pending"], [{ scene: 0, corners: rect(-8,-4) }]);
  assert.equal(r.fallbackTiles.length, 64);
  assert.ok(r.fallbackTiles.some(t => t.tx === 0));
  for (let i = 1; i <= 6; i++) assert.ok(!r.tiles.has("old|0/"+i+"/0"));
  assert.equal(r.lookup(2,2).value, 1);
  assert.equal(r.gpuBytes, driver.bytes);
  assert.ok(driver.peak <= peak);
  // Even the recent tile is expendable if the requested working set needs its bytes.
  r.byteCap = 1024 + 6 + 4*24 + 6*6*4;
  view(["last"], [{ scene: 0 }]);
  assert.equal(r.fallbackTiles.length, 0);
  assert.equal(r.tiles.size, 1);
  assert.ok(driver.bytes <= r.byteCap);
});
