// Mosaic geometry v3 host contract (inside the Manifest v3 envelope): per-tile gutter owner bands reach the
// scalar sampler, a regular grid's mesh is keyed on its origin as well as its
// cell count, and HUD labels sit at each tile's world-space bounds center.
import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer, SCALAR_SAMPLING_GLSL, createTexture } from "../host/gl_native.js";
import { gpu, mosaicManifest } from "./gl_mock.mjs";

const rect = (x0, x1, y0 = 0, y1 = 4) => [[x0,y0],[x1,y0],[x0,y1],[x1,y1]];

function setup(t) {
  const driver = gpu(), gl = driver.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  r.layer("mosaic", "b0");
  t.after(() => {
    r.dispose();
    assert.equal(driver.live.size, 0);
    assert.equal(driver.bytes, 0);
  });
  const view = records => {
    r.setScenes(["a"]);
    // Rust's ledger allocates only tiles that hold no texture yet.
    r.manifest(mosaicManifest(records.map((rec, id) => ({ ...rec, alloc: !r.visible[id]?.tex }))));
  };
  const fill = id => {
    const tile = r.visible[id];
    r.upload([1, id, tile.ifd, tile.tx, 0, 0, 4, 4, 4, 3], new Uint32Array(16).fill(0x3f800000 ^ 0x7f800000));
  };
  return { r, driver, view, fill };
}

test("the scalar sampler drops gutter taps outside the owner band", () => {
  // Each axis is capped only when its band is positive; a corner needs both.
  assert.match(SCALAR_SAMPLING_GLSL, /uniform ivec2 u_band;/);
  assert.match(SCALAR_SAMPLING_GLSL, /\(u_band\.x > 0 && farX\) \|\| \(u_band\.y > 0 && farY\)/);
  assert.match(SCALAR_SAMPLING_GLSL, /!interior && outsideBand\(at\)/);
});

test("each tile's gutter owner band is bound for its data draw", t => {
  const { r, driver, view, fill } = setup(t);
  view([{ scene: 0, corners: rect(0, 4), band: [5, 7] }, { scene: 0, tx: 1, corners: rect(4, 8) }]);
  assert.deepEqual(r.visible[0].band, [5, 7]);
  assert.deepEqual(r.visible[1].band, [0, 0]);
  fill(0); fill(1); r.commit();
  driver.log = [];
  r.draw([0, 0, 8, 4], 16, 8, false);
  const bands = driver.log.filter(e => e.op === "draw").map(e => e.band);
  assert.deepEqual(bands.sort(), [[0, 0], [5, 7]]);
});

test("a new origin at the same cell count replaces the resident geometry", t => {
  const { r, view } = setup(t);
  view([{ scene: 0, corners: rect(0, 4) }]);
  const tile = r.visible[0], { vbo } = tile.geometry;
  view([{ scene: 0, corners: rect(0, 4) }]);
  assert.equal(vbo.uploads, 1, "unchanged geometry is reused");
  // A tile-local fallback origin: the same world rectangle, new offsets.
  view([{ scene: 0, origin: [2, 2], corners: rect(-2, 2, -2, 2) }]);
  assert.equal(r.visible[0], tile);
  assert.equal(vbo.uploads, 2, "the scene is packed again with the new offsets");
  assert.deepEqual(r.visible[0].origin, [2, 2]);
});

test("HUD labels sit at the tile's world-space bounds center, not its origin", t => {
  const { r, view, fill } = setup(t);
  // A shared IFD origin far from this tile.
  view([{ scene: 0, origin: [100, 50], corners: rect(-96, -92, -50, -46) }]);
  fill(0); r.commit();
  r.draw([0, 0, 8, 8], 16, 16, false);
  const [label] = r.frame.labels;
  assert.deepEqual([label.x, label.y], [6, 2]);
});

test("a resident tile's new owner band invalidates the pan cache and re-shades", t => {
  const driver = gpu(), gl = driver.gl;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), undefined, undefined, { panCache: true });
  r.layer("mosaic", "b0");
  t.after(() => {
    r.dispose();
    assert.equal(driver.live.size, 0);
  });
  r.setScenes(["a"]);
  // Same tiles, origin and cell count in both manifests: only the band moves.
  const records = band => [{ scene: 0, corners: rect(0, 4), band }, { scene: 0, tx: 1, corners: rect(4, 8) }];
  r.manifest(mosaicManifest(records([1, 1])));
  for (const id of [0, 1]) {
    const tile = r.visible[id];
    r.upload([1, id, tile.ifd, tile.tx, 0, 0, 4, 4, 4, 3], new Uint32Array(16).fill(0x3f800000 ^ 0x7f800000));
  }
  r.commit();
  // 16 x 8 drawable pixels over the 8 x 4 world: one pixel is half a world unit.
  const at = dx => [dx / 2, 0, 8 + dx / 2, 4];
  const draw = dx => {
    driver.log = [];
    const f = r.draw(at(dx), 16, 8, false);
    return { kind: f.kind, miss: f.miss, bands: driver.log.filter(e => e.op === "draw").map(e => e.band) };
  };
  draw(0);
  draw(1);
  assert.equal(draw(2).kind, "pan");
  const tile = r.visible[0], { vbo } = tile.geometry;
  r.manifest(mosaicManifest(records([0, 1]).map(rec => ({ ...rec, alloc: false }))));
  assert.equal(r.visible[0], tile);
  assert.equal(vbo.uploads, 1, "geometry is unchanged");
  assert.deepEqual(tile.band, [0, 1]);
  const f = draw(3);
  assert.equal(f.miss, "band");
  assert.notEqual(f.kind, "pan");
  assert.ok(f.bands.some(b => b[0] === 0 && b[1] === 1), "the tile re-shades with its new band");
  assert.ok(!f.bands.some(b => b[0] === 1 && b[1] === 1));
  // The re-anchored ring serves the next pan again; an unchanged band keeps it valid.
  assert.equal(draw(4).kind, "pan");
  r.manifest(mosaicManifest(records([0, 1]).map(rec => ({ ...rec, alloc: false }))));
  assert.equal(draw(5).kind, "pan");
});
