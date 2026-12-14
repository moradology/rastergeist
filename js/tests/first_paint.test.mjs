// First-paint visibility (issue #60): whether the rows of an uploaded strip are drawn inside
// the camera, decided on the scene mesh. Run: node --test js/tests/first_paint.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { CAP, WORLD } from "../geo/mercator.js";
import { StripCoverage, boundsRegion, drawnCopy, gridRect, keepNewest, meshRectMeets, rectsMeet, worldRectMeets } from "../host/gl/coverage.js";
import { frustumRegion, relativeMatrix, transform4 } from "../maplibre/internals.js";
import { maplibreMatrix } from "./maplibre_harness.mjs";

// A 64 x 64 px raster over [0, 640] x [-640, 0] m (10 m texels, row 0 at the top), as two triangles.
const mesh = Float64Array.from([0, 0, 0, 0, 640, 0, 64, 0, 0, -640, 0, 64, 640, -640, 64, 64]);
const indices = Uint16Array.from([0, 1, 2, 2, 1, 3]);
const rows = (first, count) => [0, first, 64, first + count];
const meets = (rect, region, origin = [0, 0]) =>
  region(origin[0], origin[1], 0, 640).some(planes => meshRectMeets(mesh, indices, 6, rect, planes));

test("a strip counts only when its rows overlap the camera bounds with positive area", () => {
  // The camera shows rows 32..63 (y in [-640, -320]).
  const region = boundsRegion([0, -640, 640, -320]);
  assert.equal(meets(rows(0, 16), region), false, "rows above the viewport");
  assert.equal(meets(rows(16, 16), region), false, "rows that only touch the viewport's top edge");
  assert.equal(meets(rows(31, 2), region), true, "a strip straddling the edge");
  assert.equal(meets(rows(48, 16), region), true);
  // Columns are clipped too: the camera's left edge sits at column 60.
  const right = boundsRegion([600, -640, 900, 0]);
  assert.equal(meets([0, 0, 60, 64], right), false);
  assert.equal(meets([59, 0, 61, 64], right), true);
  assert.equal(meets(rows(0, 64), boundsRegion([641, -640, 900, 0])), false, "a camera beside the raster");
});

test("world copies and the Mercator cap bound the camera region", () => {
  // The camera looks at the next world copy to the east.
  const region = boundsRegion([WORLD + 100, -200, WORLD + 300, -100]);
  assert.equal(region(0, 0, 0, 640).length, 1);
  assert.equal(meets(rows(10, 10), region), true, "rows 10..19 of the copy at +WORLD");
  assert.equal(meets(rows(20, 10), region), false);
  // Above the cap nothing is drawn, however far the camera bounds reach.
  const capped = boundsRegion([0, CAP - 100, 640, CAP + 5000]);
  assert.equal(meets(rows(0, 10), capped, [0, CAP + 100]), false, "rows beyond the cap");
  assert.equal(meets(rows(10, 10), capped, [0, CAP + 100]), true, "rows at the cap's edge");
});

test("a rotated, pitched MapLibre frustum is tested exactly, not by its bounding box", () => {
  const view = { lng: 0, lat: 0, zoom: 14, width: 512, height: 512 };
  const res = WORLD / (512 * 2 ** view.zoom);
  // A 64 x 64 texel raster of screen-pixel texels, centred `dx` px right and `dy` px up of the camera.
  const at = (cam, dx, dy) => {
    const local = Float64Array.from([0, 0, 0, 0, 64 * res, 0, 64, 0, 0, -64 * res, 0, 64, 64 * res, -64 * res, 64, 64]);
    const region = frustumRegion(relativeMatrix(maplibreMatrix(cam).matrix, [0, 0]), [0, 0], [-1, 0, 1]);
    const origin = [(dx - 32) * res, (dy + 32) * res];
    return rect => region(origin[0], origin[1], 0, 64 * res).some(planes => meshRectMeets(local, indices, 6, rect, planes));
  };
  const flat = at(view, 0, 256); // the raster straddles the top edge: rows 0..31 are above it
  assert.equal(flat(rows(0, 32)), false);
  assert.equal(flat(rows(32, 4)), true);
  assert.equal(at(view, 400, 0)(rows(0, 64)), false, "beside the viewport");
  // Bearing 45: the frustum's corner regions reach 256 * sqrt(2) px from the centre along the
  // axes, and its bounding box holds (300, 300), which the frustum does not.
  const turned = { ...view, bearing: 45 };
  assert.equal(at(turned, 320, 0)(rows(0, 64)), true, "inside the rotated frustum, outside the unrotated one");
  assert.equal(at(turned, 300, 300)(rows(0, 64)), false, "inside the rotated frustum's bounding box only");
  assert.equal(at({ ...view, pitch: 60 }, 0, 0)(rows(0, 64)), true);
});

test("the frustum clips at the near and far planes: ground past the far plane under high pitch is not drawn", () => {
  // Pitch 80: the top of the view is above the horizon, so the far plane (not the top side)
  // ends the visible ground. March north along the view axis to the first ground point past it.
  const view = { lng: 0, lat: 0, zoom: 14, width: 512, height: 512, pitch: 80 };
  const u64 = relativeMatrix(maplibreMatrix(view).matrix, [0, 0]);
  const res = WORLD / (512 * 2 ** view.zoom);
  const inside = ([x, y, , w]) => Math.abs(x) < w && Math.abs(y) < w;
  let beyond = 0;
  for (let d = 16; d < 1e6 && !beyond; d += 16) {
    const c = transform4(u64, 0, d * res);
    if (c[2] > c[3]) beyond = d;
  }
  assert.ok(beyond > 0, "the far plane crosses the ground ahead of the camera");
  const past = transform4(u64, 0, (beyond + 200) * res), before = transform4(u64, 0, (beyond - 400) * res);
  assert.ok(inside(past) && past[2] > past[3], "past the far plane yet inside all four sides");
  assert.ok(inside(before) && Math.abs(before[2]) <= before[3]);
  const local = Float64Array.from([0, 0, 0, 0, 64 * res, 0, 64, 0, 0, -64 * res, 0, 64, 64 * res, -64 * res, 64, 64]);
  const region = frustumRegion(u64, [0, 0], [0]);
  // A 64 px raster whose bottom edge sits `d` px north of the camera centre.
  const at = d => region(-32 * res, (d + 64) * res, 0, 64 * res).some(planes => meshRectMeets(local, indices, 6, rows(0, 64), planes));
  assert.equal(at(beyond + 100), false, "wholly past the far plane: clipped, though inside the four sides");
  assert.equal(at(beyond - 400), true, "before the far plane");
  assert.equal(at(beyond - 32), true, "straddling the far plane: its near part is drawn");
  // Only the world copies the frame drew are tested, and `at` is a single origin's planes.
  assert.equal(frustumRegion(u64, [0, 0], [])(0, 0).length, 0);
  assert.equal(frustumRegion(u64, [0, 0], [1])(-32 * res, 96 * res, 0, 64 * res)
    .some(planes => meshRectMeets(local, indices, 6, rows(0, 64), planes)), false, "the copy one world east is out of view");
  const one = region.at(-32 * res, 96 * res);
  assert.equal(one.length, 8, "two cap planes and six frustum planes");
  assert.equal(meshRectMeets(local, indices, 6, rows(0, 64), one), true);
});

test("uploaded strips are retained per tile as exact merged row runs, bounded", () => {
  // desc: [query, tile, ifd, tx, ty, rowStart, rowCount, width, height, dtype, pool]
  const strip = (tx, start, count, ifd = 0) => [9, 0, ifd, tx, 0, start, count, 64, 64, 3, 0];
  const runs = c => { const out = []; c.some(d => { out.push([d[2], d[3], d[5], d[6]]); return false; }); return out; };
  const c = new StripCoverage(4);
  c.add(strip(0, 0, 4));
  c.add(strip(0, 4, 4)); // touches: one run
  c.add(strip(0, 16, 4)); // a gap stays a gap: rows 8..15 were never uploaded
  assert.deepEqual(runs(c), [[0, 0, 0, 8], [0, 0, 16, 4]]);
  c.add(strip(0, 6, 12)); // bridges both
  assert.deepEqual([runs(c), c.size], [[[0, 0, 0, 20]], 1]);
  c.add(Uint32Array.from(strip(1, 0, 4))); // typed descriptors are copied
  c.add(strip(1, 0, 4, 1));
  c.add(strip(2, 0, 4));
  assert.equal(c.size, 4);
  c.add(strip(3, 0, 4)); // over the limit: the oldest tile goes
  assert.deepEqual([c.size, runs(c).some(r => r[1] === 0 && r[0] === 0)], [4, false]);
  // One tile alone over the limit drops its own oldest run.
  const one = new StripCoverage(2);
  for (const start of [0, 10, 20]) one.add(strip(0, start, 2));
  assert.deepEqual(runs(one), [[0, 0, 10, 2], [0, 0, 20, 2]]);
  one.clear();
  assert.deepEqual([one.size, runs(one)], [0, []]);

  // A camera that left and came back finds the retained rows.
  const kept = new StripCoverage();
  kept.add([9, 0, 0, 0, 0, 40, 8, 64, 64, 3, 0]);
  const seen = region => kept.some(d => meets([0, d[5], d[7], d[5] + d[6]], region));
  assert.equal(seen(boundsRegion([5000, -640, 5640, 0])), false);
  assert.equal(seen(boundsRegion([0, -640, 640, -320])), true);
});

test("StripCoverage at its 256-run cap: appending to the oldest tile keeps it and evicts the next oldest", () => {
  const strip = (tx, start, count) => [9, 0, 0, tx, 0, start, count, 64, 64, 3, 0];
  const rows = (c, tx) => { const out = []; c.some(d => { if (d[3] === tx) out.push([d[5], d[6]]); return false; }); return out; };
  const c = new StripCoverage();
  for (let tx = 0; tx < 256; tx++) c.add(strip(tx, 0, 4));
  assert.equal(c.size, 256);
  // Rows that do not touch the first run: the oldest tile grows to two runs, one over the cap.
  c.add(strip(0, 32, 4));
  assert.equal(c.size, 256);
  assert.deepEqual(rows(c, 0), [[0, 4], [32, 4]], "the tile being appended to keeps every run");
  assert.deepEqual(rows(c, 1), [], "the oldest other tile is the one forgotten");
  for (let tx = 2; tx < 256; tx++) assert.deepEqual(rows(c, tx), [[0, 4]], "tile " + tx);
  // Appending refreshes recency even when the rows merge and nothing overflows.
  c.add(strip(2, 4, 4));
  assert.deepEqual([c.size, rows(c, 2)], [256, [[0, 8]]]);
  c.add(strip(300, 0, 4));
  assert.deepEqual([c.size, rows(c, 2), rows(c, 3), rows(c, 300)], [256, [[0, 8]], [], [[0, 4]]]);
  // A growing active tile evicts other tiles one by one, never its own rows, until it is alone.
  const two = new StripCoverage(3);
  two.add(strip(0, 0, 2));
  two.add(strip(1, 0, 2));
  for (const start of [10, 20, 30]) two.add(strip(0, start, 2));
  assert.deepEqual([two.size, rows(two, 1), rows(two, 0)], [3, [], [[10, 2], [20, 2], [30, 2]]]);
});

test("patch rectangles map to the grid's world rectangle and are tested against the view, not credited outright", () => {
  // A 100 x 50 px composite over [1000, 2000] x [500, 1000] m: 10 m pixels, row 0 at the top.
  const bounds = [1000, 500, 2000, 1000];
  assert.deepEqual(gridRect(bounds, 100, 50, [10, 5, 20, 10]), [1100, 850, 1300, 950]);
  assert.equal(rectsMeet([1100, 850, 1300, 950], [1300, 0, 1500, 2000]), false, "sharing an edge is not an overlap");
  assert.equal(rectsMeet([1100, 850, 1300, 950], [1299, 949, 1500, 2000]), true);
  assert.equal(rectsMeet([1100, 850, 1300, 950], [0, 0, 900, 400]), false);
  // The composite is drawn at the world copy nearest the camera.
  assert.deepEqual([drawnCopy(bounds, 1500), drawnCopy(bounds, 1500 + WORLD), drawnCopy(bounds, 1500 - 0.6 * WORLD)], [0, WORLD, -WORLD]);
  const list = [];
  for (let i = 0; i < 5; i++) keepNewest(list, i, 3);
  assert.deepEqual(list, [2, 3, 4]);

  // Against a rotated MapLibre frustum centred on the composite's top-left corner.
  const view = { lng: 0, lat: 0, zoom: 14, width: 512, height: 512, bearing: 45 };
  const res = WORLD / (512 * 2 ** view.zoom);
  const region = frustumRegion(relativeMatrix(maplibreMatrix(view).matrix, [0, 0]), [0, 0], []);
  const grid = [0, -512 * res, 512 * res, 0];
  const visible = patch => { const r = gridRect(grid, 512, 512, patch); return worldRectMeets(r, region.at(r[0], r[3])); };
  assert.equal(visible([0, 0, 16, 16]), true, "the patch under the camera");
  assert.equal(visible([290, 290, 16, 16]), false, "inside the frustum's bounding box, outside the frustum");
  assert.equal(visible([480, 0, 16, 16]), false, "a patch beyond the screen edge");
});
