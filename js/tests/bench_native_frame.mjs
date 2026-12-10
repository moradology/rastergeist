// Per-frame GL work of the native renderer (issue #68, PR 0): draw calls, drawn instances and
// every GL call of a frame, for views with one and with several visible world copies.
//
//   node js/tests/bench_native_frame.mjs [--json]
//
// The numbers are counted at the GL boundary (a proxy around the gl_mock context), so this file
// measures any revision of the renderer unchanged; where the renderer reports `frame.draws` and
// `frame.instances` they must equal what the context saw.
//
// Scenarios (frames are 1920x1080; `mesh` adds the wireframe overlay pass):
//   tiles48    one 8x6 block of regular tiles, a single world copy
//   copies3    the 2x2 tiles of the world at z1 under a camera 2.9 worlds wide
//   copies5    the 4x4 tiles of the world at z2 under a camera 4.9 worlds wide (and with `mesh`)
//   mosaic16   sixteen painter scenes of four tiles each, a single world copy
// A `/v4` scenario is the same raster and camera through the GPU page pool (`pagedNative`,
// Manifest v4, issue #68 PR 2): one scene mesh, the pool, a page table, and one draw.
// Reported per scenario, for the first frame of a moved camera (`pan`) and the same camera again
// (`still`):
//   draws      drawElements + drawElementsInstanced calls
//   instances  tile copies those calls rasterize: draws x copies
//   glCalls    every GL function call of the frame
//   vaoBinds   bindVertexArray calls, and `uploads`: bufferData + bufferSubData calls
//   textures   live texture objects once the view is installed (tiles or pool, plus the LUT)
import assert from "node:assert/strict";
import { CAP, WORLD } from "../geo/mercator.js";
import { NativeRenderer, createTexture } from "../host/gl_native.js";
import { gpu, mosaicManifest } from "./gl_mock.mjs";
import { buildManifest, v3Wrap } from "./maplibre_harness.mjs";
import { PagedFixture } from "./paged_harness.mjs";

const WIDTH = 1920, HEIGHT = 1080, ALLOC = 4;

// The 2^z x 2^z tiles of the world at level z, as offsets from the shared anchor of their IFD.
function worldTiles(z) {
  const n = 2 ** z, size = WORLD / n;
  return Array.from({ length: n * n }, (_, id) => {
    const tx = id % n, ty = Math.floor(id / n);
    return { id, ifd: 0, tx, ty, w: 4, h: 4, origin: [-CAP, CAP], extent: [tx * size, -(ty + 1) * size, (tx + 1) * size, -ty * size] };
  });
}
const single = (tiles) => (r) => r.manifest(v3Wrap(1, tiles.map((tile) => [ALLOC, tile.id, 0, 0, 0]), buildManifest(tiles)));
// The same cols x rows tiles of 4 x 4 texels (each `size` wide on the ground) over a 2x overview,
// as one paged scene: 8-texel pages, every page of both levels mapped.
const paged = (cols, rows, origin, size) => (r) => r.manifest(new PagedFixture({ levels: [
  { ifd: 0, dims: [4 * cols, 4 * rows], tile: [4, 4], value: () => 1 },
  { ifd: 1, dims: [2 * cols, 2 * rows], tile: [2 * cols, 2 * rows], value: () => 1 },
], pageLog2: 3, atlasLog2: 0, origin, res: size / 4 }).manifest());
const across = (worlds) => [-worlds * CAP, -CAP, worlds * CAP, CAP];

const SCENARIOS = [
  { name: "tiles48", view: [0, -6, 8, 0], install: single(Array.from({ length: 48 }, (_, id) => {
    const tx = id % 8, ty = Math.floor(id / 8);
    return { id, ifd: 0, tx, ty, w: 4, h: 4, origin: [0, 0], extent: [tx, -ty - 1, tx + 1, -ty] };
  })) },
  { name: "tiles48/v4", view: [0, -6, 8, 0], paged: true, install: paged(8, 6, [0, 0], 1) },
  { name: "copies3", view: across(2.9), install: single(worldTiles(1)) },
  { name: "copies3/v4", view: across(2.9), paged: true, install: paged(2, 2, [-CAP, CAP], WORLD / 2) },
  { name: "copies5", view: across(4.9), install: single(worldTiles(2)) },
  { name: "copies5/v4", view: across(4.9), paged: true, install: paged(4, 4, [-CAP, CAP], WORLD / 4) },
  { name: "copies5+mesh", view: across(4.9), mesh: true, install: single(worldTiles(2)) },
  { name: "copies5+mesh/v4", view: across(4.9), mesh: true, paged: true, install: paged(4, 4, [-CAP, CAP], WORLD / 4) },
  { name: "mosaic16", view: [0, 0, 16, 16], install(r) {
    r.setScenes(Array.from({ length: 16 }, (_, scene) => "scene" + scene));
    r.manifest(mosaicManifest(Array.from({ length: 64 }, (_, i) => {
      const scene = i >> 2, x = 4 * (i & 3), y = scene;
      return { scene, tx: i & 3, corners: [[x, y], [x + 4, y], [x, y + 1], [x + 4, y + 1]] };
    })));
  } },
];

// The context with every function call counted by name.
function counting(gl) {
  const calls = {};
  const proxy = new Proxy(gl, {
    get(target, key) {
      const value = target[key];
      if (typeof value !== "function") return value;
      return (...args) => {
        calls[key] = (calls[key] ?? 0) + 1;
        if (key === "drawElementsInstanced") calls.instances = (calls.instances ?? 0) + args[4];
        return value.apply(target, args);
      };
    },
  });
  return { gl: proxy, calls };
}

function measure({ view, mesh = false, paged: pagedNative = false, install }) {
  const state = gpu(), { gl, calls } = counting(state.gl);
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), undefined, undefined, { pagedNative });
  r.layer("bench", "b0");
  install(r);
  const textures = [...state.live].filter((o) => o.kind === "Texture").length;
  const frame = (bounds) => {
    for (const name of Object.keys(calls)) delete calls[name];
    const reported = r.draw(bounds, WIDTH, HEIGHT, mesh);
    const { drawElements = 0, drawElementsInstanced = 0, instances = 0, ...rest } = calls;
    const count = { draws: drawElements + drawElementsInstanced, instances: drawElements + instances,
      glCalls: drawElements + drawElementsInstanced + Object.values(rest).reduce((a, b) => a + b, 0),
      vaoBinds: calls.bindVertexArray ?? 0, uploads: (calls.bufferData ?? 0) + (calls.bufferSubData ?? 0), textures };
    if (reported.draws !== undefined) assert.deepEqual([reported.draws, reported.instances], [count.draws, count.instances]);
    return count;
  };
  const dx = (view[2] - view[0]) / 64;
  frame(view);
  const pan = frame([view[0] + dx, view[1], view[2] + dx, view[3]]);
  const still = frame([view[0] + dx, view[1], view[2] + dx, view[3]]);
  r.dispose();
  return { pan, still };
}

const results = Object.fromEntries(SCENARIOS.map((scenario) => [scenario.name, measure(scenario)]));
if (process.argv.includes("--json")) {
  console.log(JSON.stringify(results, null, 2));
} else {
  const columns = ["draws", "instances", "glCalls", "vaoBinds", "uploads", "textures"];
  console.log(["scenario".padEnd(16), "frame", ...columns.map((c) => c.padStart(9))].join(" "));
  for (const [name, frames] of Object.entries(results)) {
    for (const [kind, count] of Object.entries(frames)) {
      console.log([name.padEnd(16), kind.padEnd(5), ...columns.map((c) => String(count[c]).padStart(9))].join(" "));
    }
  }
}
