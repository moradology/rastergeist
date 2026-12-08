// GPU pan cache (Track 17): ring-buffer FBO, scissored edge strips, f64 lattice.
//  * Mock WebGL2 (gl_mock.mjs) proves which pixels each frame clears and shades,
//    where they land in the ring, invalidation/bypass reasons, VRAM accounting and
//    object hygiene, plus the real worker's `proof` counters and lifecycle.
//  * Headless Chromium SwiftShader proves, pixel for pixel over fractional, diagonal,
//    back-and-forth, display-cap and antimeridian pans, that ring frames copy retained
//    pixels exactly and shade new pixels exactly as a cold legacy draw at that camera.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { glob, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { setImmediate as flush } from "node:timers/promises";
import { pathToFileURL } from "node:url";
import test from "node:test";
import { acquireChromeLock } from "./chrome_lock.mjs";
import { gpu } from "./gl_mock.mjs";
import { GpuLedger, NativeBudgetError, NativeRenderer, createTexture } from "../host/gl_native.js";

const CAP = Math.PI * 6378137;
const EPS = 2 ** -12;

// Single-view manifest + R32UI strips for a cols × rows grid of size² tiles. Texel
// (gx, gy) sits at origin + [gx, -gy] * pitch plus a smooth warp, so every mesh is
// curved and neighbours share their edge vertices exactly. `mosaic` emits a v2 mosaic
// manifest (one scene) whose every tile also has a level-1 underlay twin. Self-contained:
// the browser oracle evaluates its source.
function buildScene({ cols = 3, rows = 2, size = 16, cells = 2, pitch = 1, origin = [0, 0], warp = 0, holes = true,
  mosaic = false }) {
  const at = (gx, gy) => [
    origin[0] + pitch * (gx + warp * Math.sin(gy * 0.11) * 3),
    origin[1] - pitch * (gy + warp * Math.sin(gx * 0.07) * 2),
  ];
  const encode = (v) => (new Uint32Array(Float32Array.of(v).buffer)[0] ^ 0x7f800000) >>> 0;
  const tiles = cols * rows, count = mosaic ? 2 * tiles : tiles, nv = (cells + 1) ** 2, ni = 6 * cells * cells;
  const head = mosaic ? 8 : 0, stride = mosaic ? 84 : 80;
  const vertexBase = head + 24 + stride * count, indexBase = vertexBase + 24 * nv * count;
  const bytes = new Uint8Array(indexBase + 2 * ni * count);
  const dv = new DataView(bytes.buffer), word = (p, v) => dv.setUint32(p, v, true);
  if (mosaic) [0x52474d32, 2].forEach((v, i) => word(4 * i, v));
  [count, cells, 0, 0, 0, nv * count].forEach((v, i) => word(head + 4 * i, v));
  const strips = [];
  for (let id = 0; id < count; id++) {
    const level = id < tiles ? 0 : 1, at0 = id % tiles;
    const tx = at0 % cols, ty = Math.floor(at0 / cols), p = head + 24 + stride * id;
    const o = at(tx * size, ty * size);
    const verts = new Float32Array(bytes.buffer, vertexBase + 24 * nv * id, 6 * nv);
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let j = 0, v = 0; j <= cells; j++) {
      for (let i = 0; i <= cells; i++, v++) {
        const u = i * size / cells, w = j * size / cells, [x, y] = at(tx * size + u, ty * size + w);
        const dx = x - o[0], dy = y - o[1], hx = Math.fround(dx), hy = Math.fround(dy);
        verts.set([hx, hy, dx - hx, dy - hy, u, w], 6 * v);
        minX = Math.min(minX, dx); maxX = Math.max(maxX, dx); minY = Math.min(minY, dy); maxY = Math.max(maxY, dy);
      }
    }
    const idx = new Uint16Array(bytes.buffer, indexBase + 2 * ni * id, ni);
    for (let y = 0, k = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        const a = y * (cells + 1) + x, b = a + 1, c = b + cells + 1, d = c - 1;
        idx.set([a, b, c, a, c, d], k);
        k += 6;
      }
    }
    [id, level, tx, ty, size, size].forEach((v, i) => word(p + 4 * i, v));
    dv.setFloat64(p + 24, o[0], true);
    dv.setFloat64(p + 32, o[1], true);
    [nv * id, nv, ni * id, ni].forEach((v, i) => word(p + 40 + 4 * i, v));
    [minX, minY, maxX, maxY].forEach((v, i) => dv.setFloat32(p + 56 + 4 * i, v, true));
    word(p + 72, level);
    word(p + 76, cells);
    if (mosaic) word(p + 80, 0);
    const values = new Uint32Array(size * size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const gx = tx * size + x, gy = ty * size + y;
        // Smooth field + one-texel checker (any blur or half-pixel shift shows) + nodata holes.
        const v = 70 + 40 * Math.sin(gx * 0.31) * Math.cos(gy * 0.23) + ((gx + gy) & 1) * 18;
        values[y * size + x] = holes && (gx * 7 + gy * 13) % 41 === 0 ? 0 : encode(v);
      }
    }
    strips.push([[0, id, level, tx, ty, 0, size, size, size, 3], values]);
  }
  return { bytes, strips };
}

function rampLut() {
  const lut = new Uint8Array(1024);
  for (let i = 0; i < 256; i++) lut.set([i, (i * 7) & 255, 255 - i, 255], 4 * i);
  return lut;
}

// A renderer with a resident, fully uploaded scene. `at(dx, dy)` is the base camera
// moved by (dx, dy) drawable pixels.
function setup({ W = 64, H = 48, fault = {}, panCache = true, scene = {}, base = [2, -30, 26, -12], cap } = {}) {
  const g = gpu(fault), gl = g.gl;
  const r = new NativeRenderer(gl, (...a) => createTexture(gl, ...a), undefined, undefined, { panCache });
  if (cap) r.byteCap = cap;
  const s = buildScene(scene);
  r.layer("src", "b0");
  if (scene.mosaic) r.setScenes(["scene"]);
  r.style(0, 140, true, rampLut(), false);
  r.manifest(s.bytes);
  for (const [desc, values] of s.strips) r.upload(desc, values);
  r.commit();
  const pw = (base[2] - base[0]) / W, ph = (base[3] - base[1]) / H;
  const at = (dx, dy) => [base[0] + dx * pw, base[1] + dy * ph, base[2] + dx * pw, base[3] + dy * ph];
  const draw = (bounds, mesh = false) => {
    g.log = [];
    const f = r.draw(bounds, W, H, mesh);
    return { kind: f.kind, miss: f.miss, shaded: f.shadedPx, bounds: [...f.bounds], log: g.log, flashing: f.flashing };
  };
  // The first frame draws directly (no ring yet), the first pan allocates and fills
  // the ring, the second pan is the first ring shift.
  const prime = () => {
    assert.equal(draw(at(0, 0)).miss, "idle");
    assert.equal(draw(at(1, 0)).kind, "full");
    assert.equal(draw(at(2, 0)).kind, "pan");
  };
  return { g, gl, r, s, at, draw, prime, W, H, pw, ph };
}

const mod = (a, n) => ((a % n) + n) % n;
// Ring texels covered by view rectangles at ring origin (ox, oy): an independent
// model of the wrap mapping.
function ringCells(rects, ox, oy, W, H) {
  const cells = new Set();
  for (const [x0, y0, x1, y1] of rects) {
    for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) cells.add(mod(ox + i, W) + "," + mod(oy + j, H));
  }
  return cells;
}
function regionCells(regions) {
  const cells = new Set();
  for (const [x, y, w, h] of regions) for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) cells.add(i + "," + j);
  return cells;
}
// Expected exposed strips for a shift of (dx, dy) whole pixels.
function exposed(dx, dy, W, H) {
  const rects = [], cx0 = dx < 0 ? -dx : 0, cx1 = dx > 0 ? W - dx : W;
  if (dx > 0) rects.push([W - dx, 0, W, H]);
  if (dx < 0) rects.push([0, 0, -dx, H]);
  if (dy > 0) rects.push([cx0, H - dy, cx1, H]);
  if (dy < 0) rects.push([cx0, 0, cx1, -dy]);
  return rects;
}

// Check one ring-shift frame against the independent strip/wrap model. (x, y) is the
// camera in pixels from setup's base; prime() anchored the lattice at pixel (1, 0).
function assertPanFrame(h, frame, dx, dy, x, y) {
  const { W, H } = h, kx = x - 1, ky = y;
  assert.equal(frame.kind, "pan", "ring shift expected, got " + frame.miss);
  const rects = exposed(dx, dy, W, H);
  const area = rects.reduce((n, [x0, y0, x1, y1]) => n + (x1 - x0) * (y1 - y0), 0);
  assert.equal(frame.shaded, area);
  const ox = mod(kx, W), oy = mod(ky, H);
  const want = ringCells(rects, ox, oy, W, H);
  const clears = frame.log.filter((e) => e.op === "clear");
  const draws = frame.log.filter((e) => e.op === "draw");
  const presents = frame.log.filter((e) => e.op === "present");
  // Every clear and draw targets the ring; exactly one quad presents it to the canvas.
  assert.equal(presents.length, 1);
  assert.equal(presents[0].fb, null);
  assert.deepEqual(presents[0].origin, [ox, oy]);
  assert.deepEqual(presents[0].viewport, [0, 0, W, H]);
  assert.equal(presents[0].scissor, null);
  const ring = presents[0].ring;
  assert.ok(clears.length && clears.every((e) => e.fb?.attachment === ring && e.scissor));
  // The clears cover exactly the exposed strips' ring texels, without overlap.
  const cleared = regionCells(clears.map((e) => e.region));
  assert.equal(clears.reduce((n, e) => n + e.region[2] * e.region[3], 0), cleared.size);
  assert.deepEqual([...cleared].sort(), [...want].sort());
  // Draws stay inside the exposed strips, so interior pixels are never re-shaded, and
  // their viewport places view pixel (i, j) at ring texel (ox + i, oy + j) mod size.
  for (const d of draws) {
    assert.equal(d.fb?.attachment, ring);
    for (const cell of regionCells([d.region])) assert.ok(want.has(cell), "draw outside the exposed strips");
    assert.equal(mod(d.viewport[0], W), ox);
    assert.equal(mod(d.viewport[1], H), oy);
    assert.deepEqual(d.viewport.slice(2), [W, H]);
  }
  return { area, draws: draws.length };
}

test("a pure pan shifts the ring and shades only the scissored edge strips", () => {
  const h = setup();
  h.prime();
  let kx = 2, ky = 0;
  const steps = [[3, 0], [-5, 0], [0, 4], [0, -7], [6, 5], [-9, -3], [61, 0], [0, 45], [-63, 47]];
  let shaded = 0;
  for (const [dx, dy] of steps) {
    kx += dx;
    ky += dy;
    const f = h.draw(h.at(kx, ky));
    shaded += assertPanFrame(h, f, dx, dy, kx, ky).area;
    // The frame shows the lattice camera, which equals the request within PAN_EPS.
    const want = h.at(kx, ky);
    for (let i = 0; i < 4; i++) assert.ok(Math.abs(f.bounds[i] - want[i]) / h.pw <= EPS);
  }
  // A small diagonal drag re-shades ~10% of the view, a 3-pixel one 4.7%.
  const small = setup();
  small.prime();
  const diag = assertPanFrame(small, small.draw(small.at(5, 2)), 3, 2, 5, 2).area;
  assert.equal(diag, 3 * 48 + 2 * 61);
  assert.ok(1 - diag / (64 * 48) > 0.9);
  const t = h.r.panTelemetry();
  assert.equal(t.panBlits, steps.length + 1);
  assert.equal(t.panShadedPx, 48 + shaded); // prime's 1-pixel pan (one column), then the steps
  assert.equal(t.panCacheBytes, 64 * 48 * 4);
  assert.ok(t.panSavedRatio > 0.5 && t.panSavedRatio < 1);
  h.r.dispose();
  small.r.dispose();
  assert.equal(h.g.live.size, 0);
});

test("steady 2-4 px drags save 85-99% of fragment shading", () => {
  const h = setup({ W: 256, H: 192, base: [0, -32, 48, 4] });
  h.prime();
  let kx = 2, ky = 0;
  const before = h.r.panTelemetry();
  for (let i = 0; i < 40; i++) {
    const dx = [2, 3, -4, 1][i % 4], dy = [1, -2, 0, 3][i % 4];
    kx += dx;
    ky += dy;
    assertPanFrame(h, h.draw(h.at(kx, ky)), dx, dy, kx, ky);
  }
  const t = h.r.panTelemetry();
  const saved = 1 - (t.panShadedPx - before.panShadedPx) / (t.panPx - before.panPx);
  assert.ok(saved >= 0.85 && saved <= 0.99, String(saved));
  assert.equal(t.panBlits - before.panBlits, 40);
  assert.equal(t.fullDraws, before.fullDraws);
  h.r.dispose();
});

test("20 drags (fractional, diagonal, back-and-forth) never drift from the exact camera", () => {
  const h = setup();
  h.prime();
  // Each request carries 1e-4 px of float noise in the same direction. Accumulating
  // shifts would drift 20 × 1e-4 px; the anchor lattice keeps every frame on the
  // exact integer lattice and every request within its own residual.
  const noise = 1e-4;
  const steps = [[1, 0], [0, 1], [1, 1], [-1, -1], [2, -1], [-2, 1], [3, 3], [-3, -3], [1.3, 0], [2, 0],
    [-2, 0], [0.5, 0.5], [1, 1], [4, -2], [-4, 2], [0, -0.25], [0, 3], [5, 0], [-5, 0], [1, 2]];
  // prime() anchored the lattice at pixel (1, 0) without noise.
  let x = 2, y = 0, anchor = { x: 1, y: 0, noise: 0 };
  const kinds = [];
  for (const [dx, dy] of steps) {
    x += dx;
    y += dy;
    const req = h.at(x + noise, y + noise);
    const f = h.draw(req);
    kinds.push(f.kind);
    const whole = (v) => Math.abs(v - Math.round(v)) < 1e-9;
    const integral = whole(x - anchor.x) && whole(y - anchor.y);
    if (!integral) {
      // A sub-pixel residual re-anchors with a full draw at the exact camera.
      assert.equal(f.kind, "full");
      assert.equal(f.miss, "subpixel");
      assert.deepEqual(f.bounds, req);
      anchor = { x, y, noise };
      continue;
    }
    assert.equal(f.kind, "pan");
    // The anchor camera shifted by whole pixels, not the request.
    const kx = Math.round(x - anchor.x), ky = Math.round(y - anchor.y);
    const lattice = h.at(anchor.x + anchor.noise + kx, anchor.y + anchor.noise + ky);
    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(f.bounds[i] - lattice[i]) <= 1e-12 * Math.max(1, Math.abs(lattice[i])));
      assert.ok(Math.abs(f.bounds[i] - req[i]) / h.pw <= 1.01e-4, "residual stays one request's noise");
    }
  }
  assert.deepEqual(kinds.filter((k) => k === "full").length, 3);
  // Back to the anchor itself: the frame shows exactly the anchor camera.
  const camera = h.at(anchor.x + anchor.noise, anchor.y + anchor.noise);
  const home = h.draw(camera);
  assert.equal(home.kind, "pan");
  assert.deepEqual(home.bounds, camera);
  h.r.dispose();
});

test("zoom, style, upload, commit, clear, draw-list, quality, mesh, scene, layer and resize changes invalidate", () => {
  const lut = rampLut();
  const cases = {
    zoom: (h) => h.draw([h.at(3, 0)[0], h.at(3, 0)[1], h.at(3, 0)[2] + h.pw, h.at(3, 0)[3]]),
    style: (h) => { h.r.style(0, 150, true, null, false); },
    palette: (h) => { const p = lut.slice(); p[40] ^= 1; h.r.style(0, 140, true, p, false); },
    resample: (h) => { h.r.style(0, 140, false, null, false); },
    discrete: (h) => { h.r.style(0, 140, true, null, true); },
    upload: (h) => {
      h.r.manifest(h.s.bytes); // a resident re-manifest restarts the row sequence
      const [desc, values] = h.s.strips[1];
      h.r.upload(desc, values);
    },
    clear: (h) => { h.r.clear(); },
    quality: (h) => { h.r.maxTaps = 12; },
    meshOverlay: (h) => {
      for (const t of h.r.tiles.values()) t.flash = -Infinity; // the upload flash has faded
      return h.draw(h.at(3, 0), true);
    },
    // Switching to mosaic mode clears the single-view tiles.
    scenes: (h) => { h.r.setScenes(["a"]); },
    layer: (h) => { h.r.layer("src", "b1"); },
    drawList: (h) => {
      // The next level replaces the drawn level: same camera, different tiles.
      const next = buildScene({ cols: 1, rows: 1, size: 64 });
      new DataView(next.bytes.buffer).setUint32(16, 1, true);
      new DataView(next.bytes.buffer).setUint32(24 + 4, 1, true);
      h.r.manifest(next.bytes);
    },
  };
  for (const [name, change] of Object.entries(cases)) {
    const h = setup();
    h.prime();
    const first = change(h);
    const reason = { palette: "style", resample: "style", discrete: "style", scenes: "clear" }[name] ?? name;
    const f = first ?? h.draw(h.at(3, 0));
    assert.equal(f.kind, "full", name);
    assert.equal(f.miss, reason, name);
    // The re-anchored ring serves the next pan again.
    if (!["clear", "layer", "scenes", "zoom"].includes(name)) {
      assert.equal(h.draw(h.at(5, 0), name === "meshOverlay").kind, "pan", name);
    }
    h.r.dispose();
    assert.equal(h.g.live.size, 0, name);
  }
  // commit() after new strips invalidates even when a frame drew in between.
  const h = setup();
  h.prime();
  const [desc, values] = h.s.strips[0];
  h.r.manifest(h.s.bytes);
  h.r.upload(desc, values);
  assert.equal(h.draw(h.at(3, 0)).miss, "upload");
  assert.equal(h.draw(h.at(4, 0)).kind, "pan");
  h.r.commit();
  assert.equal(h.draw(h.at(5, 0)).miss, "commit");
  // Resize releases the ring; the next pan at the new size reallocates it.
  assert.equal(h.r.draw(h.at(6, 0), 32, 48, false).miss, "idle");
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal(h.r.draw(h.at(8, 0), 32, 48, false).kind, "full");
  assert.equal(h.r.panCacheBytes, 32 * 48 * 4);
  // At half the width a drawable pixel spans two of `at`'s 64-wide steps.
  assert.equal(h.r.draw(h.at(10, 0), 32, 48, false).kind, "pan");
  h.r.dispose();
});

test("unchanged styles, resent palettes, resident re-manifests and offscreen changes keep the ring", () => {
  const h = setup({ scene: { cols: 6, rows: 2 } });
  h.prime();
  let x = 2;
  const keep = [
    () => h.r.style(0, 140, true, rampLut(), false),
    () => h.r.style(0, 140, true, null, false),
    // A resident pan re-inserts the same tiles in manifest order.
    () => h.r.manifest(h.s.bytes),
    () => h.r.commit(),
    () => h.r.setScenes(null),
    () => h.r.layer("src", "b0"),
    // An offscreen tile is evicted.
    () => {
      const before = h.r.panStats.invalidations;
      h.r.evict(h.r.visible[5].key, h.r.visible[5]);
      h.r.rebuildDrawTiles();
      assert.equal(h.r.panStats.invalidations, before);
    },
  ];
  for (const change of keep) {
    change();
    assert.equal(h.draw(h.at(++x, 0)).kind, "pan");
  }
  h.r.dispose();
  assert.equal(h.g.live.size, 0);
});

test("flashing strips, the legacy renderer and relay-style hosts bypass the ring", () => {
  const h = setup();
  h.prime();
  // A fresh strip flashes the mesh overlay for 300 ms: draw it the legacy way.
  const [desc, values] = h.s.strips[0];
  h.r.manifest(h.s.bytes);
  h.r.upload(desc, values);
  const f = h.draw(h.at(3, 0), true);
  assert.equal(f.kind, "direct");
  assert.equal(f.miss, "flashing");
  assert.ok(f.flashing);
  assert.equal(f.log.filter((e) => e.op === "present").length, 0);
  assert.ok(f.log.every((e) => e.fb === null), "flash frames draw straight to the canvas");
  assert.equal(h.r.panStats.bypassed, 1);
  // Without the overlay the same upload is just an invalidation.
  assert.equal(h.draw(h.at(4, 0)).miss, "upload");
  assert.equal(h.draw(h.at(5, 0)).kind, "pan");
  h.r.dispose();

  // Default renderers (MapLibre mirror, tests, benchmarks) never allocate a ring.
  const legacy = setup({ panCache: false });
  for (let i = 0; i < 4; i++) {
    const frame = legacy.draw(legacy.at(i, 0));
    assert.equal(frame.kind, "direct");
    assert.equal(frame.shaded, 64 * 48);
  }
  assert.equal(legacy.r.panCacheBytes, 0);
  assert.equal(legacy.r.panTelemetry().panCache, 0);
  assert.equal([...legacy.g.live].filter((o) => o.kind === "Framebuffer").length, 0);
  legacy.r.dispose();
  const programsOff = new NativeRenderer(gpu().gl, () => null, { tested: true, gpuBudgetBytes: 1 << 25 },
    new GpuLedger(), { programs: false, panCache: true });
  assert.equal(programsOff.pan.enabled, false);
});

test("mosaic painters pan through the ring; settling and a new view's underlays invalidate it", () => {
  const h = setup({ scene: { mosaic: true } });
  h.draw(h.at(0, 0));
  h.draw(h.at(1, 0));
  // setup's commit() settled the mosaic: fine tiles only, and pans reuse the ring.
  assert.equal(h.r.drawTiles.length, 6);
  const f = h.draw(h.at(2, 0));
  assert.equal(f.kind, "pan");
  assert.ok(f.log.filter((e) => e.op === "draw").every((e) => e.tile.fmt === "R32UI"));
  // A new view un-settles the mosaic: its underlays draw again beneath the cached view.
  h.r.manifest(h.s.bytes);
  assert.equal(h.r.drawTiles.length, 12);
  assert.equal(h.draw(h.at(3, 0)).miss, "drawList");
  assert.equal(h.draw(h.at(4, 0)).kind, "pan");
  // Settling hides them again: the cached underlay pixels are stale.
  h.r.commit();
  assert.equal(h.draw(h.at(5, 0)).miss, "drawList");
  h.r.dispose();
  assert.equal(h.g.live.size, 0);
});

test("the display cap clips exposed strips: rows beyond ±CAP are cleared, never shaded", () => {
  // Tiles hang down from the north edge of the cap. The view straddles it.
  const W = 48, H = 40;
  const h = setup({ W, H, scene: { origin: [0, CAP], cols: 3, rows: 3 }, base: [4, CAP - 30, 28, CAP + 10] });
  h.prime();
  // Cap rows of the view: pixel centers with y < CAP.
  const capRows = (bounds) => Math.ceil((CAP - bounds[1]) * H / (bounds[3] - bounds[1]) - 0.5);
  let ky = 0;
  for (const dy of [3, -5, 4, 6, -8, -10, 12]) {
    ky += dy;
    const f = h.draw(h.at(2, ky));
    assertPanFrame(h, f, 0, dy, 2, ky);
    const top = capRows(f.bounds), oy = mod(ky, H);
    // No shaded ring texel maps back to a view row at or above the cap edge.
    for (const d of f.log.filter((e) => e.op === "draw")) {
      for (const cell of regionCells([d.region])) {
        const row = mod(Number(cell.split(",")[1]) - oy, H);
        assert.ok(row < top, `shaded view row ${row} beyond the cap edge ${top}`);
      }
    }
    // Strips entirely beyond the cap are cleared to the background without a draw.
    if (dy > 0 && H - dy >= top) assert.equal(f.log.filter((e) => e.op === "draw").length, 0);
  }
  h.r.dispose();
});

test("GpuLedger counts the ring and tiles always win under a 32 MiB mobile cap", () => {
  const cap = 32 * 1024 * 1024;
  // An 1170 × 2532 phone drawable: the ring alone is 11.3 MiB.
  const W = 1170, H = 2532;
  const h = setup({ W, H, cap, scene: { cols: 2, rows: 1, size: 64 }, base: [0, -64, 1170 / 40, -64 + 2532 / 40] });
  h.r.draw(h.at(0, 0), W, H, false);
  h.r.draw(h.at(1, 0), W, H, false);
  assert.equal(h.r.panCacheBytes, W * H * 4);
  assert.equal(h.r.gpuBytes, h.g.bytes, "ledger equals live GL bytes, ring included");
  assert.ok(h.g.peak <= cap);
  // Install 24 MiB of tiles: they fit only without the ring, so it goes first.
  const big = buildScene({ cols: 6, rows: 1, size: 1022, cells: 1 });
  h.r.manifest(big.bytes);
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal(h.r.panStats.budgetEvictions, 1);
  assert.equal(h.r.visible.filter(Boolean).length, 6, "no tile skipped for the ring");
  assert.equal(h.r.gpuBytes, h.g.bytes);
  assert.ok(h.g.peak <= cap, `peak ${h.g.peak}`);
  // While tiles fill the budget, pans draw the legacy way instead of allocating it.
  const f = h.r.draw(h.at(2, 0), W, H, false);
  assert.equal(f.kind, "direct");
  assert.equal(f.miss, "budget");
  assert.equal(h.r.panCacheBytes, 0);
  // Tiles leave: the next pan gets the ring back.
  h.r.manifest(h.s.bytes);
  h.r.trim(h.at(2, 0));
  h.r.draw(h.at(3, 0), W, H, false);
  assert.equal(h.r.panCacheBytes, W * H * 4);
  assert.ok(h.g.peak <= cap);
  // Tiles that cannot fit even without the ring: the ring is freed before the error.
  assert.throws(() => h.r.manifest(buildScene({ cols: 9, rows: 1, size: 1022, cells: 1 }).bytes), NativeBudgetError);
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal(h.r.gpuBytes, h.g.bytes);
  // Background trim releases the ring too.
  h.r.manifest(h.s.bytes);
  h.r.draw(h.at(4, 0), W, H, false);
  h.r.draw(h.at(5, 0), W, H, false);
  assert.equal(h.r.panCacheBytes, W * H * 4);
  h.r.trim(h.at(5, 0));
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal(h.r.gpuBytes, h.g.bytes);
  h.r.dispose();
  assert.equal(h.g.live.size, 0);
  assert.equal(h.g.bytes, 0);
  assert.equal(h.r.gpuBytes, 0);
});

test("dispose, five context losses and an incomplete FBO leak no WebGL objects", () => {
  for (let cycle = 1; cycle <= 5; cycle++) {
    const fault = {};
    const h = setup({ fault });
    h.prime();
    assert.equal([...h.g.live].filter((o) => o.kind === "Framebuffer").length, 1);
    fault.lost = true;
    const f = h.draw(h.at(3, 0));
    assert.equal(f.miss, "contextLost");
    assert.equal(h.r.panCacheBytes, 0);
    h.r.dispose();
    assert.equal(h.g.live.size, 0, "cycle " + cycle);
    assert.equal(h.g.bytes, 0);
    assert.equal(h.r.gpuBytes, 0);
  }
  // A driver that rejects the ring FBO keeps drawing the legacy way, permanently.
  const fault = {};
  const h = setup({ fault });
  fault.incomplete = true;
  h.draw(h.at(0, 0));
  const f = h.draw(h.at(1, 0));
  assert.equal(f.kind, "direct");
  assert.equal(f.miss, "failed");
  assert.equal(h.draw(h.at(2, 0)).miss, "failed");
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal([...h.g.live].filter((o) => o.kind === "Framebuffer").length, 0);
  h.r.dispose();
  assert.equal(h.g.live.size, 0);
});

// ---------------------------------------------------------------------------
// The real worker (dist/, release WASM) on the mock GL: proof counters, lifecycle.
const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const haveDist = existsSync(workerUrl) && existsSync(new URL("../wasm/rg_wasm.wasm", workerUrl));
const query = (compileFormula) => ({ type: "nativeTiles3857", sources: ["https://test.invalid/seam.tif"],
  irBytes: compileFormula("b0", { b0: 0 }), bounds: [1016, 1952, 1048, 1984], width: 192, height: 192, dpr: 1,
  arenaBytes: 1 << 24, bandRows: 4, vmin: 0, vmax: 255, rampKind: 0, resample: 1, mesh: false });

async function worker(t) {
  const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", workerUrl));
  const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
  const g = gpu(), events = [], frames = new Map();
  let serial = 0;
  const scope = { location: workerUrl, postMessage: (e) => events.push(structuredClone(e)) };
  const canvas = new EventTarget();
  let w = 1, height = 1, drawable = 0;
  const resized = () => {
    const next = 8 * w * height;
    g.bytes += next - drawable;
    drawable = next;
    g.peak = Math.max(g.peak, g.bytes);
  };
  Object.defineProperties(canvas, {
    width: { get: () => w, set: (n) => { w = n; resized(); } },
    height: { get: () => height, set: (n) => { height = n; resized(); } },
  });
  canvas.getContext = () => g.gl;
  const saved = {};
  for (const [key, value] of Object.entries({ self: scope,
    requestAnimationFrame(fn) { frames.set(++serial, fn); return serial; },
    cancelAnimationFrame(id) { frames.delete(id); } })) {
    saved[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { value, configurable: true });
  }
  const lose = () => {
    g.bytes -= drawable;
    drawable = 0;
    canvas.dispatchEvent(new Event("webglcontextlost", { cancelable: true }));
  };
  t.after(() => {
    lose();
    for (const [key, d] of Object.entries(saved)) {
      if (d) Object.defineProperty(globalThis, key, d);
      else delete globalThis[key];
    }
  });
  t.mock.method(performance, "now", () => g.now);
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (!options?.headers?.Range) return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    const [, a, b] = options.headers.Range.match(/bytes=(\d+)-(\d+)/);
    const start = +a, end = Math.min(+b + 1, tiff.length);
    return new Response(tiff.subarray(start, end), { status: 206,
      headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` } });
  });
  await import(workerUrl.href + "?pan=" + encodeURIComponent(t.name));
  const send = (msg) => scope.onmessage({ data: msg });
  const frame = () => {
    const copy = [...frames.values()];
    frames.clear();
    g.now += 16;
    for (const fn of copy) fn(g.now);
  };
  const count = (type) => events.filter((e) => e.type === type).length;
  const until = async (predicate) => {
    for (let i = 0; i < 500 && !predicate(); i++) { await flush(); frame(); }
    assert.ok(predicate(), JSON.stringify(events.slice(-3)));
    assert.deepEqual(events.filter((e) => e.type === "error" || e.type === "renderError"), []);
  };
  const counters = async () => {
    await send({ type: "readPixels" });
    return events.at(-1).counters;
  };
  await send({ type: "init", canvas, deviceProfile: { deviceMemory: 2, mobile: true }, testHooks: true });
  return { g, events, send, frame, count, until, counters, lose,
    restore: () => canvas.dispatchEvent(new Event("webglcontextrestored")) };
}

test("worker proof counters: resident pans blit, save >85% shading; trim and 5 losses free the ring",
  { skip: !haveDist && "run scripts/build-pages.sh first" }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t);
    const q = query(compileFormula);
    const ring = () => [...h.g.live].filter((o) => o.kind === "Texture" && o.fmt === "RGBA8" && o.w === 192);
    const pan = async (n) => {
      // 0.5 world units = 3 drawable pixels at 6 px/unit; alternate directions.
      for (let i = 0; i < n; i++) {
        const dx = [0.5, 0.5, -0.5, 0.5][i % 4], dy = [0, 0.5, 0, -1 / 3][i % 4];
        q.bounds = [q.bounds[0] + dx, q.bounds[1] + dy, q.bounds[2] + dx, q.bounds[3] + dy];
        await h.send({ type: "camera", bounds: q.bounds });
        h.frame();
      }
    };
    // A warm resubmission can finish synchronously: count completed runs before each trigger.
    let done = h.count("done");
    await h.send(q);
    for (let cycle = 0; cycle <= 5; cycle++) {
      await h.until(() => h.count("done") > done);
      const before = await h.counters();
      const shadedBefore = h.g.shaded;
      await pan(24);
      const p = await h.counters();
      assert.equal(p.panCache, 1);
      assert.ok(p.panBlits - before.panBlits >= 22, `pan blits ${p.panBlits - before.panBlits}`);
      const saved = 1 - (p.panShadedPx - before.panShadedPx) / (p.panPx - before.panPx);
      assert.ok(saved > 0.85 && saved < 0.99, String(saved));
      assert.equal(p.panCacheBytes, 192 * 192 * 4);
      assert.equal(p.gpuBytes, h.g.bytes, "the worker ledger includes the ring");
      assert.equal(ring().length, 1);
      // The mock's independent per-draw coverage agrees: far less than 24 full views.
      assert.ok(h.g.shaded - shadedBefore < 0.5 * 24 * 192 * 192, String(h.g.shaded - shadedBefore));
      if (cycle === 0) {
        t.diagnostic(`worker: ${p.panBlits} pan blits, ${p.fullDraws} full draws, ` +
          `panSavedRatio ${saved.toFixed(4)}, ring ${p.panCacheBytes} B`);
        // Background trim releases the ring with the offscreen tiles.
        await h.send({ type: "visibility", hidden: true });
        assert.equal(ring().length, 0);
        done = h.count("done");
        await h.send({ type: "visibility", hidden: false });
        await h.until(() => h.count("done") > done);
        assert.equal((await h.counters()).panCacheBytes, 0, "the ring waits for the next pan");
        await pan(4);
        assert.equal(ring().length, 1);
        // The mesh overlay toggle invalidates; the ring serves pans again afterwards.
        const blits = (await h.counters()).panBlits;
        await h.send({ type: "mesh", enabled: true });
        h.frame();
        await pan(3);
        await h.send({ type: "mesh", enabled: false });
        h.frame();
        await pan(3);
        assert.ok((await h.counters()).panBlits > blits);
      }
      if (cycle === 5) break;
      done = h.count("done");
      h.lose();
      assert.equal(h.g.live.size, 0, "context loss leaks nothing, ring included");
      assert.equal(h.g.bytes, 0);
      h.restore();
      assert.equal(h.count("restored"), cycle + 1);
    }
  });

// ---------------------------------------------------------------------------
// SwiftShader pixel oracle. Runs in the page: every cached frame is compared with the
// previous cached frame and with a cold draw by a renderer without a pan cache.
async function panOracle(glNativeUrl, buildScene, rampLut) {
  const { NativeRenderer, createTexture } = await import(glNativeUrl);
  const CAP = Math.PI * 6378137;
  const canvas = document.createElement("canvas");
  document.body.append(canvas);
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false,
    preserveDrawingBuffer: true });
  const tex = (f, w, h) => createTexture(gl, f, w, h);
  const make = (panCache, scene) => {
    const r = new NativeRenderer(gl, tex, undefined, undefined, { panCache });
    r.layer("src", "b0");
    r.style(0, 140, true, rampLut(), false);
    r.manifest(scene.bytes);
    for (const [desc, values] of scene.strips) r.upload(desc, values);
    r.commit();
    return r;
  };
  const read = (W, H) => {
    const px = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  };
  const report = { frames: 0, pans: 0, full: 0, direct: 0, compared: 0, mismatched: 0, errors: 0, coldVariance: 0,
    maxDiff: 0, scenarios: {} };
  async function scenario(name, { scene, W, H, base, pw, ph, steps, mesh = false, wait = 0 }) {
    canvas.width = W;
    canvas.height = H;
    const cached = make(true, scene), cold = make(false, scene);
    if (wait) await new Promise((r) => setTimeout(r, wait));
    const at = (x, y) => [base[0] + x * pw, base[1] + y * ph, base[0] + W * pw + x * pw, base[1] + H * ph + y * ph];
    let x = 0, y = 0, prev = null;
    const stats = { frames: 0, pans: 0, mismatched: 0, errors: 0, coldVariance: 0, maxDiff: 0, nonBg: 0 };
    for (const [dx, dy] of [[0, 0], ...steps]) {
      x += dx;
      y += dy;
      const bounds = at(x, y);
      const f = cached.draw(bounds, W, H, mesh);
      const kind = f.kind;
      const a = read(W, H);
      cold.draw(bounds, W, H, mesh);
      const b = read(W, H);
      stats.frames++;
      if (kind === "pan") stats.pans++;
      report[kind === "pan" ? "pans" : kind === "full" ? "full" : "direct"]++;
      // Exactness, frame by frame. Full frames equal the cold draw. Pan frames copy every
      // retained pixel bit for bit from the previous frame shifted by the whole-pixel
      // step, and shade every exposed pixel exactly as the cold draw at this camera. By
      // induction each cached pixel equals a cold draw at the camera that shaded it,
      // moved by whole pixels: no resampling (blur) and no position error (drift).
      const pan = kind === "pan" && prev;
      const fresh = (i, j) => !pan || i + dx < 0 || i + dx >= W || j + dy < 0 || j + dy >= H;
      for (let j = 0; j < H; j++) {
        for (let i = 0; i < W; i++) {
          const p = 4 * (j * W + i), d = Math.max(Math.abs(a[p] - b[p]), Math.abs(a[p + 1] - b[p + 1]),
            Math.abs(a[p + 2] - b[p + 2]));
          stats.maxDiff = Math.max(stats.maxDiff, d);
          if (d) stats.mismatched++;
          if (b[p] !== 11 || b[p + 1] !== 15 || b[p + 2] !== 23) stats.nonBg++;
          const where = [name, stats.frames, kind, i, j];
          if (fresh(i, j)) {
            // Shaded this frame: identical to the cold draw. (Overlay frames blend the
            // mesh over the ring, so they compare whole frames against the cold draw.)
            if (d) { stats.errors++; (report.errorDetail ??= []).push([...where, "shaded"]); }
            continue;
          }
          const q = 4 * ((j + dy) * W + i + dx);
          if (!mesh && (a[p] !== prev.a[q] || a[p + 1] !== prev.a[q + 1] || a[p + 2] !== prev.a[q + 2])) {
            stats.errors++;
            (report.errorDetail ??= []).push([...where, "copy"]);
          }
          if (mesh && d) { stats.errors++; (report.errorDetail ??= []).push([...where, "overlay"]); }
          // Control: the legacy renderer itself under the same whole-pixel translation.
          if (b[p] !== prev.b[q] || b[p + 1] !== prev.b[q + 1] || b[p + 2] !== prev.b[q + 2]) stats.coldVariance++;
        }
      }
      prev = { a, b };
      report.compared += W * H;
    }
    if (gl.getError() !== gl.NO_ERROR) throw Error(name + ": GL error");
    stats.savedRatio = cached.panTelemetry().panSavedRatio;
    report.frames += stats.frames;
    report.mismatched += stats.mismatched;
    report.errors += stats.errors;
    report.coldVariance += stats.coldVariance;
    report.maxDiff = Math.max(report.maxDiff, stats.maxDiff);
    report.scenarios[name] = stats;
    cached.dispose();
    cold.dispose();
  }
  // Integer, diagonal, back-and-forth, sub-pixel and jump drags.
  const drags = [[1, 0], [3, 0], [0, 2], [-5, 4], [7, 0], [-7, 0], [1, -1], [-1, 1], [1.3, 0], [2, 0],
    [0.5, 0.5], [-3, -2], [4, 4], [0, -0.25], [2, 3], [-2, -3], [9, -6], [200, 0], [-4, 1], [3, 3],
    [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]];
  const warped = buildScene({ cols: 4, rows: 3, size: 32, cells: 4, pitch: 1, origin: [1000, 2000], warp: 1 });
  // Minified footprints (anisotropic integral) and magnified ones (centre bilinear).
  await scenario("minified", { scene: warped, W: 160, H: 120, base: [1004, 1925], pw: 0.73, ph: 0.61, steps: drags });
  await scenario("magnified", { scene: warped, W: 160, H: 120, base: [1030, 1960], pw: 0.29, ph: 0.29, steps: drags });
  // The view straddles the north cap edge; vertical drags cross it both ways.
  const polar = buildScene({ cols: 4, rows: 3, size: 32, cells: 4, pitch: 0.75, origin: [0, CAP], warp: 0.5 });
  await scenario("cap", { scene: polar, W: 128, H: 96, base: [5, CAP - 40], pw: 0.6, ph: 0.6,
    steps: [[0, 3], [0, 5], [0, -9], [0, 12], [2, -4], [0, 30], [0, -40], [1.5, 0], [0, 6], [-3, -3]] });
  // Tiles at the west edge of the world, seen through their +1 world copy east of x = CAP.
  const seam = buildScene({ cols: 4, rows: 2, size: 32, cells: 4, pitch: 0.8, origin: [-CAP, 100], warp: 0.5 });
  await scenario("antimeridian", { scene: seam, W: 128, H: 96, base: [CAP - 60, 40], pw: 0.7, ph: 0.5,
    steps: [[4, 0], [6, 0], [8, 1], [-5, 0], [10, -2], [0.75, 0], [12, 0], [-30, 0], [3, 3], [20, 0]] });
  // The mesh overlay over the ring, once the strip flash has faded.
  await scenario("overlay", { scene: warped, W: 160, H: 120, base: [1004, 1925], pw: 0.73, ph: 0.61, mesh: true,
    wait: 350, steps: drags.slice(0, 10) });

  // Frame time, synchronised with a 1-pixel readback: ring pans vs cold full draws.
  const W = 960, H = 720;
  canvas.width = W;
  canvas.height = H;
  const big = buildScene({ cols: 6, rows: 4, size: 32, cells: 8, pitch: 1, origin: [1000, 2000], warp: 1 });
  const cached = make(true, big), cold = make(false, big);
  const pixel = new Uint8Array(4), pw = 0.2;
  const at = (x) => [1000 + x * pw, 1870, 1000 + (W + x) * pw, 1870 + H * pw];
  const time = (fn) => {
    const t0 = performance.now();
    fn();
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    return performance.now() - t0;
  };
  const panMs = [], fullMs = [];
  cached.draw(at(0), W, H, false);
  cached.draw(at(1), W, H, false);
  for (let i = 0; i < 12; i++) {
    panMs.push(time(() => cached.draw(at(2 + 3 * i), W, H, false)));
    fullMs.push(time(() => cold.draw(at(2 + 3 * i), W, H, false)));
  }
  const median = (v) => v.toSorted((p, q) => p - q)[v.length >> 1];
  report.timing = { W, H, panMs: median(panMs), fullMs: median(fullMs) };
  report.timing.speedup = report.timing.fullMs / report.timing.panMs;
  cached.dispose();
  cold.dispose();
  return report;
}

test("SwiftShader WebGL2: ring pans copy retained pixels exactly and shade strips bit-identical to a cold draw",
  { timeout: 120000 }, async (t) => {
    const shells = process.platform === "darwin" ? await Array.fromAsync(glob(join(homedir(),
      "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))) : [];
    const chrome = process.env.CHROME_BIN ?? [...shells.sort().reverse(), "/usr/bin/google-chrome", "/usr/bin/chromium",
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
    if (!chrome) return t.skip("Set CHROME_BIN to run the WebGL2 pixel oracle");
    const release = await acquireChromeLock();
    const dir = await mkdtemp(join(tmpdir(), "rg-pan-"));
    let browser, closed;
    t.after(async () => {
      browser?.kill();
      await closed;
      await rm(dir, { recursive: true, force: true, maxRetries: 4 });
      await release();
    });
    const page = join(dir, "pan.html");
    await writeFile(page, `<script type="module">
      try {
        const report = await (${panOracle.toString()})(${JSON.stringify(new URL("../host/gl_native.js", import.meta.url).href)},
          ${buildScene.toString()}, ${rampLut.toString()});
        console.log("RG_PAN_RESULT " + JSON.stringify(report));
      } catch (err) {
        console.log("RG_PAN_RESULT " + JSON.stringify({ error: String(err.stack ?? err) }));
      }
      </script>`);
    const processFlags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
    browser = spawn(chrome, ["--headless", "--no-sandbox", ...processFlags, "--disable-gpu-compositing", "--use-gl=angle",
      "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files", "--enable-logging=stderr",
      "--disable-background-networking", "--disable-dev-shm-usage", "--user-data-dir=" + join(dir, "profile"),
      pathToFileURL(page).href], { stdio: ["ignore", "ignore", "pipe"] });
    closed = new Promise((resolve) => browser.once("close", resolve));
    for await (const line of createInterface({ input: browser.stderr })) {
      const match = line.match(/RG_PAN_RESULT (\{.*\})", source:/);
      if (!match) continue;
      const r = JSON.parse(match[1]);
      assert.ok(!r.error, r.error);
      t.diagnostic("SwiftShader pan oracle " + JSON.stringify(r));
      // Zero blur, zero drift: exact copies, exact strips, exact full frames.
      assert.equal(r.errors, 0, JSON.stringify(r.errorDetail?.slice(0, 8)));
      // Against a cold draw at the final camera, a carried pixel can differ only where
      // the legacy renderer is not itself invariant under whole-pixel translation
      // (float32 vertex snapping relative to the camera): rare isolated pixels.
      assert.ok(r.mismatched <= 1e-4 * r.compared, `${r.mismatched} of ${r.compared}`);
      assert.ok(r.compared > 1e6);
      for (const [name, s] of Object.entries(r.scenarios)) {
        assert.ok(s.nonBg > s.frames * 100, name + " drew imagery");
        assert.ok(s.pans >= s.frames / 2, `${name}: ${s.pans} of ${s.frames} frames used the ring`);
        assert.ok(s.savedRatio > 0.85, `${name}: saved ${s.savedRatio}`);
      }
      assert.ok(r.timing.panMs < r.timing.fullMs, JSON.stringify(r.timing));
      return;
    }
    assert.fail("Chrome exited before reporting the pan-cache pixel comparison");
  });
