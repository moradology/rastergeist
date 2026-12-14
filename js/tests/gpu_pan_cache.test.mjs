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
import { GpuLedger, NativeRenderer, createTexture } from "../host/gl_native.js";

import { PagedFixture, V4, encodeV4, takeSeq } from "./paged_harness.mjs";

// Reinstall the same plan as a new Rust transaction.
function resequence(bytes) {
  const copy=bytes.slice();
  new DataView(copy.buffer).setUint32(4,takeSeq(),true);
  return copy;
}

const CAP = Math.PI * 6378137;
const EPS = 2 ** -12;

// Single-view manifest + R32UI strips for a cols × rows grid of size² tiles. Texel
// (gx, gy) sits at origin + [gx, -gy] * pitch plus a smooth warp, so every mesh is
// curved and neighbours share their edge vertices exactly. `mosaic` emits a v2 mosaic
// manifest (one scene) whose every tile also has a level-1 underlay twin. Self-contained:
// the browser oracle evaluates its source.
function buildScene({ cols = 3, rows = 2, size = 16, cells = 2, pitch = 1, origin = [0, 0], warp = 0, holes = true,
  mosaic = false, rgba = false, values: texels = true }) {
  const w=cols*size, h=rows*size;
  const value=(x,y) => {
    const v=70+40*Math.sin(x*.31)*Math.cos(y*.23)+((x+y)&1)*18;
    if (holes && (x*7+y*13)%41===0) return null;
    return rgba ? [v,(v*5)&255,255-v,255] : v;
  };
  const pageLog2=Math.min(8,Math.max(3,Math.floor(Math.log2(size))));
  const f=new PagedFixture({origin,res:pitch,rgba,pageLog2,
    levels:[{ifd:0,dims:[w,h],tile:[size,size],value}],cells:cells*Math.max(cols,rows)});
  const scene=f.scene();
  const b=[Infinity,Infinity,-Infinity,-Infinity];
  for (let i=0;i<scene.vertices.length;i+=6) {
    const [u,v]=scene.vertices.slice(i+4,i+6);
    const xy=[pitch*(u+warp*Math.sin(v*.11)*3),-pitch*(v+warp*Math.sin(u*.07)*2)];
    for(let j=0;j<2;j++) {
      const hi=Math.fround(xy[j]);
      scene.vertices[i+j]=hi;scene.vertices[i+j+2]=xy[j]-hi;
      b[j]=Math.min(b[j],xy[j]);b[j+2]=Math.max(b[j+2],xy[j]);
    }
  }
  scene.bounds=b;
  const bytes=encodeV4({seq:takeSeq(),flags:4+(rgba?2:0)+(mosaic?1:0),scene,
    commands:[f.poolCommand(),...f.windowCommands(),...f.mapCommands(0)]});
  const strips=texels?f.tiles(0).map(([tx,ty])=>f.strip(0,tx,ty)):[];
  return {bytes, strips, scene, flags: 4+(rgba?2:0)+(mosaic?1:0)};
}

function updateScene(fixture, commands = [], scene = fixture.scene) {
  return encodeV4({seq: takeSeq(), flags: fixture.flags, scene, commands});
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
  r.manifest(resequence(s.bytes));
  for (const [desc, values] of s.strips) r.upload(desc, values);
  r.commit();
  const pw = (base[2] - base[0]) / W, ph = (base[3] - base[1]) / H;
  const at = (dx, dy) => [base[0] + dx * pw, base[1] + dy * ph, base[2] + dx * pw, base[3] + dy * ph];
  const draw = (bounds, mesh = false, exact = false) => {
    g.log = [];
    const f = r.draw(bounds, W, H, mesh, exact);
    return { kind: f.kind, miss: f.miss, shaded: f.shadedPx, bounds: [...f.bounds], log: g.log, flashing: f.flashing,
      snapped: f.snapped };
  };
  // The first frame draws directly (no ring yet), the first pan allocates and fills
  // the ring, the second pan is the first ring shift.
  const prime = () => {
    assert.equal(draw(at(0, 0)).miss, "idle");
    assert.equal(draw(at(1, 0)).kind, "full");
    assert.equal(draw(at(2, 0)).kind, "pan");
  };
  return { g, gl, r, s, at, draw, prime, W, H, pw, ph, fault };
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
  const t = h.r.panTelemetry(), stats = h.r.panStats;
  assert.equal(t.panBlits, steps.length + 1);
  assert.equal(stats.panShadedPx, 48 + shaded); // prime's 1-pixel pan (one column), then the steps
  assert.equal(t.panCacheBytes, 64 * 48 * 4);
  // All frames: one direct and one full draw (2 × 3072 px) plus the pans' strips.
  assert.equal(t.panSavedRatio, 1 - (2 * 3072 + 48 + shaded) / (3072 * (steps.length + 3)));
  assert.deepEqual(Object.keys(t).sort(), ["fullDraws", "panBlits", "panBudgetEvictions", "panCacheBytes",
    "panInvalidations", "panSavedRatio", "panSubpixelSnaps"]);
  h.r.dispose();
  small.r.dispose();
  assert.equal(h.g.live.size, 0);
});

test("steady 2-4 px drags save 85-99% of fragment shading", () => {
  const h = setup({ W: 256, H: 192, base: [0, -32, 48, 4] });
  h.prime();
  let kx = 2, ky = 0;
  const before = { ...h.r.panStats };
  for (let i = 0; i < 40; i++) {
    const dx = [2, 3, -4, 1][i % 4], dy = [1, -2, 0, 3][i % 4];
    kx += dx;
    ky += dy;
    assertPanFrame(h, h.draw(h.at(kx, ky)), dx, dy, kx, ky);
  }
  const t = h.r.panStats;
  const saved = 1 - (t.panShadedPx - before.panShadedPx) / (t.panPx - before.panPx);
  assert.ok(saved >= 0.85 && saved <= 0.99, String(saved));
  assert.equal(t.panBlits - before.panBlits, 40);
  assert.equal(t.fullDraws, before.fullDraws);
  h.r.dispose();
});

test("20 drags (fractional, diagonal, back-and-forth) snap to the anchor lattice and never drift", () => {
  const h = setup();
  h.prime();
  // Each request carries 1e-4 px of float noise in the same direction. Accumulating
  // shifts would drift 20 × 1e-4 px; the anchor lattice keeps every frame on the
  // exact integer lattice, at most half a pixel from its own request.
  const noise = 1e-4;
  const steps = [[1, 0], [0, 1], [1, 1], [-1, -1], [2, -1], [-2, 1], [3, 3], [-3, -3], [1.3, 0], [2, 0],
    [-2, 0], [0.5, 0.5], [1, 1], [4, -2], [-4, 2], [0, -0.25], [0, 3], [5, 0], [-5, 0], [1, 2]];
  // prime() anchored the lattice at pixel (1, 0) without noise.
  let x = 2, y = 0;
  for (const [dx, dy] of steps) {
    x += dx;
    y += dy;
    const req = h.at(x + noise, y + noise);
    const f = h.draw(req);
    assert.equal(f.kind, "pan", `${dx},${dy}`);
    // The anchor camera shifted by whole pixels: the request rounded onto the lattice.
    const kx = Math.round(x + noise - 1), ky = Math.round(y + noise);
    const lattice = h.at(1 + kx, ky);
    const off = Math.max(Math.abs(x + noise - 1 - kx), Math.abs(y + noise - ky));
    assert.equal(f.snapped, true, "1e-4 px noise is off the exact anchor lattice");
    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(f.bounds[i] - lattice[i]) <= 1e-12 * Math.max(1, Math.abs(lattice[i])));
      // The offset is this request's own rounding, never an accumulated one.
      assert.ok(Math.abs(Math.abs(f.bounds[i] - req[i]) / h.pw - (i % 2 ? Math.abs(y + noise - ky) : Math.abs(x + noise - 1 - kx))) < 1e-9);
      assert.ok(Math.abs(f.bounds[i] - req[i]) / h.pw <= 0.5);
    }
  }
  assert.equal(h.r.panStats.fullDraws, 2, "only prime's direct and full draws");
  assert.ok(h.r.panStats.subpixelSnaps >= 10);
  // Settling on the last (fractional) camera: one exact full draw re-anchors there.
  const last = h.at(x + noise, y + noise), settled = h.draw(last, false, true);
  assert.equal(settled.kind, "full");
  assert.equal(settled.miss, "settle");
  assert.deepEqual(settled.bounds, last);
  assert.equal(settled.snapped, false);
  // A settle request on a lattice camera needs no redraw.
  const next = h.at(x + noise + 2, y + noise), exact = h.draw(next, false, true);
  assert.equal(exact.kind, "pan");
  assert.equal(exact.snapped, false);
  h.r.dispose();
});

test("1.3 px/frame and 2.7 px/frame diagonal drags: >= 95% ring blits, then one exact settle", () => {
  for (const [vx, vy] of [[1.3, 0], [2.7, -2.7], [-0.4, 0.3]]) {
    const h = setup({ W: 128, H: 96, base: [4, -30, 28, -12] });
    h.prime();
    const before = { ...h.r.panStats };
    let x = 2, y = 0, frames = 0, worst = 0;
    for (let i = 0; i < 25; i++) {
      x += vx;
      y += vy;
      const req = h.at(x, y), f = h.draw(req);
      frames++;
      assert.equal(f.kind, "pan", `${vx},${vy} frame ${i}: ${f.miss}`);
      // Whole-pixel offsets from the anchor (pixel 1, 0) only: the ring is never resampled.
      const anchor = h.at(1, 0);
      for (let k = 0; k < 4; k++) {
        const px = (f.bounds[k] - anchor[k]) / (k % 2 ? h.ph : h.pw);
        assert.ok(Math.abs(px - Math.round(px)) < 1e-6, String(px));
      }
      worst = Math.max(worst, ...f.bounds.map((v, k) => Math.abs(v - req[k]) / (k % 2 ? h.ph : h.pw)));
    }
    const t = h.r.panStats;
    const hits = (t.panBlits - before.panBlits) / frames;
    assert.ok(hits >= 0.95, `${vx},${vy}: ${hits}`);
    assert.ok(worst <= 0.5 + 1e-9, String(worst));
    assert.ok(t.subpixelSnaps - before.subpixelSnaps >= frames * 0.6);
    const saved = 1 - (t.panShadedPx - before.panShadedPx) / (t.panPx - before.panPx);
    assert.ok(saved > 0.9, String(saved));
    // Motion stops: the settle frame draws the exact camera, and panning resumes from it.
    const req = h.at(x, y), settled = h.draw(req, false, true);
    assert.equal(settled.miss, "settle");
    assert.deepEqual(settled.bounds, req);
    // Even a sub-half-pixel move resumes on the ring (a cheap present), never a repaint.
    const resume = h.draw(h.at(x + vx, y + vy));
    assert.equal(resume.kind, "pan");
    assert.equal(resume.shaded, Math.abs(vx) < 0.5 && Math.abs(vy) < 0.5 ? 0 : resume.shaded);
    h.r.dispose();
  }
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
      h.r.manifest(updateScene(h.s, [[V4.EVICT,1], [V4.MAP,0,1,0,1]]));
      const [desc, values] = h.s.strips[1];
      h.r.upload(desc, values);
    },
    clear: (h) => { h.r.clear(); },
    quality: (h) => { h.r.maxTaps = 12; },
    meshOverlay: (h) => {
      for (const scene of h.r.pagedScenes) scene.flash = null; // the upload flash has faded
      return h.draw(h.at(3, 0), true);
    },
    // Switching to mosaic mode stales the single-view tiles (Rust's CLEAR_LAYER drops them).
    scenes: (h) => { h.r.setScenes(["a"]); },
    layer: (h) => { h.r.layer("src", "b1"); },
    drawList: (h) => {
      h.r.manifest(updateScene(h.s, [], {...h.s.scene, lodBias: 1}));

    },
  };
  for (const [name, change] of Object.entries(cases)) {
    const h = setup();
    h.prime();
    const first = change(h);
    const reason = { upload: "page", drawList: "pages", scenes: "layer", palette: "style", resample: "style", discrete: "style" }[name] ?? name;
    const f = first ?? h.draw(h.at(3, 0));
    // clear() frees the ring and leaves nothing to draw: the next pan allocates no new one.
    assert.equal(f.kind, name === "clear" ? "direct" : "full", name);
    assert.equal(f.miss, name === "clear" ? "empty" : reason, name);
    if (name === "clear") assert.equal(h.r.panCacheBytes, 0, name);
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
  h.r.manifest(updateScene(h.s, [[V4.EVICT,0], [V4.MAP,0,0,0,0]]));
  h.r.upload(desc, values);
  assert.equal(h.draw(h.at(3, 0)).miss, "page");
  assert.equal(h.draw(h.at(4, 0)).kind, "pan");
  h.r.commit();
  assert.equal(h.draw(h.at(5, 0)).kind, "pan");
  // Resize replaces the ring at the new size on that very frame, so the first pan
  // after it is already a blit.
  const resized = h.r.draw(h.at(6, 0), 32, 48, false);
  assert.equal(resized.kind, "full");
  assert.equal(resized.miss, "resize");
  assert.equal(h.r.panCacheBytes, 32 * 48 * 4);
  // At half the width a drawable pixel spans two of `at`'s 64-wide steps.
  assert.equal(h.r.draw(h.at(8, 0), 32, 48, false).kind, "pan");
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
    () => h.r.manifest(updateScene(h.s)),
    () => h.r.commit(),
    () => h.r.setScenes(null),
    () => h.r.layer("src", "b0"),
    // An offscreen tile is evicted.
    () => {
      const before = h.r.panStats.invalidations;
      h.r.manifest(updateScene(h.s, [[V4.EVICT,5]]));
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
  h.r.manifest(updateScene(h.s, [[V4.EVICT,0], [V4.MAP,0,0,0,0]]));
  h.r.upload(desc, values);
  const f = h.draw(h.at(3, 0), true);
  assert.equal(f.kind, "full");
  assert.ok(f.flashing);
  assert.equal(f.log.filter(e => e.op === "present").length, 1);
  // Overlay flashes use the presented framebuffer and leave the cached data untouched.
  assert.equal(h.draw(h.at(4, 0), true).kind, "pan");
  h.r.dispose();

  // Default renderers (MapLibre mirror, tests, benchmarks) never allocate a ring.
  const legacy = setup({ panCache: false });
  for (let i = 0; i < 4; i++) {
    const frame = legacy.draw(legacy.at(i, 0));
    assert.equal(frame.kind, "direct");
    assert.equal(frame.shaded, 64 * 48);
  }
  assert.equal(legacy.r.panCacheBytes, 0);
  assert.equal(legacy.r.panTelemetry().panBlits, 0);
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
  assert.equal(h.r.panCacheBytes, h.W*h.H*8);
  const f = h.draw(h.at(2,0));
  assert.equal(f.kind, "pan");
  assert.equal(f.log.filter(e => e.op === "draw").length, 1);
  h.r.manifest(updateScene(h.s));
  assert.equal(h.draw(h.at(3,0)).kind, "pan");
  h.r.manifest(updateScene(h.s, [[V4.EVICT,1]]));
  assert.equal(h.draw(h.at(4,0)).miss, "page");
  h.r.commit();
  assert.equal(h.draw(h.at(5,0)).kind, "pan");
  h.r.dispose();
  assert.equal(h.g.live.size, 0);
});

test("budget, scene keys, MSAA, flash culling and commit-time reservation", () => {
  // draw() enforces the cap: a ring left over budget is dropped before shading.
  const h = setup();
  h.prime();
  h.r.byteCap = h.r.gpuBytes - 1;
  const f = h.draw(h.at(3, 0));
  assert.equal(f.miss, "budget");
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal(h.r.panStats.budgetEvictions, 1);
  assert.ok(h.r.gpuBytes <= h.r.byteCap);
  h.r.dispose();

  // Scene keys compare element-wise: ["1,0"] and ["1", "0"] are different scene sets.
  const m = setup({ scene: { mosaic: true } });
  m.r.setScenes(["1,0"]);
  m.r.manifest(resequence(m.s.bytes));
  m.draw(m.at(0, 0));
  m.draw(m.at(1, 0));
  assert.equal(m.draw(m.at(2, 0)).kind, "pan");
  m.r.setScenes(["1", "0"]);
  assert.equal(m.draw(m.at(3, 0)).kind, "pan");
  assert.deepEqual(m.r.installedSceneKeys, ["1,0"]);
  m.r.dispose();

  // A multisampled drawing buffer keeps the legacy path (the ring is single-sampled).
  const ms = setup({ fault: { samples: 4 } });
  for (let i = 0; i < 3; i++) assert.equal(ms.draw(ms.at(i, 0)).miss, "msaa");
  assert.equal([...ms.g.live].filter((o) => o.kind === "Framebuffer").length, 0);
  ms.r.dispose();

  // Faded strip feedback leaves a pure mesh overlay.
  const w = setup({scene:{cols:6,rows:2}});
  w.prime();
  w.r.paged.flash = null;
  assert.equal(w.draw(w.at(3,0), true).flashing, false);
  w.r.paged.flash = {at:performance.now(), y:12, end:16};
  assert.equal(w.draw(w.at(4,0), true).flashing, true);
  w.r.dispose();

  // A settled view reserves the ring at commit(), so the first pan frame is a blit.
  const c = setup();
  c.draw(c.at(0, 0));
  assert.equal(c.r.panCacheBytes, 0);
  c.r.commit();
  assert.equal(c.r.panCacheBytes, 64 * 48 * 4);
  assert.equal(c.draw(c.at(0, 0)).kind, "full");
  assert.equal(c.draw(c.at(1, 0)).kind, "pan");
  c.r.dispose();
  // ...but never into budget the tiles need.
  const tight = setup();
  tight.draw(tight.at(0, 0));
  tight.r.byteCap = tight.r.gpuBytes + 64 * 48 * 4 - 1;
  tight.r.commit();
  assert.equal(tight.r.panCacheBytes, 0);
  tight.r.dispose();
  assert.equal(tight.g.live.size, 0);
});

test("round 3: remesh into view, stationary re-present, lost context, error path, culled binds", () => {
  // A resident offscreen tile remeshed in place into the cached view invalidates it.
  const h = setup({ scene: { cols: 6, rows: 2 } });
  h.prime();
  const old = h.r.paged.geometry;
  h.r.manifest(updateScene(h.s, [], {...h.s.scene, origin: [8,0]}));
  assert.notEqual(h.r.paged.geometry, old);
  assert.equal(h.draw(h.at(3,0)).miss, "geometry");
  h.r.dispose();

  // An unchanged camera re-presents the ring (label refresh, idle frames) with nothing
  // shaded; only an explicit repaint shades it in full.
  const s = setup();
  s.prime();
  for (let i = 0; i < 3; i++) {
    const f = s.draw(s.at(2, 0));
    assert.equal(f.kind, "pan");
    assert.equal(f.shaded, 0);
    assert.equal(f.log.filter((e) => e.op === "draw").length, 0);
  }
  s.g.log = [];
  const full = s.r.draw(s.at(2, 0), 64, 48, false, { repaint: true });
  assert.equal(full.kind, "full");
  assert.equal(full.miss, "repaint");

  // A lost context draws nothing and counts nothing.
  const before = { ...s.r.panStats };
  s.fault.lost = true;
  s.g.log = [];
  const lost = s.r.draw(s.at(3, 0), 64, 48, false);
  assert.equal(lost.kind, "lost");
  assert.equal(lost.miss, "contextLost");
  assert.deepEqual(s.g.log.filter((e) => e.op !== "bindTexture" && e.op !== "bindVertexArray"), []);
  assert.equal(s.g.log.length, 0, "no GL calls");
  assert.equal(s.r.panStats.fullDraws, before.fullDraws);
  assert.equal(s.r.panStats.shadedPx, before.shadedPx);
  assert.equal(s.r.panCacheBytes, 0);
  s.fault.lost = false;
  s.r.dispose();

  // A draw that throws mid-ring leaves the ring stale, scissoring off and the caller's
  // framebuffer bound.
  const e = setup();
  e.prime();
  const caller = e.gl.createFramebuffer();
  e.gl.bindFramebuffer(e.gl.FRAMEBUFFER, caller);
  const original = e.r.drawScenesInView;
  e.r.drawScenesInView = () => { throw Error("simulated GL failure"); };
  assert.throws(() => e.r.draw(e.at(4, 0), 64, 48, false), /simulated/);
  e.r.drawScenesInView = original;
  assert.equal(e.r.pan.valid, false);
  assert.equal(e.gl.isEnabled(e.gl.SCISSOR_TEST), false);
  assert.equal(e.gl.getParameter(e.gl.DRAW_FRAMEBUFFER_BINDING), caller);
  assert.equal(e.draw(e.at(5, 0)).miss, "error");
  e.gl.deleteFramebuffer(caller);
  e.r.dispose();

  // Strip draws cull tiles horizontally before binding their texture or drawing them, and
  // bind the one scene's vertex array once for all the tiles that remain.
  const c = setup({ scene: { cols: 6, rows: 2 } });
  c.prime();
  const f = c.draw(c.at(5, 0)); // a 3-column strip at the right edge, x ≈ 28
  assert.equal(f.kind, "pan");
  const draws = f.log.filter(e => e.op === "draw");
  assert.equal(draws.length, 1);
  assert.equal(draws[0].pool, c.r.pool.tex);
  assert.equal(draws[0].vao, c.r.paged.geometry.vao);
  c.r.dispose();
});

function intersectsView(t, [x0, y0, x1, y1]) {
  const [ox, oy] = t.origin;
  return ox + t.bbox[2] >= x0 && ox + t.bbox[0] <= x1 && oy + t.bbox[3] >= y0 && oy + t.bbox[1] <= y1;
}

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
  const big = buildScene({ cols: 6, rows: 1, size: 1022, cells: 1, values: false });
  h.r.manifest(resequence(big.bytes));
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal(h.r.panStats.budgetEvictions, 1);
  assert.equal(h.r.pagedStats.pool.used, 96, "every assigned page is installed");
  assert.equal(h.r.gpuBytes, h.g.bytes);
  assert.ok(h.g.peak <= cap, `peak ${h.g.peak}`);
  // While tiles fill the budget, pans draw the legacy way instead of allocating it.
  const f = h.r.draw(h.at(2, 0), W, H, false);
  assert.equal(f.kind, "direct");
  assert.equal(f.miss, "budget");
  assert.equal(h.r.panCacheBytes, 0);
  // Tiles leave: the next pan gets the ring back.
  // (Rust's ledger evicts them; the renderer never trims tiles itself.)
  h.r.clear();
  h.r.manifest(resequence(h.s.bytes));
  h.r.draw(h.at(3, 0), W, H, false);
  assert.equal(h.r.panCacheBytes, W * H * 4);
  assert.ok(h.g.peak <= cap);
  // Tiles that cannot fit even without the ring: Rust Manifest v3 ledger owns tile budgets.
  // Background trim releases the ring too.
  h.r.manifest(resequence(h.s.bytes));
  h.r.draw(h.at(4, 0), W, H, false);
  h.r.draw(h.at(5, 0), W, H, false);
  assert.equal(h.r.panCacheBytes, W * H * 4);
  h.r.releasePan("trim");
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

async function worker(t, fault = {}) {
  const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", workerUrl));
  const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
  const g = gpu(fault), events = [], frames = new Map(), growths = [];
  let serial = 0;
  const scope = { location: workerUrl, postMessage: (e) => events.push(structuredClone(e)) };
  const canvas = new EventTarget();
  let w = 1, height = 1, drawable = 0;
  const rings = () => [...g.live].filter((o) => o.kind === "Texture" && o.fmt === "RGBA8" && o.w > 1 && o.h > 1 &&
    !(o.w === 256 && o.h === 1));
  const resized = () => {
    const next = 8 * w * height;
    // Record whether a pan-cache ring is still alive whenever the drawing buffer grows.
    if (next > drawable) growths.push({ w, h: height, rings: rings().length });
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
  return { g, events, frames, send, frame, count, until, counters, lose, rings, growths,
    restore: () => canvas.dispatchEvent(new Event("webglcontextrestored")) };
}

// Camera pans by (dx, dy) world units per frame, one frame each.
async function pan(h, q, steps) {
  for (const [dx, dy] of steps) {
    q.bounds = [q.bounds[0] + dx, q.bounds[1] + dy, q.bounds[2] + dx, q.bounds[3] + dy];
    await h.send({ type: "camera", bounds: q.bounds });
    h.frame();
  }
}
// 0.5 world units = 3 drawable pixels at 6 px/unit; alternate directions.
const drags = (n) => Array.from({ length: n }, (_, i) => [[0.5, 0], [0.5, 0.5], [-0.5, 0], [0.5, -1 / 3]][i % 4]);
// Shading saved on ring frames, from the mock's own clear/present log: ring frames
// clear exactly the pixels they shade.
function loggedSavings(g, size) {
  const shaded = g.log.filter((e) => e.op === "clear" && e.fb).reduce((n, e) => n + e.region[2] * e.region[3], 0);
  const presents = g.log.filter((e) => e.op === "present").length;
  return { presents, saved: 1 - shaded / (presents * size) };
}

test("worker proof counters: resident pans blit, save >85% shading; trim and 5 losses free the ring",
  { skip: !haveDist && "run scripts/build-pages.sh first" }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t);
    const q = query(compileFormula);
    const ring = () => h.rings().filter((o) => o.w === 192);
    // A warm resubmission can finish synchronously: count completed runs before each trigger.
    let done = h.count("done");
    await h.send(q);
    for (let cycle = 0; cycle <= 5; cycle++) {
      await h.until(() => h.count("done") > done);
      // The settled view reserved the ring at commit(): the first pan frame is a blit.
      assert.equal(ring().length, 1);
      const before = await h.counters();
      h.g.log = [];
      await pan(h, q, drags(24));
      const p = await h.counters();
      const { presents, saved } = loggedSavings(h.g, 192 * 192);
      h.g.log = null;
      assert.equal(p.panBlits - before.panBlits, 24, "24 pans blit; exact readback re-anchors if off by >=1 ULP");
      assert.ok(p.fullDraws - before.fullDraws <= 1);
      assert.equal(presents, 25);
      assert.ok(saved > 0.85 && saved < 0.99, String(saved));
      assert.ok(p.panSavedRatio > before.panSavedRatio, "the all-frames ratio rises while panning");
      for (const key of ["panBlits", "fullDraws", "panSavedRatio", "panCacheBytes", "panInvalidations",
        "panBudgetEvictions", "panSubpixelSnaps"]) assert.equal(typeof p[key], "number", key);
      assert.equal(p.panCacheBytes, 192 * 192 * 4);
      assert.equal(p.gpuBytes, h.g.bytes, "the worker ledger includes the ring");
      assert.ok(p.peakGpuBytes <= p.gpuBudgetBytes);
      if (cycle === 0) {
        t.diagnostic(`worker: ${p.panBlits} pan blits, ${p.fullDraws} full draws, ring frames saved ` +
          `${saved.toFixed(4)}, all-frames panSavedRatio ${p.panSavedRatio.toFixed(4)}, ring ${p.panCacheBytes} B`);
        // Background trim releases the ring with the offscreen tiles.
        await h.send({ type: "visibility", hidden: true });
        assert.equal(ring().length, 0);
        done = h.count("done");
        await h.send({ type: "visibility", hidden: false });
        await h.until(() => h.count("done") > done);
        assert.equal(ring().length, 1, "reserved again once the resubmitted view settled");
        // The mesh overlay toggle invalidates; the ring serves pans again afterwards.
        const blits = (await h.counters()).panBlits;
        await h.send({ type: "mesh", enabled: true });
        h.frame();
        await pan(h, q, drags(3));
        await h.send({ type: "mesh", enabled: false });
        h.frame();
        await pan(h, q, drags(3));
        assert.ok((await h.counters()).panBlits > blits);
        // cancel({ clear: true }) blanks the view and frees the ring's VRAM immediately.
        await h.send({ type: "cancel", clear: true });
        assert.equal(ring().length, 0);
        done = h.count("done");
        await h.send(q);
        await h.until(() => h.count("done") > done);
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

// Polls `predicate` on real timers until it holds or `timeout` ms pass. With
// `expectTimeout`, the predicate must stay false for the whole window (negative checks).
async function waitFor(predicate, what, { timeout = 5000, interval = 5, expectTimeout = false } = {}) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (predicate()) {
      if (expectTimeout) assert.fail(`unexpected: ${what}`);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, interval));
  }
  if (!expectTimeout) assert.fail(`timed out after ${timeout} ms waiting for: ${what}`);
}

test("worker: 1.3 px/frame drags snap onto the ring, then one exact settle frame 100 ms after motion",
  { skip: !haveDist && "run scripts/build-pages.sh first" }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t);
    const q = query(compileFormula);
    await h.send(q);
    await h.until(() => h.count("done") === 1);
    await pan(h, q, [[0.5, 0]]);
    const before = await h.counters();
    // 1.3 px = 1.3 / 6 world units at 6 px/unit, plus a 2.7 px diagonal drag.
    await pan(h, q, [...Array(25).fill([1.3 / 6, 0]), ...Array(25).fill([2.7 / 6, -2.7 / 6])]);
    const moving = await h.counters();
    // The readback hook draws the exact camera: the snapped view settles for it.
    const blits = moving.panBlits - before.panBlits;
    assert.ok(blits >= 0.95 * 50 && blits <= 51, `ring frames ${blits}/50`);
    assert.ok(moving.panSubpixelSnaps - before.panSubpixelSnaps >= 40);
    assert.ok(moving.fullDraws - before.fullDraws <= 1, "no full frame while moving");
    // One more sub-pixel frame, then motion stops: 100 ms later the worker draws one
    // exact full frame by itself, then goes idle.
    h.g.log = [];
    await pan(h, q, [[1.3 / 6, 0]]);
    assert.equal(h.g.log.filter((e) => e.op === "present").length, 1);
    assert.equal(h.g.log.filter((e) => e.op === "clear" && e.region[2] === 192 && e.region[3] === 192).length, 0);
    h.g.log = [];
    await waitFor(() => h.frames.size === 1, "settle frame queued");
    h.frame();
    const settle = h.g.log.filter((e) => e.op === "clear" && e.fb && e.region[2] === 192 && e.region[3] === 192);
    assert.equal(settle.length, 1, "one exact full frame into the ring");
    const settled = await h.counters();
    assert.equal(settled.fullDraws, moving.fullDraws + 1, "the readback presents the settled ring");
    h.g.log = [];
    // Negative check: give a (wrongly) re-armed 100 ms settle timer ample time to fire.
    await waitFor(() => h.frames.size > 0, "no second settle", { timeout: 400, expectTimeout: true });
    h.frame();
    assert.equal(h.g.log.filter((e) => e.op === "clear").length, 0, "settling happens once");

    // Race: the settle timer fires (its frame is queued) and the drag resumes before
    // that frame runs. The resumed frame must be a ring shift, not an exact full draw.
    await pan(h, q, [[1.3 / 6, 0]]);
    await waitFor(() => h.frames.size === 1, "settle frame queued after the resumed drag");
    assert.equal(h.frames.size, 1, "the settle frame is queued");
    await h.send({ type: "camera", bounds: q.bounds = q.bounds.map((v, i) => v + (i % 2 ? 0 : 1.3 / 6)) });
    h.g.log = [];
    h.frame();
    assert.equal(h.g.log.filter((e) => e.op === "present").length, 1);
    assert.equal(h.g.log.filter((e) => e.op === "clear" && e.region[2] === 192 && e.region[3] === 192).length, 0,
      "no exact full draw while the drag continues");
    h.g.log = null;
  });

test("worker: GPU-timer governor path ignores cheap ring frames for upgrades",
  { skip: !haveDist && "run scripts/build-pages.sh first" }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t, { timer: true });
    const q = query(compileFormula);
    await h.send(q);
    await h.until(() => h.count("done") === 1);
    const quality = () => h.events.filter((e) => e.type === "quality");
    // Timer queries report a slow GPU: repeated cameras repaint in full and step down.
    h.g.measureWork = false;
    // A single paged draw must still miss 16.6 ms at the 0.7x, six-tap step.
    h.g.load = 64;
    for (let i = 0; i < 16; i++) { await h.send({ type: "camera", bounds: q.bounds }); h.frame(); }
    assert.deepEqual(quality().map((e) => e.maxTaps), [12, 6, 1]);
    // A light load: ring frames cost a sliver of a full frame and never upgrade quality.
    h.g.load = 1;
    await pan(h, q, drags(120));
    assert.equal(quality().length, 3);
    // Fast full frames (zooming) do.
    for (let i = 0; i < 120 && quality().length === 3; i++) {
      const s = i % 2 ? 0.25 : -0.25;
      await h.send({ type: "camera", bounds: [q.bounds[0] - s, q.bounds[1] - s, q.bounds[2] + s, q.bounds[3] + s] });
      h.frame();
    }
    assert.equal(quality().length, 4);
  });

test("worker: cheap ring frames never raise quality; full frames do; the ring is freed before the drawable grows",
  { skip: !haveDist && "run scripts/build-pages.sh first" }, async (t) => {
    const { compileFormula } = await import(new URL("expr.js", workerUrl));
    const h = await worker(t);
    const q = query(compileFormula);
    await h.send(q);
    await h.until(() => h.count("done") === 1);
    // A slow GPU: stationary full frames step quality down to 1 tap at 0.55× resolution.
    // A single paged draw must still miss 16.6 ms at the 0.7x, six-tap step.
    h.g.load = 64;
    for (let i = 0; i < 12; i++) { await h.send({ type: "camera", bounds: q.bounds }); h.frame(); }
    const quality = () => h.events.filter((e) => e.type === "quality");
    assert.deepEqual(quality().map((e) => e.maxTaps), [12, 6, 1]);
    // Fast again. 120 cheap pan frames must not upgrade quality...
    h.g.load = 0;
    await pan(h, q, drags(120));
    assert.equal(quality().length, 3, "ring blits never count toward an upgrade");
    // ...but fast full frames (zooming) do.
    for (let i = 0; i < 100 && quality().length === 3; i++) {
      const s = i % 2 ? 0.25 : -0.25;
      await h.send({ type: "camera", bounds: [q.bounds[0] - s, q.bounds[1] - s, q.bounds[2] + s, q.bounds[3] + s] });
      h.frame();
    }
    assert.equal(quality().length, 4);
    assert.equal(quality().at(-1).maxTaps, 6);

    // Grow the drawable after a pan: the ring is released first, so the peak never holds both.
    await h.send({ type: "camera", bounds: q.bounds, width: 192, height: 192 });
    h.frame();
    await pan(h, q, drags(4));
    assert.ok(h.rings().length >= 1);
    h.growths.length = 0;
    await h.send({ type: "camera", bounds: [1016, 1952, 1080, 2000], width: 1600, height: 1200 });
    for (let i = 0; i < 4; i++) h.frame();
    assert.ok(h.growths.length >= 1);
    assert.ok(h.growths.every((e) => e.rings === 0), JSON.stringify(h.growths));
    const p = await h.counters();
    assert.ok(p.peakGpuBytes <= p.gpuBudgetBytes, `${p.peakGpuBytes} > ${p.gpuBudgetBytes}`);
    assert.equal(p.peakGpuBytes, h.g.peak);
  });

// ---------------------------------------------------------------------------
// SwiftShader pixel oracle. Runs in the page: every cached frame is compared with the
// previous cached frame and with a cold draw by a renderer without a pan cache.
async function panOracle(glNativeUrl, buildScene, rampLut) {
  const { NativeRenderer, createTexture } = await import(glNativeUrl);
  const CAP = Math.PI * 6378137;
  const canvas = document.createElement("canvas");
  document.body.append(canvas);
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: true,
    preserveDrawingBuffer: true });
  const tex = (f, w, h) => createTexture(gl, f, w, h);
  // One cached and one cold renderer serve every scenario (software shader compiles are
  // slow): each scenario replaces the layer and installs its own scene.
  const cachedRenderer = new NativeRenderer(gl, tex, undefined, undefined, { panCache: true });
  const coldRenderer = new NativeRenderer(gl, tex, cachedRenderer.capabilities);
  let serial = 0;
  const load = (r, scene, { rgba = false, mosaic = false, commit = true } = {}) => {
    r.clear();
    r.layer("scenario" + serial, "b0", rgba);
    r.setScenes(mosaic ? ["scene"] : null);
    r.style(0, 140, true, rampLut(), false);
    r.manifest(resequence(scene.bytes));
    for (const [desc, values] of scene.strips) r.upload(desc, values);
    // An uncommitted mosaic keeps its underlays: they show through the fine level's holes.
    if (commit) r.commit();
    return r;
  };
  const read = (W, H) => {
    const px = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  };
  const report = { frames: 0, pans: 0, full: 0, direct: 0, snapped: 0, settles: 0, compared: 0, mismatched: 0,
    errors: 0, coldVariance: 0, maxDiff: 0, scenarios: {}, ms: {} };
  const t0 = performance.now();
  const fail = (entry) => { if ((report.errorDetail ??= []).length < 8) report.errorDetail.push(entry); };
  // `steps`: camera moves in drawable pixels; "settle" draws the current camera exactly.
  async function scenario(name, { scene, W, H, base, pw, ph, steps, mesh = false, wait = 0, options }) {
    canvas.width = W;
    canvas.height = H;
    serial++;
    const cached = load(cachedRenderer, scene, options), cold = load(coldRenderer, scene, options);
    const start = { ...cached.panStats };
    if (wait) await new Promise((r) => setTimeout(r, wait));
    const at = (x, y) => [base[0] + x * pw, base[1] + y * ph, base[0] + W * pw + x * pw, base[1] + H * ph + y * ph];
    let x = 0, y = 0, prev = null;
    const stats = { frames: 0, pans: 0, snapped: 0, settles: 0, dragFrames: 0, dragPans: 0, mismatched: 0, errors: 0,
      coldVariance: 0, maxDiff: 0, nonBg: 0, worstOffsetPx: 0 };
    for (const step of [[0, 0], ...steps]) {
      const settle = step === "settle";
      if (!settle) {
        x += step[0];
        y += step[1];
      }
      const bounds = at(x, y);
      const f = cached.draw(bounds, W, H, mesh, settle);
      const kind = f.kind, shown = [...f.bounds];
      const a = read(W, H);
      // The reference: a cold legacy draw at the camera this frame shows. That is the
      // request itself unless the frame snapped a moving camera to whole pixels.
      cold.draw(shown, W, H, mesh);
      const b = read(W, H);
      stats.frames++;
      if (kind === "pan") stats.pans++;
      if (f.snapped) stats.snapped++;
      if (stats.frames > 2 && !settle) {
        stats.dragFrames++;
        if (kind === "pan") stats.dragPans++;
      }
      report[kind === "pan" ? "pans" : kind === "full" ? "full" : "direct"]++;
      stats.worstOffsetPx = Math.max(stats.worstOffsetPx, Math.abs(shown[0] - bounds[0]) / pw,
        Math.abs(shown[1] - bounds[1]) / ph);
      if (settle) {
        // Settled: exactly the requested camera, shaded in full.
        stats.settles++;
        if (kind === "pan" ? f.snapped : shown.some((v, k) => v !== bounds[k])) {
          stats.errors++;
          fail([name, stats.frames, kind, "settle-camera"]);
        }
      }
      // Exactness, frame by frame. Full frames equal the cold draw. Pan frames copy every
      // retained pixel bit for bit from the previous frame shifted by the ring's
      // whole-pixel shift, and shade every exposed pixel exactly as the cold draw at the
      // shown camera. By induction each cached pixel equals a cold draw at the camera
      // that shaded it, moved by whole pixels: no resampling (blur), no position error (drift).
      const pan = kind === "pan" && prev;
      const dx = pan ? Math.round((shown[0] - prev.shown[0]) / pw) : 0;
      const dy = pan ? Math.round((shown[1] - prev.shown[1]) / ph) : 0;
      const fresh = (i, j) => !pan || i + dx < 0 || i + dx >= W || j + dy < 0 || j + dy >= H;
      for (let j = 0; j < H; j++) {
        for (let i = 0; i < W; i++) {
          const p = 4 * (j * W + i), d = Math.max(Math.abs(a[p] - b[p]), Math.abs(a[p + 1] - b[p + 1]),
            Math.abs(a[p + 2] - b[p + 2]));
          stats.maxDiff = Math.max(stats.maxDiff, d);
          if (d) stats.mismatched++;
          if (b[p] !== 11 || b[p + 1] !== 15 || b[p + 2] !== 23) stats.nonBg++;
          if (fresh(i, j)) {
            // Shaded this frame: identical to the cold draw. (Overlay frames blend the
            // mesh over the ring, so they compare whole frames against the cold draw.)
            if (d) { stats.errors++; fail([name, stats.frames, kind, i, j, "shaded"]); }
            continue;
          }
          const q = 4 * ((j + dy) * W + i + dx);
          if (!mesh && (a[p] !== prev.a[q] || a[p + 1] !== prev.a[q + 1] || a[p + 2] !== prev.a[q + 2])) {
            stats.errors++;
            fail([name, stats.frames, kind, i, j, "copy"]);
          }
          if (mesh && d) { stats.errors++; fail([name, stats.frames, kind, i, j, "overlay"]); }
          // Control: the legacy renderer itself under the same whole-pixel translation.
          if (b[p] !== prev.b[q] || b[p + 1] !== prev.b[q + 1] || b[p + 2] !== prev.b[q + 2]) stats.coldVariance++;
        }
      }
      prev = { a, b, shown };
      report.compared += W * H;
    }
    if (gl.getError() !== gl.NO_ERROR) throw Error(name + ": GL error");
    // Shading saved on ring frames, and over all frames (as the proof counter counts it).
    const ps = cached.panStats;
    stats.panFrameSaved = 1 - (ps.panShadedPx - start.panShadedPx) / (ps.panPx - start.panPx);
    stats.savedRatio = 1 - (ps.shadedPx - start.shadedPx) / (ps.viewPx - start.viewPx);
    for (const key of ["frames", "snapped", "settles", "mismatched", "errors", "coldVariance"]) report[key] += stats[key];
    report.maxDiff = Math.max(report.maxDiff, stats.maxDiff);
    report.scenarios[name] = stats;
  }
  // Integer, diagonal, back-and-forth, sub-pixel and jump drags.
  const drags = [[1, 0], [3, 0], [0, 2], [-5, 4], [7, 0], [-7, 0], [1, -1], [-1, 1], [1.3, 0], [2, 0],
    [0.5, 0.5], [-3, -2], [4, 4], [0, -0.25], [2, 3], [-2, -3], [9, -6], [200, 0], [-4, 1], [3, 3],
    [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], "settle"];
  const warped = buildScene({ cols: 4, rows: 3, size: 32, cells: 4, pitch: 1, origin: [1000, 2000], warp: 1 });
  // Minified footprints (anisotropic integral) and magnified ones (centre bilinear).
  await scenario("minified", { scene: warped, W: 160, H: 120, base: [1004, 1925], pw: 0.73, ph: 0.61, steps: drags });
  await scenario("magnified", { scene: warped, W: 160, H: 120, base: [1030, 1960], pw: 0.29, ph: 0.29, steps: drags });
  // Steady fractional drags (DPR 1.25/1.5, trackpads, governor-scaled drawables).
  const repeat = (step, n) => Array.from({ length: n }, () => step);
  await scenario("fractional1.3", { scene: warped, W: 160, H: 120, base: [1004, 1925], pw: 0.43, ph: 0.43,
    steps: [...repeat([1.3, 0], 25), "settle", ...repeat([-1.3, 0], 10), "settle"] });
  await scenario("diagonal2.7", { scene: warped, W: 160, H: 120, base: [1004, 1960], pw: 0.43, ph: 0.43,
    steps: [...repeat([2.7, -2.7], 25), "settle"] });
  // The view straddles the north cap edge; vertical drags cross it both ways.
  const polar = buildScene({ cols: 4, rows: 3, size: 32, cells: 4, pitch: 0.75, origin: [0, CAP], warp: 0.5 });
  await scenario("cap", { scene: polar, W: 128, H: 96, base: [5, CAP - 40], pw: 0.6, ph: 0.6,
    steps: [[0, 3], [0, 5], [0, -9], [0, 12], [2, -4], [0, 30], [0, -40], [1.5, 0], [0, 6], [-3, -3], "settle"] });
  // Tiles at the west edge of the world, seen through their +1 world copy east of x = CAP.
  const seam = buildScene({ cols: 4, rows: 2, size: 32, cells: 4, pitch: 0.8, origin: [-CAP, 100], warp: 0.5 });
  await scenario("antimeridian", { scene: seam, W: 128, H: 96, base: [CAP - 60, 40], pw: 0.7, ph: 0.5,
    steps: [[4, 0], [6, 0], [8, 1], [-5, 0], [10, -2], [0.75, 0], [12, 0], [-30, 0], [3, 3], [20, 0], "settle"] });
  // True-colour RGBA8 tiles and a mosaic whose coarse underlays show through the holes.
  await scenario("rgba", { scene: buildScene({ cols: 4, rows: 3, size: 32, cells: 4, origin: [1000, 2000], warp: 1, rgba: true }),
    W: 160, H: 120, base: [1004, 1925], pw: 0.73, ph: 0.61, steps: drags, options: { rgba: true } });
  const mosaicScene = buildScene({ cols: 4, rows: 3, size: 32, cells: 4, origin: [1000, 2000], warp: 1, mosaic: true });
  await scenario("mosaic", { scene: mosaicScene, W: 160, H: 120, base: [1004, 1925], pw: 0.73, ph: 0.61, steps: [...drags, ...repeat([1.3,0],24), "settle"],
    options: { mosaic: true, commit: false } });
  // Settled: fine tiles only, their nodata revealing the cleared background.
  await scenario("mosaicSettled", { scene: mosaicScene, W: 160, H: 120, base: [1004, 1925], pw: 0.73, ph: 0.61,
    steps: [...drags, ...repeat([1.3,0],24), "settle"], options: { mosaic: true, commit: true } });
  // The mesh overlay over the ring, once the strip flash has faded.
  await scenario("overlay", { scene: warped, W: 160, H: 120, base: [1004, 1925], pw: 0.73, ph: 0.61, mesh: true,
    wait: 350, steps: [...drags.slice(0, 10), "settle"] });

  report.ms.scenarios = Math.round(performance.now() - t0);
  // Frame time, synchronised with a 1-pixel readback: ring pans vs cold full draws.
  const W = 640, H = 480;
  canvas.width = W;
  canvas.height = H;
  const big = buildScene({ cols: 6, rows: 4, size: 32, cells: 8, pitch: 1, origin: [1000, 2000], warp: 1 });
  serial++;
  const cached = load(cachedRenderer, big), cold = load(coldRenderer, big);
  const pixel = new Uint8Array(4), pw = 0.3;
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
  for (let i = 0; i < 8; i++) {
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

// One v4 scene on two renderers. Compare every ring frame to a direct draw of
// exactly the same pages, including a transition from the overview to new rows.
function pagedPanScenario(gl, NativeRenderer, createTexture, PagedFixture, lut, readPixels) {
  const width = 32, height = 16;
  const fixture = new PagedFixture({ pageLog2: 4, levels: [
    { ifd: 0, dims: [128, 64], tile: [16, 16], value: (x, y) => x === 21 && y === 17 ? null : 120 + ((x ^ y) & 31) },
    { ifd: 1, dims: [32, 16], tile: [16, 16], value: () => 16 },
  ] });
  const cached = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), undefined, undefined,
    { panCache: true, pagedNative: true });
  const cold = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), cached.capabilities, undefined,
    { panCache: false, pagedNative: true });
  const onBoth = (method, ...args) => { cached[method](...args); cold[method](...args); };
  const strip = (...args) => onBoth("upload", ...fixture.strip(...args));
  const kinds = [];
  let mismatches = 0, changed = 0;
  function frame(x) {
    const bounds = [x, -24, x + width, -8];
    kinds.push(cached.draw(bounds, width, height, false).kind);
    if (!readPixels) return [];
    const read = () => {
      const px = new Uint8Array(width * height * 4);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, px);
      return px;
    };
    const ring = read();
    cold.draw(bounds, width, height, false);
    const direct = read();
    for (let i = 0; i < ring.length; i += 4) {
      if (ring[i] !== direct[i] || ring[i + 1] !== direct[i + 1] || ring[i + 2] !== direct[i + 2]) mismatches++;
    }
    return ring;
  }
  try {
    onBoth("layer", "raster", "b0", false);
    onBoth("style", 0, 255, false, lut, true);
    onBoth("manifest", fixture.manifest({ pages: { 0: [[0, 0], [1, 1]] } }));
    for (const [tx, ty] of fixture.tiles(1)) strip(1, tx, ty);
    strip(0, 0, 0);
    onBoth("commit", width, height);
    frame(4); frame(5);
    // A page lands in the *same window*, far outside the cached viewport.
    onBoth("manifest", fixture.update(fixture.mapCommands(0, [[7, 1]])));
    strip(0, 7, 1);
    onBoth("commit", width, height);
    frame(6);
    // Slide the toroidal window by one page, retaining every visible entry.
    const [win] = fixture.windowCommands();
    win[4] = -1;
    onBoth("manifest", fixture.update([win]));
    const before = frame(7);
    const previous = cached.lookup(20.5, -17.5);
    strip(0, 1, 1, 0, 4); // Only rows 16..19 of this fine page are now visible.
    const after = frame(7);
    const arrived = cached.lookup(20.5, -17.5), nodata = cached.lookup(21.5, -17.5);
    const pending = cached.lookup(20.5, -20.5);
    for (let i = 0; i < before.length; i += 4) if (before[i] !== after[i]) changed++;
    onBoth("commit", width, height);
    frame(8); frame(9);
    return { kinds, mismatches, changed, previous: previous.ifd, arrived: arrived.value, nodata: nodata.valid,
      pending: pending.ifd, textures: cached.pool.tex && cached.pool.table && cached.lut ? 3 : 0, full: cached.panStats.fullDraws, pans: cached.panStats.panBlits,
      shaded: cached.panStats.panShadedPx, presented: cached.panStats.panPx, misses: cached.panStats.misses };
  } finally {
    cached.dispose();
    cold.dispose();
  }
}

function assertPagedPan(out, pixels) {
  assert.deepEqual(out.kinds, ["full", "pan", "pan", "pan", "full", "pan", "pan"]);
  assert.deepEqual([out.full, out.pans, out.shaded, out.presented], [2, 5, 80, 2560]);
  assert.deepEqual([out.textures, out.previous, out.pending], [3, 1, 1]);
  assert.equal(out.arrived, 120 + ((20 ^ 17) & 31));
  assert.equal(out.nodata, false);
  if (pixels) {
    assert.equal(out.mismatches, 0, "all cached pixels match direct draws");
    assert.equal(out.changed, 16 * 4, "exactly the newly ready rows replace the overview");
  }
}

test("a paged pan ring tracks only contributing changes to its window", async () => {
  const { PagedFixture } = await import("./paged_harness.mjs");
  const g = gpu();
  const out = pagedPanScenario(g.gl, NativeRenderer, createTexture, PagedFixture, rampLut(), false);
  assertPagedPan(out, false);
  assert.equal(g.live.size, 0);
});

// Five WEBGL_lose_context / webglcontextrestored cycles on a settled pan cache. Every
// WebGL object is counted at create/delete: dispose() after a loss must leave none, and
// each restored context must settle to the same pixels as a cold draw.
async function lossOracle(glNativeUrl, buildScene, rampLut) {
  const { NativeRenderer, createTexture } = await import(glNativeUrl);
  // An OffscreenCanvas, like the worker's: Chrome restores it after WEBGL_lose_context.
  const W = 96, H = 72, canvas = new OffscreenCanvas(W, H);
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: true,
    preserveDrawingBuffer: true });
  const live = new Set();
  for (const kind of ["Texture", "Framebuffer", "Buffer", "VertexArray", "Program", "Shader", "Query", "TransformFeedback"]) {
    const create = gl["create" + kind].bind(gl), remove = gl["delete" + kind].bind(gl);
    gl["create" + kind] = (...args) => { const o = create(...args); if (o) live.add(o); return o; };
    gl["delete" + kind] = (o) => { if (o) live.delete(o); return remove(o); };
  }
  canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
  const ext = gl.getExtension("WEBGL_lose_context");
  const scene = buildScene({ cols: 3, rows: 2, size: 32, cells: 4, origin: [1000, 2000], warp: 1 });
  let caps;
  const make = (panCache) => {
    const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), caps, undefined, { panCache });
    caps ??= r.capabilities;
    r.layer("src", "b0");
    r.style(0, 140, true, rampLut(), false);
    r.manifest(resequence(scene.bytes));
    for (const [desc, values] of scene.strips) r.upload(desc, values);
    r.commit();
    return r;
  };
  const read = () => {
    const px = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  };
  const diff = (a, b) => a.reduce((n, v, i) => n + (v !== b[i]), 0);
  const at = (x) => [1005 + x * 0.6, 1950, 1005 + (W + x) * 0.6, 1950 + H * 0.6];
  const cycles = [];
  let first = null;
  for (let cycle = 1; cycle <= 5; cycle++) {
    const cached = make(true), cold = make(false);
    let pans = 0;
    for (const x of [0, 1.3, 2.6, 4, 5.5, 7]) pans += cached.draw(at(x), W, H, false).kind === "pan";
    cached.draw(at(7), W, H, false, true);
    const settled = read();
    cold.draw(at(7), W, H, false);
    const reference = read();
    first ??= settled;
    const ringBytes = cached.panCacheBytes;
    const lost = new Promise((resolve) => canvas.addEventListener("webglcontextlost", resolve, { once: true }));
    ext.loseContext();
    await lost;
    const lostMiss = cached.draw(at(8), W, H, false).miss;
    const ringAfterLoss = cached.panCacheBytes;
    cached.dispose();
    cold.dispose();
    cycles.push({ cycle, pans, ringBytes, lostMiss, ringAfterLoss, leaked: live.size,
      settledDiff: diff(settled, reference), firstCycleDiff: diff(settled, first) });
    const restored = new Promise((resolve) => canvas.addEventListener("webglcontextrestored", resolve, { once: true }));
    // Restore from a later task, as a real host would (the loss event must finish first).
    setTimeout(() => ext.restoreContext(), 10);
    await restored;
  }
  return cycles;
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
      import {PagedFixture, encodeV4, takeSeq} from ${JSON.stringify(new URL("./paged_harness.mjs", import.meta.url).href)};
      ${resequence.toString()}
      try {
        const args = [${JSON.stringify(new URL("../host/gl_native.js", import.meta.url).href)},
          ${buildScene.toString()}, ${rampLut.toString()}];
        const report = await (${panOracle.toString()})(...args);
        const { NativeRenderer, createTexture } = await import(args[0]);

        const surface = new OffscreenCanvas(32, 16);
        const gl = surface.getContext("webgl2", { alpha: false, antialias: false, preserveDrawingBuffer: true });
        report.paged = (${pagedPanScenario.toString()})(gl, NativeRenderer, createTexture, PagedFixture, args[2](), true);
        const lossStart = performance.now();
        report.loss = await (${lossOracle.toString()})(...args);
        report.ms.loss = Math.round(performance.now() - lossStart);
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
      t.diagnostic("SwiftShader pan oracle " + JSON.stringify({ ...r, errorDetail: undefined }));
      assertPagedPan(r.paged, true);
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
        assert.ok(s.panFrameSaved > 0.85, `${name}: ring frames saved ${s.panFrameSaved}`);
        assert.ok(s.settles >= 1 && s.worstOffsetPx <= 0.5 + 1e-6, `${name}: offset ${s.worstOffsetPx}`);
      }
      // Steady sub-pixel drags stay on the ring (snapped), and settle exactly.
      for (const name of ["fractional1.3", "diagonal2.7"]) {
        const s = r.scenarios[name];
        assert.ok(s.dragPans >= 0.95 * s.dragFrames, `${name}: ${s.dragPans}/${s.dragFrames} ring frames`);
        assert.ok(s.snapped >= s.dragFrames / 2, `${name}: ${s.snapped} snapped`);
      }
      assert.ok(r.timing.panMs < r.timing.fullMs, JSON.stringify(r.timing));
      // Five WEBGL_lose_context cycles on a settled pan cache.
      assert.equal(r.loss.length, 5);
      for (const c of r.loss) {
        assert.ok(c.ringBytes > 0 && c.pans > 0, JSON.stringify(c));
        assert.equal(c.lostMiss, "contextLost");
        assert.equal(c.ringAfterLoss, 0);
        assert.equal(c.leaked, 0, "live WebGL objects after dispose: " + JSON.stringify(c));
        assert.equal(c.settledDiff, 0, "settled frame vs cold draw");
        assert.equal(c.firstCycleDiff, 0, "settled frame vs the first cycle");
      }
      return;
    }
    assert.fail("Chrome exited before reporting the pan-cache pixel comparison");
  });

test("audit regressions: exact settle/readback strictness, polar-cap parity, single commit reserve", () => {
  // 1. Exact mode & auto-settle must reject sub-epsilon translation (+0.0001 px) and upper-bound drift even at z=22 near +CAP.
  const h = setup();
  h.prime();
  const base = h.at(1, 0);
  const tinyShift = [base[0] + 0.0001 * h.pw, base[1], base[2] + 0.0001 * h.pw, base[3]];
  const f1 = h.draw(tinyShift, false, false);
  assert.equal(f1.kind, "pan");
  assert.equal(f1.snapped, true, "sub-PAN_EPS shift marks snapped so worker schedules settle");
  const f2 = h.draw(tinyShift, false, true);
  assert.equal(f2.kind, "full");
  assert.equal(f2.miss, "settle");
  assert.deepEqual(f2.bounds, tinyShift);

  const tinySpan = [tinyShift[0], tinyShift[1], tinyShift[2] + 0.0001 * h.pw, tinyShift[3]];
  const f3a = h.draw(tinySpan, false, false);
  assert.equal(f3a.kind, "pan");
  assert.equal(f3a.snapped, true, "upper-bound-only drift marks snapped so worker schedules settle");
  const f3 = h.draw(tinySpan, false, true);
  assert.equal(f3.kind, "full");
  assert.equal(f3.miss, "settle");
  assert.deepEqual(f3.bounds, tinySpan);
  h.r.dispose();

  // Deep-zoom z=22 near +CAP: exact=true must still reject 1 + 0.0001 px shift.
  const CAP = Math.PI * 6378137;
  const pz22 = (2 * CAP) / (256 * 2 ** 22);
  const z22 = setup();
  z22.r.commit(64, 48);
  const z22Anchor = [CAP - 64 * pz22, 0, CAP, 48 * pz22];
  assert.equal(z22.r.draw(z22Anchor, 64, 48, false).kind, "full");
  const z22Shift = [z22Anchor[0] + (1 + 0.0001) * pz22, 0, z22Anchor[2] + (1 + 0.0001) * pz22, 48 * pz22];
  const z22Move = z22.r.draw(z22Shift, 64, 48, false, false);
  assert.equal(z22Move.kind, "pan");
  assert.equal(z22Move.snapped, true);
  const z22Exact = z22.r.draw(z22Shift, 64, 48, false, true);
  assert.equal(z22Exact.kind, "full");
  assert.equal(z22Exact.miss, "settle");
  z22.r.dispose();

  // 2. Polar-cap 1-row scissor parity near +CAP at z=18 (Astra counterexample).
  const cap = setup({ width: 64, height: 48 });
  cap.r.commit(64, 48);
  const y0 = 20037506.849878535, y1 = 20037535.513764143;
  const x0 = 0, x1 = (y1 - y0) * (64 / 48);
  const anchor = [x0, y0, x1, y1];
  assert.equal(cap.r.draw(anchor, 64, 48, false).kind, "full");
  const shifted = [x0, 20037507.44704282, x1, 20037536.110928427];
  const capFrame = cap.r.draw(shifted, 64, 48, false);
  assert.equal(capFrame.kind, "full", "polar-cap 1-row tie must re-anchor rather than disagree with direct cap");
  assert.equal(capFrame.miss, "cap");
  cap.r.dispose();

  // 3. commit(w, h) reserves once at the caller's drawable size (never a stale-size double allocation).
  const c = setup({ width: 64, height: 48 });
  c.draw(c.at(0, 0));
  c.r.commit(32, 24);
  assert.equal(c.r.panCacheBytes, 32 * 24 * 4);
  c.r.dispose();
  assert.equal(c.g.live.size, 0);
});

test("issue #125: fixedGpuBytes excludes evictable panCacheBytes and scene geometry evicts pan cache before allocating", () => {
  const h = setup({ width: 64, height: 48 });
  let fixedNotifications = 0;
  h.r.fixedChanged = () => { fixedNotifications++; };
  const fixedBefore = h.r.fixedGpuBytes();
  assert.equal(h.r.panCacheBytes, 0);
  h.r.commit(64, 48);
  assert.equal(h.r.panCacheBytes, 64 * 48 * 4);
  assert.equal(h.r.fixedGpuBytes(), fixedBefore, "allocating the pan cache must not inflate fixedGpuBytes");
  assert.equal(fixedNotifications, 0, "pan cache allocation must not fire fixedChanged");
  h.r.releasePan("budget");
  assert.equal(h.r.panCacheBytes, 0);
  assert.equal(h.r.fixedGpuBytes(), fixedBefore, "releasing the pan cache must not change fixedGpuBytes");
  assert.equal(fixedNotifications, 0, "pan cache release must not fire fixedChanged");

  // Re-reserve the ring, tighten byteCap to current gpuBytes, then verify fitPanBeforeAllocation evicts
  // the ring before a new SceneGeometry upload would exceed byteCap.
  h.r.commit(64, 48);
  assert.equal(h.r.panCacheBytes, 64 * 48 * 4);
  h.r.byteCap = h.r.gpuBytes + 16;
  h.r.fitPanBeforeAllocation(1024);
  assert.equal(h.r.panCacheBytes, 0, "pan cache yields before allocation exceeds byteCap");
  assert.ok(h.r.gpuBytes + 1024 <= h.r.byteCap);

  // Verify enableRaw() evicts the pan cache BEFORE gl.bufferData allocates the ExpressionRing UBO,
  // so peak GL bytes never exceed byteCap during RawPass construction.
  h.r.byteCap = 64 * 1024 * 1024;
  h.r.commit(64, 48);
  assert.equal(h.r.panCacheBytes, 64 * 48 * 4);
  const nonPanBytes = h.g.bytes - h.r.panCacheBytes;
  const ringBytes = 3 * 12544; // >= ExpressionRing.ringSize (3 * aligned EXPR_BLOCK_BYTES)
  // Fits non-pan + ExpressionRing, does NOT fit non-pan + panCache + ExpressionRing.
  const tightCap = nonPanBytes + ringBytes + 1024;
  assert.ok(h.g.bytes + ringBytes > tightCap);
  h.r.byteCap = tightCap;
  let peakDuringBufferData = 0;
  const origBufferData = h.g.gl.bufferData.bind(h.g.gl);
  h.g.gl.bufferData = (...args) => {
    origBufferData(...args);
    peakDuringBufferData = Math.max(peakDuringBufferData, h.g.bytes);
  };
  h.r.enableRaw();
  assert.equal(h.r.panCacheBytes, 0, "enableRaw must evict pan cache before allocating ExpressionRing");
  assert.ok(peakDuringBufferData <= tightCap, `peak ${peakDuringBufferData} exceeded cap ${tightCap}`);
  h.r.dispose();
  assert.equal(h.g.live.size, 0);
});

// ---- Sweep #5: releasePan resets its whole state with or without a ring ------------------------

const panState = (r) => [r.pan.rearm, r.pan.sampledScene, r.pan.sampledRef, r.pan.sampledWorld, r.pan.windowVersions, r.pan.signature];

test("sweep 5: resize -> clear -> draw allocates no ring for an empty renderer and drops the sampled scene", () => {
  const h = setup();
  h.prime();
  // An upload inside the ring records the scene (and its mesh) the ring sampled.
  h.r.manifest(updateScene(h.s, [[V4.EVICT, 1], [V4.MAP, 0, 1, 0, 1]]));
  h.r.upload(...h.s.strips[1]);
  assert.equal(h.r.pan.sampledScene, h.r.paged);
  assert.ok(h.r.pan.windowVersions?.length);
  // A floor frame at a new size frees the ring and re-arms it: no painted frame ran to reserve it.
  assert.equal(h.r.draw(h.at(3, 0), 32, 48, false, { paint: false }).kind, "floor");
  assert.equal(h.r.panCacheBytes, 0);
  assert.deepEqual(panState(h.r), [true, null, null, null, null, null], "re-armed, nothing sampled retained");
  h.r.clear();
  assert.deepEqual(panState(h.r), [false, null, null, null, null, null], "clear() disarms a ring that no longer exists");
  // Static frames and pans of the cleared renderer never allocate a ring.
  const objects = h.g.live.size, bytes = h.g.bytes;
  for (const dx of [3, 4, 5, 5]) {
    const f = h.r.draw(h.at(dx, 0), 32, 48, false);
    assert.equal(f.kind, "direct");
    assert.equal(h.r.panCacheBytes, 0);
  }
  assert.deepEqual([h.g.live.size, h.g.bytes], [objects, bytes], "no GL object or byte appeared");
  assert.equal(h.r.pan.tex, null);
  assert.ok(h.r.panStats.misses.empty >= 1, "a pan of an empty renderer bypasses the ring");
  h.r.dispose();
  assert.equal(h.g.live.size, 0);
});

test("sweep 5: a re-armed ring is still reserved by the next painted frame, and a cold failure does not re-arm", () => {
  const h = setup();
  h.prime();
  assert.equal(h.r.draw(h.at(3, 0), 32, 48, false, { paint: false }).kind, "floor");
  assert.equal(h.r.pan.rearm, true);
  // The same camera, painted: not a pan, yet the resized ring comes back on this frame.
  const f = h.r.draw(h.at(3, 0), 32, 48, false);
  assert.deepEqual([f.kind, h.r.panCacheBytes, h.r.pan.rearm], ["full", 32 * 48 * 4, false]);
  assert.equal(h.r.draw(h.at(5, 0), 32, 48, false).kind, "pan");
  h.r.dispose();

  // commit() into a budget with no room: the failed first allocation leaves the ring disarmed,
  // so static frames stay idle instead of retrying the allocation every frame.
  const tight = setup();
  tight.r.byteCap = tight.r.gpuBytes;
  tight.r.commit(tight.W, tight.H);
  assert.deepEqual([tight.r.panCacheBytes, tight.r.pan.rearm], [0, false]);
  assert.equal(tight.draw(tight.at(0, 0)).miss, "idle");
  tight.r.dispose();

  // A renderer that never installed a view does not allocate on a pan either.
  const g = gpu(), gl = g.gl;
  const r = new NativeRenderer(gl, (...a) => createTexture(gl, ...a), undefined, undefined, { panCache: true });
  r.layer("src", "b0");
  r.style(0, 140, true, rampLut(), false);
  r.draw([0, 0, 10, 10], 64, 48, false);
  assert.equal(r.draw([1, 0, 11, 10], 64, 48, false).miss, "empty");
  assert.deepEqual([r.panCacheBytes, r.pan.tex], [0, null]);
  r.dispose();
  assert.equal(g.live.size, 0);
});
