// MapLibre GL JS custom layer: WebGL2 state hygiene, v4/v5 matrix math (pitch, bearing, world
// copies, df64 at z18–z22), bounded uploads, idleness, context loss and runtime controls.
// Run: node --test js/tests/maplibre_layer.test.mjs
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import test, { describe } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";

import {
  CAP, WORLD, GLStateGuard, RastergeistLayer, cameraCenter3857, colorRampLut, emulateVertexF32, extractMatrix,
  fromMercatorUnits, invert4, lightVector, planViewport, relativeMatrix, splitDf64, toMercatorUnits, transform4,
  visibleBounds3857, worldCopyRange,
} from "../maplibre/rastergeist-layer.js";
import { compileFormula, lonLatTo3857 } from "../rastergeist.js";
import {
  FakeMap, FakeWorker, MockWebGL2, buildManifest, clipToScreen, dirtyMapLibreState, encodeR32ui, maplibreMatrix,
  mercX, mercY, relayMirror, stripDesc,
} from "./maplibre_harness.mjs";

// ------------------------------------------------------------------------------------------
// Fixtures
// ------------------------------------------------------------------------------------------

const VIEW = { lng: 10.5, lat: 45.25, zoom: 14 };
const resAt = (zoom) => WORLD / (512 * 2 ** zoom);
const LUT = Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : (i >> 2) & 255));

function tilesAround(cx, cy, { res, w = 64, h = 64, nx = 2, ny = 2, ifd = 0, start = 0 } = {}) {
  const tiles = [];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      tiles.push({
        id: start + tiles.length, ifd, tx: i, ty: j, w, h,
        origin: [cx + (i - nx / 2) * w * res, cy + (ny / 2 - j) * h * res],
        extent: [0, -h * res, w * res, 0],
      });
    }
  }
  return tiles;
}

const valueAt = (t, row, col) => 1000 * t.id + row + col / 1000;

/** Drive the worker-side relay mirror: layer, style, manifest and every strip of `tiles`. */
function feed(mirror, tiles, { rgba = false, rows = 16, style = true, expr = "b0" } = {}) {
  if (style) {
    mirror.layer("https://example.test/dem.tif,0", expr, rgba);
    mirror.style(0, 4000, true, rgba ? null : LUT, false);
  }
  mirror.manifest(buildManifest(tiles));
  for (const t of tiles) {
    for (let row = 0; row < t.h; row += rows) {
      const n = Math.min(rows, t.h - row);
      let values;
      if (rgba) {
        values = new Uint8Array(n * t.w * 4).fill(180);
        for (let i = 3; i < values.length; i += 4) values[i] = 255;
      } else {
        values = new Uint32Array(n * t.w);
        for (let r = 0; r < n; r++) for (let c = 0; c < t.w; c++) values[r * t.w + c] = encodeR32ui(valueAt(t, row + r, c));
      }
      mirror.upload(stripDesc(t, row, n, rgba ? 0 : 3), values);
    }
  }
}

function setup(t, { layer: layerOpts = {}, map: mapOpts = {}, dirty = false, ready = true, gl: glOpts = {}, view = VIEW } = {}) {
  const gl = new MockWebGL2(glOpts);
  const objects = dirty ? dirtyMapLibreState(gl) : null;
  const map = new FakeMap({ zoom: view.zoom, ...mapOpts });
  map.gl = gl;
  const workers = [];
  const layer = new RastergeistLayer({
    id: "cog", url: "https://example.test/dem.tif", range: [0, 4000],
    workerFactory: (url) => { const w = new FakeWorker(url); workers.push(w); return w; },
    ...layerOpts,
  });
  const firstId = gl.nextId;
  const initial = gl.state();
  map.layers.push("background", "cog", "labels");
  layer.onAdd(map, gl);
  const worker = workers[0];
  const init = worker?.posted[0];
  if (ready && worker) worker.emit({ type: "ready", renderer: "relay" });
  const mirror = init ? relayMirror(init.capabilities, init.epoch) : null;
  const cam = maplibreMatrix({ ...view, width: gl.drawingBufferWidth, height: gl.drawingBufferHeight });
  const [cx, cy] = lonLatTo3857(view.lng, view.lat);
  t.after(() => { if (layer.map) layer.onRemove(map, gl); });
  return { gl, map, layer, worker, workers, init, mirror, cam, cx, cy, firstId, initial, objects };
}

/** Assert two mock-GL state snapshots are identical, comparing GL objects by identity. */
function assertSameState(actual, expected, path = "state") {
  if (expected === null || typeof expected !== "object" || expected.constructor?.name === "MockObject") {
    assert.ok(Object.is(actual, expected), `${path}: ${label(actual)} !== ${label(expected)}`);
    return;
  }
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), path);
  for (const k of Object.keys(expected)) assertSameState(actual[k], expected[k], `${path}.${k}`);
}
function label(v) { return v?.constructor?.name === "MockObject" ? `${v.type}#${v.id}` : JSON.stringify(v); }

function drain(h, matrix = h.cam.matrix, max = 1000) {
  let frames = 0;
  do { h.layer.render(h.gl, matrix); frames++; } while (h.layer.getTelemetry().queuedUploads && frames < max);
  return frames;
}

const pxError = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// ==========================================================================================
// 1. WebGL2 state hygiene
// ==========================================================================================

describe("1. WebGL2 state hygiene spy", () => {
  test("onAdd: GLSL self-test, programs and LUT leave a dirty MapLibre context byte-for-byte intact", (t) => {
    const h = setup(t, { dirty: true });
    assertSameState(h.gl.state(), h.initial);
    assert.deepEqual(h.gl.violations, []);
    const tel = h.layer.getTelemetry();
    assert.equal(tel.selfTest.tested, true, "the R32UI decode / LUT readback probe ran on MapLibre's context");
    assert.equal(tel.selfTest.df64Verified, true, "the df64 TwoSum transform-feedback probe ran");
    assert.ok(tel.stateHygiene.checks >= 2 && tel.stateHygiene.leaks === 0);
    // The probe's FBO, TF object, buffers and textures are gone; only the layer's programs and LUT live.
    assert.deepEqual(h.gl.live(h.firstId), { Program: 3, Texture: 1 });
    assert.equal(h.init.relay, true);
    assert.equal(h.init.capabilities.maxTextureSize, 8192);
  });

  const variants = [
    { name: "R32UI data", rgba: false, hillshade: false, mesh: false },
    { name: "R32UI data + hillshade", rgba: false, hillshade: true, mesh: false },
    { name: "R32UI data + mesh overlay", rgba: false, hillshade: true, mesh: true },
    { name: "RGBA8 true-color", rgba: true, hillshade: false, mesh: false },
  ];
  for (const v of variants) {
    test(`render(): ${v.name} uploads and draws restore every touched state`, (t) => {
      const h = setup(t, { dirty: true, layer: { hillshade: v.hillshade, showMesh: v.mesh, verifyState: "always" } });
      const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) });
      feed(h.mirror, tiles, { rgba: v.rgba });
      h.mirror.flush(h.worker);
      for (const [i, arg] of [h.cam.matrix, { defaultProjectionData: { mainMatrix: h.cam.matrix } }].entries()) {
        h.gl.draws.length = 0;
        h.layer.render(h.gl, arg);
        assertSameState(h.gl.state(), h.initial, `frame ${i}`);
        assert.ok(h.gl.draws.length >= tiles.length, `frame ${i} drew ${h.gl.draws.length}`);
      }
      assert.deepEqual(h.gl.violations, [], "uploads saw default unpack state; draws saw the compositing state");
      assert.ok(h.gl.uploads.length >= 16, "strips and gutters were uploaded");
      const draw = h.gl.draws[0];
      assert.equal(draw.texture.format, v.rgba ? h.gl.RGBA8 : h.gl.R32UI);
      if (!v.rgba) assert.equal(draw.lut.format, h.gl.RGBA8, "the LUT is bound on unit 1");
      if (v.mesh) assert.ok(h.gl.draws.some((d) => d.uniforms.u_cells !== undefined), "mesh overlay pass drew");
      if (!v.rgba) assert.equal(draw.uniforms.u_hillshade[2], v.hillshade ? 1 : 0);
      const tel = h.layer.getTelemetry();
      assert.equal(tel.stateHygiene.ok, true);
      assert.equal(tel.stateHygiene.leaks, 0);
      assert.ok(tel.stateHygiene.checks >= 4);
    });
  }

  test("an exception mid-upload still restores state (and triggers a resync)", (t) => {
    const h = setup(t, { dirty: true });
    const errors = [];
    h.layer.on("error", (e) => errors.push(e.message));
    const [tile] = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), nx: 1, ny: 1 });
    feed(h.mirror, [tile]);
    h.mirror.flush(h.worker);
    // A strip for a tile that was never in a manifest: the replay throws inside render().
    h.worker.emit({ type: "relay", epoch: h.init.epoch, bytes: 256, ops: [
      { op: "strip", desc: [1, 9, 0, 9, 9, 0, 1, 64, 64, 3], values: new Uint32Array(64) }] });
    h.layer.render(h.gl, h.cam.matrix);
    assertSameState(h.gl.state(), h.initial);
    assert.equal(errors.length, 1);
    const resync = h.worker.last("relayResync");
    assert.ok(resync && resync.epoch > h.init.epoch, "the host asked the worker for a fresh epoch");
    assert.equal(h.layer.getTelemetry().resyncs, 1);
  });

  test("the hygiene check is not vacuous: GLStateGuard.diff reports a leaked binding", () => {
    const gl = new MockWebGL2();
    const guard = new GLStateGuard(gl);
    guard.save();
    gl.enable(gl.BLEND);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.activeTexture(gl.TEXTURE0);
    const leaked = GLStateGuard.diff(gl, guard.saved);
    assert.deepEqual(leaked.sort(), ["BLEND", "UNPACK_FLIP_Y_WEBGL", "textures[1]"].sort());
    assert.deepEqual(guard.restore(true), []);
    assert.deepEqual(GLStateGuard.diff(gl, GLStateGuard.snapshot(gl)), []);
  });
});

// ==========================================================================================
// 2. MapLibre v4 & v5 matrix math
// ==========================================================================================

describe("2. MapLibre v4/v5 matrices, pitch, bearing, world copies and df64", () => {
  test("EPSG:3857 (Y up, ±CAP) maps onto MapLibre Mercator units ([0,1], Y down)", () => {
    assert.deepEqual(toMercatorUnits(-CAP, CAP), [0, 0]);
    assert.deepEqual(toMercatorUnits(CAP, -CAP), [1, 1]);
    assert.deepEqual(toMercatorUnits(0, 0), [0.5, 0.5]);
    for (const [lng, lat] of [[13.4, 52.52], [-122.4, 37.77], [179.99, -77.4], [0, 85]]) {
      const [x, y] = lonLatTo3857(lng, lat);
      const [mx, my] = toMercatorUnits(x, y);
      assert.ok(Math.abs(mx - mercX(lng)) < 1e-15 && Math.abs(my - mercY(lat)) < 1e-12, `${lng},${lat}`);
      const [bx, by] = fromMercatorUnits(mx, my);
      assert.ok(Math.abs(bx - x) < 1e-8 && Math.abs(by - y) < 1e-8);
    }
  });

  test("v4 mat4 (Float64Array / Float32Array / number[]) and v5 options are equivalent; globe is refused", () => {
    const { matrix, viewProj, worldSize } = maplibreMatrix({ ...VIEW, pitch: 50, bearing: -20 });
    const ref = extractMatrix(matrix);
    assert.equal(ref.version, 4);
    assert.deepEqual(extractMatrix(Array.from(matrix)).matrix, ref.matrix);
    assert.deepEqual(extractMatrix({ defaultProjectionData: { mainMatrix: matrix, fallbackMatrix: matrix } }).matrix, ref.matrix);
    const v5 = extractMatrix({ modelViewProjectionMatrix: viewProj }, worldSize);
    for (let i = 0; i < 16; i++) assert.ok(Math.abs(v5.matrix[i] - matrix[i]) <= 1e-9 * Math.abs(matrix[i]) + 1e-12, `m[${i}]`);
    const f32 = extractMatrix(Float32Array.from(matrix));
    assert.equal(f32.matrix.length, 16);
    const globe = extractMatrix({ defaultProjectionData: { mainMatrix: new Float64Array(16).fill(1), fallbackMatrix: matrix } });
    assert.equal(globe.projection, "globe");
    assert.equal(extractMatrix(null), null);
    assert.equal(extractMatrix({}), null);
  });

  test("render(gl, mat4) and render(gl, { defaultProjectionData }) issue identical draws", (t) => {
    const results = [];
    for (const variant of ["v4", "v4-array", "v5-main", "v5-mvp"]) {
      const h = setup(t);
      const cam = maplibreMatrix({ ...VIEW, pitch: 55, bearing: 33, width: h.gl.drawingBufferWidth, height: h.gl.drawingBufferHeight });
      feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
      h.mirror.flush(h.worker);
      const arg = variant === "v4" ? cam.matrix : variant === "v4-array" ? Array.from(cam.matrix)
        : variant === "v5-main" ? { defaultProjectionData: { mainMatrix: cam.matrix, fallbackMatrix: cam.matrix }, farZ: 1, nearZ: 0 }
        : { modelViewProjectionMatrix: cam.viewProj };
      h.layer.render(h.gl, arg);
      results.push(h.gl.draws.map((d) => [Array.from(d.uniforms.u_matrix), d.uniforms.u_origin_hi, d.uniforms.u_origin_lo]));
      assert.equal(h.layer.getTelemetry().apiVersion, variant.startsWith("v4") ? 4 : 5);
    }
    assert.ok(results[0].length >= 4);
    assert.deepEqual(results[1], results[0]);
    assert.deepEqual(results[2], results[0]);
    // The pixel-space MVP path rescales by worldSize in doubles: same draws to float32 rounding.
    results[3].forEach((d, i) => d[0].forEach((v, j) => assert.ok(Math.abs(v - results[0][i][0][j]) <= 1e-6 * Math.abs(v) + 1e-12)));

    const h = setup(t);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, { defaultProjectionData: { mainMatrix: new Float64Array(16).fill(0.5), fallbackMatrix: h.cam.matrix } });
    assert.equal(h.gl.draws.length, 0, "globe projection: Mercator meshes are not drawn on the sphere");
    assert.equal(h.layer.getTelemetry().projection, "globe");
  });

  test("camera center and visible bounds are exact under pitch and bearing", () => {
    const W = 1024, H = 768;
    for (const pitch of [0, 30, 60, 75]) {
      for (const bearing of [0, 37, 90, -135, 180]) {
        const { matrix, worldSize } = maplibreMatrix({ ...VIEW, pitch, bearing, width: W, height: H });
        const [cx, cy] = lonLatTo3857(VIEW.lng, VIEW.lat);
        const c = cameraCenter3857(matrix);
        assert.ok(Math.hypot(c[0] - cx, c[1] - cy) < 1e-6, `center p${pitch} b${bearing}`);
        const view = visibleBounds3857(matrix, W, H);
        const [x0, y0, x1, y1] = view.bounds;
        assert.ok(x0 < cx && cx < x1 && y0 < cy && cy < y1);
        const res = WORLD / worldSize;
        assert.ok(Math.abs(view.resolution / res - 1) < 1e-6, `center ground resolution p${pitch} b${bearing}`);
        // Bottom screen corners are on the ground: unprojected onto z = 0 they project back to the same NDC.
        const inv = invert4(matrix);
        for (const [nx, ny] of [[-1, -1], [1, -1], [0, 0]]) {
          const n = transform4(inv, nx, ny, -1, 1), f = transform4(inv, nx, ny, 1, 1);
          const a = n.map((v) => v / n[3]), b = f.map((v) => v / f[3]), s = a[2] / (a[2] - b[2]);
          const ground = [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])];
          const [gx, gy] = fromMercatorUnits(ground[0], ground[1]);
          assert.ok(gx >= x0 - 1e-6 && gx <= x1 + 1e-6 && gy >= y0 - 1e-6 && gy <= y1 + 1e-6, "inside the bounds");
          const back = transform4(matrix, ground[0], ground[1]);
          assert.ok(Math.abs(back[0] / back[3] - nx) < 1e-9 && Math.abs(back[1] / back[3] - ny) < 1e-9, `NDC round trip p${pitch}`);
        }
        if (pitch === 0) {
          const [hx, hy] = bearing % 180 === 0 ? [W / 2 * res, H / 2 * res] : bearing % 90 === 0 ? [H / 2 * res, W / 2 * res] : [NaN, NaN];
          if (!Number.isNaN(hx)) {
            assert.ok(Math.abs(x1 - x0 - 2 * hx) < 1e-6 * hx && Math.abs(y1 - y0 - 2 * hy) < 1e-6 * hy, `extent b${bearing}`);
          }
        } else if (bearing === 0) {
          assert.ok(y1 - cy > cy - y0, "the far (top) side of a pitched view is longer");
        }
      }
    }
  });

  test("planViewport sizes the worker query from the center resolution and caps steep pitch", () => {
    const W = 1024, H = 768;
    const flat = planViewport(maplibreMatrix({ ...VIEW, width: W, height: H }).matrix, W, H);
    assert.equal(flat.width, W);
    assert.equal(flat.height, H);
    assert.equal(flat.clamped, false);
    const steep = planViewport(maplibreMatrix({ ...VIEW, pitch: 80, width: W, height: H }).matrix, W, H);
    assert.ok(steep.width * steep.height <= 2.5 * W * H + 2 * (W + H), "pixel budget");
    assert.ok(steep.clamped);
    const rotated = planViewport(maplibreMatrix({ ...VIEW, bearing: 45, width: W, height: H }).matrix, W, H);
    const diag = (W + H) / Math.SQRT2;
    assert.ok(Math.abs(rotated.width - diag) <= 2 && Math.abs(rotated.height - diag) <= 2, "45° bearing → rotated bbox");
    const world = planViewport(maplibreMatrix({ lng: 0, lat: 0, zoom: 0, width: 2048, height: 1024 }).matrix, 2048, 1024);
    assert.deepEqual([world.bounds[0], world.bounds[2]], [-CAP, CAP], "wider than the world: one canonical copy");
    assert.ok(world.bounds[1] >= -CAP && world.bounds[3] <= CAP);
  });

  test("drawn vertices land where MapLibre projects them (pitch 60°, bearing 37°)", (t) => {
    const h = setup(t);
    const W = h.gl.drawingBufferWidth, H = h.gl.drawingBufferHeight;
    const cam = maplibreMatrix({ ...VIEW, pitch: 60, bearing: 37, width: W, height: H });
    const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), w: 128, h: 128 });
    feed(h.mirror, tiles);
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, cam.matrix);
    const byVao = new Map([...h.layer._renderer.tiles.values()].map((r) => [r.vao, tiles.find((s) => s.tx === r.tx && s.ty === r.ty)]));
    let checked = 0;
    for (const d of h.gl.draws) {
      const spec = byVao.get(d.vao);
      const [l, b, r, top] = spec.extent;
      for (const [x, y] of [[l, b], [r, b], [r, top], [l, top], [(l + r) / 2, (b + top) / 2]]) {
        const [xh, xl] = splitDf64(x), [yh, yl] = splitDf64(y);
        const gpu = emulateVertexF32(d.uniforms.u_matrix, d.uniforms.u_origin_hi, d.uniforms.u_origin_lo, [xh, yh], [xl, yl]);
        const [mx, my] = toMercatorUnits(spec.origin[0] + x, spec.origin[1] + y);
        const truth = transform4(cam.matrix, mx, my);
        assert.ok(pxError(clipToScreen(gpu, W, H), clipToScreen(truth, W, H)) < 1e-3, "sub-milli-pixel agreement");
        checked++;
      }
    }
    assert.ok(checked >= 20);
  });

  test("world copies: antimeridian crossing and zoomed-out wrap draw k ∈ {−1, 0, +1}", (t) => {
    // Camera just west of +180°: a tile just east of −180° must be drawn one world to the east.
    const view = { lng: 179.97, lat: 10, zoom: 13 };
    const h = setup(t, { view });
    const res = resAt(view.zoom), size = 64 * res;
    const east = { id: 0, ifd: 0, tx: 0, ty: 0, w: 64, h: 64, origin: [-CAP, h.cy + size / 2], extent: [0, -size, size, 0] };
    const west = { id: 1, ifd: 0, tx: 1, ty: 0, w: 64, h: 64, origin: [CAP - size, h.cy + size / 2], extent: [0, -size, size, 0] };
    feed(h.mirror, [east, west]);
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, h.cam.matrix);
    const tel = h.layer.getTelemetry();
    assert.deepEqual(tel.worldCopies, [0, 1]);
    for (const d of h.gl.draws) {
      const rx = d.uniforms.u_origin_hi[0] + d.uniforms.u_origin_lo[0];
      assert.ok(Math.abs(rx) < 2 * size + 3000, `copy drawn next to the camera (rx=${rx})`);
    }
    assert.deepEqual(worldCopyRange(-CAP, 0, size, CAP - 5000, CAP + 5000), [1, 1]);
    assert.deepEqual(worldCopyRange(CAP - size, 0, size, CAP - 5000, CAP + 5000), [0, 0]);

    // Zoom 0 on a 2048 px canvas shows four worlds: one global tile is drawn at k = −1, 0, +1 (and beyond).
    const z0 = setup(t, { view: { lng: 0, lat: 0, zoom: 0 }, gl: { width: 2048, height: 512 } });
    const globe = { id: 0, ifd: 0, tx: 0, ty: 0, w: 64, h: 64, origin: [-CAP, CAP], extent: [0, -WORLD, WORLD, 0] };
    feed(z0.mirror, [globe]);
    z0.mirror.flush(z0.worker);
    z0.layer.render(z0.gl, z0.cam.matrix);
    const copies = z0.layer.getTelemetry().worldCopies;
    for (const k of [-1, 0, 1]) assert.ok(copies.includes(k), `copy ${k} in ${copies}`);
    z0.gl.draws.length = 0;
    z0.map.worldCopies = false;
    z0.layer.render(z0.gl, z0.cam.matrix);
    assert.deepEqual(z0.layer.getTelemetry().worldCopies, [0], "renderWorldCopies: false draws one world");
  });

  for (const zoom of [18, 20, 22]) {
    test(`df64: z${zoom} pitched vertices are sub-millimeter exact where float32 would jitter`, () => {
      const W = 1280, H = 800;
      const view = { lng: 13.4049541, lat: 52.5200066, zoom, pitch: 45, bearing: 30, width: W, height: H };
      const { matrix } = maplibreMatrix(view);
      const center = cameraCenter3857(matrix);
      const u64 = relativeMatrix(matrix, center), u32 = Float32Array.from(u64);
      const m32 = Float32Array.from(matrix);
      const res = resAt(zoom);
      let worst = 0, naiveWorst = 0, scored = 0;
      // A tile origin ~250 px south-west of the camera (irrational sub-pixel parts), vertices over ±300 px.
      const origin = [center[0] - 237.123456789 * res, center[1] - 111.987654321 * res];
      for (let i = 0; i < 25; i++) {
        const off = [((i % 5) - 2) * 150 * res + 0.0123 * i * res, (Math.floor(i / 5) - 2) * 150 * res - 0.0098 * i * res];
        const [ohx, olx] = splitDf64(origin[0] - center[0]), [ohy, oly] = splitDf64(origin[1] - center[1]);
        const [vhx, vlx] = splitDf64(off[0]), [vhy, vly] = splitDf64(off[1]);
        const gpu = clipToScreen(emulateVertexF32(u32, [ohx, ohy], [olx, oly], [vhx, vhy], [vlx, vly]), W, H);
        const [mx, my] = toMercatorUnits(origin[0] + off[0], origin[1] + off[1]);
        const clip = transform4(matrix, mx, my), truth = clipToScreen(clip, W, H);
        if (!(clip[3] > 0) || truth[0] < -W || truth[0] > 2 * W || truth[1] < -H || truth[1] > 2 * H) continue;
        scored++;
        worst = Math.max(worst, pxError(gpu, truth));
        // Naive single-precision path: absolute Mercator coordinates and matrix in float32.
        const f = Math.fround, fx = f(mx), fy = f(my);
        const naive = [0, 1, 3].map((r) => f(f(f(m32[r] * fx) + f(m32[4 + r] * fy)) + m32[12 + r]));
        naiveWorst = Math.max(naiveWorst, pxError(clipToScreen([naive[0], naive[1], 0, naive[2]], W, H), truth));
      }
      assert.ok(scored >= 20, `${scored} on-screen vertices`);
      assert.ok(worst < 0.01, `df64 error ${worst} px`);
      assert.ok(worst * res < 1e-3, `df64 error ${worst * res} m`);
      assert.ok(naiveWorst > 1, `float32 reference error ${naiveWorst} px proves the test is sensitive`);
    });
  }

  test("uploaded camera-relative origins equal (origin + k·WORLD − center) to df64 precision", (t) => {
    const h = setup(t, { view: { ...VIEW, zoom: 21 } });
    const cam = maplibreMatrix({ ...VIEW, zoom: 21, width: h.gl.drawingBufferWidth, height: h.gl.drawingBufferHeight });
    const tiles = tilesAround(h.cx + 0.123456, h.cy - 0.654321, { res: resAt(21) });
    feed(h.mirror, tiles);
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, cam.matrix);
    const center = cameraCenter3857(cam.matrix);
    for (const d of h.gl.draws) {
      const rx = d.uniforms.u_origin_hi[0] + d.uniforms.u_origin_lo[0], ry = d.uniforms.u_origin_hi[1] + d.uniforms.u_origin_lo[1];
      const tile = tiles.find((s) => Math.abs(s.origin[0] - center[0] - rx) < 1e-6 && Math.abs(s.origin[1] - center[1] - ry) < 1e-6);
      assert.ok(tile, `origin (${rx}, ${ry}) matches a tile to a micrometer`);
      assert.ok(Math.abs(Math.fround(rx) - rx) < 1e-3, "hi word carries the magnitude, lo the residual");
    }
  });
});

// ==========================================================================================
// 3. Bounded upload queue and zero-leak onRemove
// ==========================================================================================

describe("3. Bounded upload budget and zero-leak onRemove()", () => {
  test("a large relay batch is spread over frames within the byte budget; repaints only while work remains", (t) => {
    const budget = 64 * 1024;
    const h = setup(t, { layer: { uploadBudget: { bytes: budget, ms: 1e9 } } });
    const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), w: 256, h: 256 });
    feed(h.mirror, tiles);
    const ops = h.mirror.flush(h.worker);
    const total = ops.reduce((s, op) => s + (op.values?.byteLength ?? op.bytes?.byteLength ?? op.lut?.byteLength ?? 0), 0);
    assert.ok(total > 15 * budget, `batch of ${total} B`);
    const repaintsAfterBatch = h.map.repaints;
    let frames = 0, previous = 0, acked = 0;
    const perFrame = [];
    while (h.layer.getTelemetry().queuedUploads && frames < 200) {
      const before = h.map.repaints, acks = h.worker.of("relayAck").length;
      h.layer.render(h.gl, h.cam.matrix);
      frames++;
      const tel = h.layer.getTelemetry();
      perFrame.push(tel.uploadedBytes - previous);
      previous = tel.uploadedBytes;
      assert.equal(h.worker.of("relayAck").length, acks + 1, "every draining frame acks the worker");
      acked += h.worker.last("relayAck").bytes;
      assert.equal(h.map.repaints - before, tel.queuedUploads ? 1 : 0, `frame ${frames}: repaint iff work remains`);
    }
    assert.equal(acked, total, "acks return exactly the relayed bytes (worker backpressure)");
    assert.ok(perFrame.every((b) => b <= budget + 16 * 1024), `per-frame bytes ${perFrame}`);
    assert.ok(frames >= Math.floor(total / (budget + 16 * 1024)), `${frames} frames`);
    assert.equal(h.layer.getTelemetry().maxUploadBytesPerFrame <= budget + 16 * 1024, true);
    assert.ok(repaintsAfterBatch >= 1, "the arriving batch requested one repaint");
    const settled = h.map.repaints;
    for (let i = 0; i < 10; i++) h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.map.repaints, settled, "drained: no further repaints");
    assert.ok(h.gl.draws.length > 0);
  });

  test("the millisecond budget bounds slow uploads (at least one op per frame)", (t) => {
    const h = setup(t, { layer: { uploadBudget: { bytes: Infinity, ms: 3 } } });
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    const ops = h.mirror.flush(h.worker);
    let clock = 0;
    t.mock.method(performance, "now", () => (clock += 1));
    let frames = 0, last = 0;
    while (h.layer.getTelemetry().queuedUploads && frames < 200) {
      h.layer.render(h.gl, h.cam.matrix);
      const tel = h.layer.getTelemetry();
      assert.ok(tel.uploadedOps - last >= 1 && tel.uploadedOps - last <= 3, `ops this frame: ${tel.uploadedOps - last}`);
      last = tel.uploadedOps;
      frames++;
    }
    assert.equal(last, ops.length);
    assert.ok(frames >= ops.length / 3);
  });

  test("onRemove deletes every texture, buffer, VAO and program, removes listeners and terminates the worker", async (t) => {
    const h = setup(t, { dirty: true, layer: { showMesh: true, hillshade: true } });
    const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), nx: 3, ny: 3 });
    feed(h.mirror, tiles);
    h.mirror.flush(h.worker);
    drain(h);
    const live = h.gl.live(h.firstId);
    assert.ok(live.Texture >= 10 && live.Buffer >= 9 && live.VertexArray === 9 && live.Program === 3, JSON.stringify(live));
    assert.ok(h.map.listenerCount() >= 2);
    h.layer.onRemove(h.map, h.gl);
    assert.deepEqual(h.gl.live(h.firstId), {}, "0 leaked GL objects");
    assert.deepEqual(h.gl.violations, [], "no double deletes, no use-after-delete");
    assertSameState(h.gl.state(), h.initial);
    assert.equal(h.worker.terminated, true);
    assert.equal(h.map.listenerCount(), 0);
    // Late worker messages and MapLibre frames after removal are inert.
    const calls = h.gl.calls.length;
    h.worker.onmessage?.({ data: { type: "relay", epoch: 1, ops: [], bytes: 0 } });
    h.layer.render(h.gl, h.cam.matrix);
    await sleep(450); // past any debounced re-plan: FakeWorker throws on postMessage after terminate
    assert.equal(h.gl.calls.length, calls);
    assert.equal(h.layer.getTelemetry().state, "removed");
    // The same instance can be added again (fresh worker, fresh GPU objects).
    h.layer.onAdd(h.map, h.gl);
    assert.equal(h.workers.length, 2);
    assert.equal(h.workers[1].posted[0].type, "init");
    h.layer.onRemove(h.map, h.gl);
    assert.deepEqual(h.gl.live(h.firstId), {});
  });

  test("relay batches of a stale epoch are dropped without acknowledgement", (t) => {
    const h = setup(t);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker, h.init.epoch + 7);
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.worker.of("relayAck").length, 0);
    assert.equal(h.layer.getTelemetry().activeTiles, 0);
  });
});

// ==========================================================================================
// 4. Idleness
// ==========================================================================================

describe("4. Idleness guarantee (no rAF spin)", () => {
  test("once drained, MapLibre frames request no repaints, re-plans or acks", (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const raf = t.mock.fn();
    globalThis.requestAnimationFrame = raf;
    t.after(() => { delete globalThis.requestAnimationFrame; });
    const h = setup(t);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    drain(h);
    t.mock.timers.tick(1000);
    const plans = h.worker.of("nativeTiles3857").length;
    assert.equal(plans, 1, "the first camera produced exactly one worker query");
    const repaints = h.map.repaints, acks = h.worker.of("relayAck").length, posts = h.worker.posted.length;
    for (let i = 0; i < 120; i++) {
      h.layer.render(h.gl, h.cam.matrix);
      t.mock.timers.tick(16);
    }
    t.mock.timers.tick(10_000);
    assert.equal(h.map.repaints, repaints, "0 repaints scheduled while idle");
    assert.equal(h.worker.of("relayAck").length, acks);
    assert.equal(h.worker.posted.length, posts, "no worker traffic while idle");
    assert.equal(raf.mock.callCount(), 0, "requestAnimationFrame is never used");
    assert.ok(h.gl.draws.length >= 120 * 4, "every MapLibre frame still draws the tiles");
    assert.equal(h.layer.getTelemetry().state, "streaming", "the scripted query never sent 'done'");
    h.worker.emit({ type: "done", totalBytesIn: 1234, httpGets: 3, viewportId: 1 });
    assert.equal(h.layer.getTelemetry().state, "idle");
    assert.equal(h.map.repaints, repaints, "'done' alone does not repaint");

    // A camera move re-plans once after the debounce, without the layer forcing frames.
    const moved = maplibreMatrix({ ...VIEW, lng: VIEW.lng + 0.01, width: h.gl.drawingBufferWidth, height: h.gl.drawingBufferHeight });
    for (let i = 0; i < 5; i++) { h.layer.render(h.gl, moved.matrix); t.mock.timers.tick(10); }
    t.mock.timers.tick(500);
    assert.equal(h.worker.of("nativeTiles3857").length, plans + 1);
    assert.equal(h.map.repaints, repaints);
  });

  test("repaints are requested only for new data or changed settings", (t) => {
    const h = setup(t);
    const r0 = h.map.repaints;
    h.worker.emit({ type: "progress", bytesIn: 10 });
    h.worker.emit({ type: "nativeView", rowStreaming: true, proof: {} });
    assert.equal(h.map.repaints, r0, "progress / view messages do not repaint");
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    assert.equal(h.map.repaints, r0 + 1, "a relay batch repaints once");
    drain(h);
    const r1 = h.map.repaints;
    h.layer.setOpacity(0.5);
    assert.equal(h.map.repaints, r1 + 1);
    h.layer.setOpacity(0.5);
    assert.equal(h.map.repaints, r1 + 1, "unchanged opacity: no repaint");
    h.layer.setHillshade(true);
    assert.equal(h.map.repaints, r1 + 2);
  });

  test("the mesh-overlay strip flash animates for 300 ms, then stops repainting", (t) => {
    let clock = 1000;
    t.mock.method(performance, "now", () => clock);
    const h = setup(t, { layer: { showMesh: true } });
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    drain(h);
    const r0 = h.map.repaints;
    clock += 100;
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.map.repaints, r0 + 1, "flash in progress");
    clock += 400;
    h.layer.render(h.gl, h.cam.matrix);
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.map.repaints, r0 + 1, "flash finished: idle");
  });
});

// ==========================================================================================
// 5. Context loss / restore
// ==========================================================================================

describe("5. webglcontextlost / webglcontextrestored", () => {
  test("in-place recovery (MapLibre v4): GPU cache rebuilt, worker resynced, tiles re-uploaded, 0 leaks", (t) => {
    const h = setup(t, { dirty: true });
    const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) });
    feed(h.mirror, tiles);
    h.mirror.flush(h.worker);
    drain(h);
    assert.ok(h.gl.draws.length >= 4);

    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    assert.equal(h.layer.getTelemetry().state, "context-lost");
    const calls = h.gl.calls.length;
    h.layer.render(h.gl, h.cam.matrix);
    h.mirror.flush(h.worker); // nothing pending, harmless
    feed(h.mirror, tiles, { style: false });
    h.mirror.flush(h.worker); // in flight from the old epoch: dropped
    assert.equal(h.gl.calls.length, calls, "no GL calls on a lost context");
    const inspectLost = h.layer.inspectRendered([VIEW.lng, VIEW.lat]);
    assert.equal(inspectLost, null);

    h.gl.restoreContext();
    const restoredState = h.gl.state(); // a restored context starts from defaults
    const sinceRestore = h.gl.nextId;
    h.map.fire("webglcontextrestored");
    const resync = h.worker.last("relayResync");
    assert.ok(resync && resync.epoch > h.init.epoch);
    assert.deepEqual(h.gl.live(sinceRestore), { Program: 3, Texture: 1 }, `programs + LUT rebuilt ${JSON.stringify(h.gl.objects.filter((o) => o.id >= sinceRestore).map((o) => [o.type, o.id, o.deleted, o.gen]))}`);

    // The worker answers with a fresh epoch from an empty mirror: every visible tile again.
    const fresh = relayMirror(h.init.capabilities, resync.epoch);
    feed(fresh, tiles);
    fresh.flush(h.worker);
    h.gl.draws.length = 0;
    drain(h);
    assert.ok(h.gl.draws.length >= 4, "tiles drawn again after restore");
    assert.ok(h.gl.draws.every((d) => h.gl.alive(d.texture) && h.gl.alive(d.lut)), "only new-context objects are used");
    assert.deepEqual(h.gl.violations, []);
    assertSameState(h.gl.state(), restoredState);
    const tel = h.layer.getTelemetry();
    assert.equal(tel.contextLosses, 1);
    assert.equal(tel.contextRestores, 1);
    assert.equal(tel.stateHygiene.leaks, 0);
    h.layer.onRemove(h.map, h.gl);
    assert.deepEqual(h.gl.live(sinceRestore), {});
  });

  test("MapLibre v5: onRemove on a lost context makes no GL calls, then the layer re-adds itself below labels", (t) => {
    const h = setup(t);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    drain(h);
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    const calls = h.gl.calls.length;
    h.layer.onRemove(h.map, h.gl); // v5 destroys the style on loss
    assert.equal(h.gl.calls.length, calls);
    assert.equal(h.worker.terminated, true);
    h.map.layers = ["background", "labels"];
    h.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    assert.equal(h.map.added?.layer, h.layer);
    assert.equal(h.map.added.beforeId, "labels", "z-order preserved: raster stays under the labels");
    assert.equal(h.workers.length, 2, "a fresh worker streams again");
    assert.equal(h.layer.map, h.map);
    h.layer.onRemove(h.map, h.gl);
  });

  test("a failing GLSL self-test is reported, not thrown, and leaves no GPU objects behind", (t) => {
    const errors = [];
    const gl = new MockWebGL2({ selfTestPixel: [0, 0, 0, 0] });
    const map = new FakeMap();
    const layer = new RastergeistLayer({ url: "https://example.test/a.tif", workerFactory: () => assert.fail("no worker") });
    layer.on("error", (e) => errors.push(e));
    const first = gl.nextId, initial = gl.state();
    layer.onAdd(map, gl);
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, /self-test failed/);
    assert.equal(layer.getTelemetry().state, "failed");
    layer.render(gl, maplibreMatrix(VIEW).matrix);
    layer.onRemove(map, gl);
    assert.deepEqual(gl.live(first), {});
    assertSameState(gl.state(), initial);
    // A WebGL1 context is reported the same way (MapLibre < 3 or a forced webgl1 canvas).
    const webgl1 = new RastergeistLayer({ workerFactory: () => assert.fail("no worker") });
    const fatal = [];
    webgl1.on("error", (e) => fatal.push(e));
    webgl1.onAdd(new FakeMap(), { getParameter() {} });
    assert.match(fatal[0].message, /requires a WebGL2 context/);
    assert.equal(fatal[0].fatal, true);
    webgl1.onRemove(new FakeMap(), {});
  });
});

// ==========================================================================================
// 6. Runtime controls and inspect()
// ==========================================================================================

describe("6. Runtime controls and inspect(lngLat)", () => {
  const style = (h) => h.worker.last("nativeStyle")?.style;

  test("setOpacity / setHillshade are uniform-only; setFilter / setColormap / setRange restyle the worker", (t) => {
    const h = setup(t);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    const posts = h.worker.posted.length;
    h.layer.setOpacity(0.25).setHillshade({ azimuth: 270, altitude: 30, strength: 0.5, exaggeration: 2 });
    assert.equal(h.worker.posted.length, posts, "no worker round trip for opacity / hillshade");
    drain(h);
    const d = h.gl.draws.at(-1).uniforms;
    assert.equal(d.u_opacity, 0.25);
    assert.deepEqual(d.u_hillshade, [0.5, 2, 1, 0]);
    lightVector(270, 30).forEach((v, i) => assert.ok(Math.abs(d.u_light[i] - v) < 1e-12));
    assert.ok(d.u_light[0] < -0.8 && Math.abs(d.u_light[1]) < 1e-12, "west light");
    h.layer.setOpacity(7).setHillshade(false);
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.gl.draws.at(-1).uniforms.u_opacity, 1, "opacity clamps to [0, 1]");
    assert.equal(h.gl.draws.at(-1).uniforms.u_hillshade[2], 0);
    assert.throws(() => h.layer.setOpacity("x"), RangeError);
    assert.throws(() => h.layer.setHillshade({ altitude: NaN }), RangeError);

    h.layer.setFilter("nearest");
    assert.equal(style(h).resample, 0);
    h.layer.setResample("bilinear");
    assert.equal(style(h).resample, 1);
    assert.throws(() => h.layer.setFilter("cubic"), RangeError);

    h.layer.setColormap("magma");
    assert.deepEqual([style(h).rampKind, style(h).discrete, style(h).paletteBytes], [3, false, null]);
    h.layer.setRamp("nlcd");
    assert.deepEqual([style(h).rampKind, style(h).discrete, style(h).resample], [4, true, 0], "categorical → nearest");
    h.layer.setColormap(["#000", "#ffffff"]);
    const lut = style(h).paletteBytes;
    assert.equal(lut.length, 1024);
    assert.deepEqual([...lut.subarray(0, 4)], [0, 0, 0, 255]);
    assert.deepEqual([...lut.subarray(1020)], [255, 255, 255, 255]);
    assert.equal(style(h).discrete, false);
    assert.deepEqual(colorRampLut(["rgb(0, 0, 255)", [255, 0, 0, 128]]).subarray(1020), Uint8Array.of(255, 0, 0, 128));
    assert.throws(() => h.layer.setColormap("rainbow-unicorn"), RangeError);
    assert.throws(() => h.layer.setColormap(["#zzz", "#000"]), TypeError);

    h.layer.setRange(10, 20);
    assert.deepEqual([style(h).vmin, style(h).vmax], [10, 20]);
    h.layer.setRange([-5, 5]);
    assert.deepEqual([style(h).vmin, style(h).vmax], [-5, 5]);
    assert.throws(() => h.layer.setRange(5, 5), RangeError);
    h.layer.setRange("auto");
    h.worker.emit({ type: "progress", bytesIn: 512, httpGets: 1 });
    assert.deepEqual([h.layer.getTelemetry().bytesFetched, h.layer.getTelemetry().httpRequests], [512, 1], "live run counted");
    h.worker.emit({ type: "done", viewportId: 1, totalBytesIn: 2048, httpGets: 2,
      sketch: { valid: 100, invalid: 0, min: 0, max: 50, mean: 20, stddev: 5, p2: 3.5, p50: 20, p98: 41.25, bins: [1, 2] } });
    assert.deepEqual([style(h).vmin, style(h).vmax], [3.5, 41.25], "auto range = viewport P2–P98");
    assert.equal(h.layer.getStyle().autoRange, false);
    assert.deepEqual(h.layer.getStyle().range, [3.5, 41.25]);
    const tel = h.layer.getTelemetry();
    assert.equal(tel.bytesFetched, 2048);
    assert.equal(tel.httpRequests, 2);
    assert.equal(tel.sketch.p98, 41.25);
  });

  test("setUrl / setSource re-plan the worker query (scalar formula and 3-band RGB)", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix); // camera known
    h.layer.setUrl("https://example.test/b.tif", { formula: "b0 * 2", colormap: "grayscale", range: [0, 10] });
    let q = h.worker.last("nativeTiles3857");
    assert.deepEqual(q.sources, ["https://example.test/b.tif"]);
    assert.deepEqual(q.irBytes, compileFormula("b0 * 2", { b0: 0 }));
    assert.deepEqual([q.rampKind, q.vmin, q.vmax], [0, 0, 10]);
    assert.ok(q.bounds[0] < h.cx && h.cx < q.bounds[2] && q.bounds[1] < h.cy && h.cy < q.bounds[3]);
    assert.ok(q.width > 0 && q.height > 0);
    const rgb = ["https://example.test/r.tif", "https://example.test/g.tif", "https://example.test/b.tif"];
    h.layer.setSource({ url: rgb, rgb: true, gamma: 2, range: [0, 3000] });
    q = h.worker.last("nativeTiles3857");
    assert.deepEqual(q.sources, rgb);
    assert.equal(q.rgbIrBytes.length, 3);
    assert.equal(q.irBytes, undefined);
    assert.deepEqual([q.gamma, q.vmin, q.vmax, q.discrete], [2, 0, 3000, false]);
    const before = h.worker.of("nativeTiles3857").length;
    h.layer.setRange(100, 2000); // RGB stretch is baked into RGBA8 strips: re-plan, not restyle
    assert.equal(h.worker.of("nativeTiles3857").length, before + 1);
    assert.deepEqual(h.layer.getSource().urls, rgb);
    assert.throws(() => h.layer.setUrl("ftp://nope/x.tif"), TypeError);
    assert.throws(() => h.layer.setSource({ url: "https://example.test/x.tif", formula: "b0 +" }));
  });

  test("inspect([lng, lat]) reads the drawn R32UI texel and merges the engine's exact value", async (t) => {
    const h = setup(t);
    const res = resAt(VIEW.zoom);
    const tiles = tilesAround(h.cx, h.cy, { res });
    feed(h.mirror, tiles);
    h.mirror.flush(h.worker);
    drain(h);
    // Pixel (col 10, row 20) of tile 3 (south-east of the center).
    const tile = tiles[3];
    const x = tile.origin[0] + (10 + 0.5) * res, y = tile.origin[1] - (20 + 0.5) * res;
    const lng = (x / CAP) * 180, lat = (Math.atan(Math.exp((y / CAP) * Math.PI)) * 360) / Math.PI - 90;
    const pending = h.layer.inspect([lng, lat]);
    const req = h.worker.last("inspect");
    assert.ok(Math.abs(req.x - x) < 1e-6 && Math.abs(req.y - y) < 1e-6);
    h.worker.emit({ type: "inspected", seq: req.seq, x, y, exact: { kind: "scalar", valid: true, value: 3020.01, raw: 3020.01 } });
    const out = await pending;
    assert.equal(out.source, "gpu");
    assert.equal(out.valid, true);
    assert.equal(out.value, Math.fround(valueAt(tile, 20, 10)));
    assert.deepEqual(out.tile, { tx: 1, ty: 1, col: 10, row: 20 });
    assert.equal(out.exact.value, 3020.01);
    const sync = h.layer.inspectRendered({ lng, lat });
    assert.equal(sync.value, out.value);
    const far = h.layer.inspect({ lng: lng + 5, lat });
    h.worker.emit({ type: "inspected", seq: h.worker.last("inspect").seq, exact: null });
    assert.equal(await far, null, "nothing loaded there");
    await assert.rejects(h.layer.inspect("nowhere"), TypeError);
    assert.equal(await h.layer.inspect([0, 89.9]), null, "beyond the Mercator cap");
  });

  test("getSourceBounds / fitToSource probe the TIFF footprint; telemetry callback fires", async (t) => {
    const seen = [];
    const h = setup(t, { layer: { onTelemetry: (s) => seen.push(s) } });
    h.layer.render(h.gl, h.cam.matrix);
    const pending = h.layer.fitToSource({ padding: 10 });
    await Promise.resolve();
    const probe = h.worker.last("probe");
    assert.deepEqual(probe.sources, ["https://example.test/dem.tif"]);
    const [x0, y0] = lonLatTo3857(-10, -5), [x1, y1] = lonLatTo3857(20, 15);
    h.worker.emit({ type: "probed", seq: probe.seq, bounds: [[x0, y0, x1, y1, 100, 100]] });
    const b = await pending;
    assert.ok(Math.abs(b[0][0] + 10) < 1e-9 && Math.abs(b[1][1] - 15) < 1e-9);
    assert.deepEqual(h.map.fitted, b);
    h.worker.emit({ type: "error", message: "HTTP 403 Forbidden" });
    assert.equal(h.layer.getTelemetry().lastError, "HTTP 403 Forbidden");
    assert.ok(seen.length >= 1 && seen.at(-1).lastError === "HTTP 403 Forbidden");
  });

  test("CustomLayerInterface shape and option validation", () => {
    const layer = new RastergeistLayer({ id: "dem", url: "https://example.test/x.tif" });
    assert.equal(layer.id, "dem");
    assert.equal(layer.type, "custom");
    assert.equal(layer.renderingMode, "2d");
    for (const m of ["onAdd", "render", "onRemove"]) assert.equal(typeof layer[m], "function");
    assert.throws(() => layer.on("nope", () => {}), RangeError);
    assert.throws(() => new RastergeistLayer({ range: [3, 1] }), RangeError);
    assert.deepEqual(new RastergeistLayer({ colormap: "worldcover" }).getStyle().filter, "bilinear");
    assert.equal(new RastergeistLayer({ colormap: "worldcover" }).getStyle().discrete, true);
  });
});

// ==========================================================================================
// End-to-end: the real worker + WASM engine in relay mode
// ==========================================================================================

const wasmPath = [new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url),
  new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url)].find((u) => existsSync(u));

test("end to end: relay-mode worker decodes seam_3857.tif and the layer's cache mirrors it exactly",
  { skip: wasmPath ? false : "build rg_wasm.wasm (scripts/build-pages.sh) to run the WASM relay test" }, async (t) => {
    const wasm = await readFile(wasmPath);
    const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
    t.mock.method(globalThis, "fetch", async (url, options) => {
      if (String(url).endsWith(".wasm")) return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
      const [, a, b] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
      const end = Math.min(Number(b) + 1, tiff.length);
      return new Response(tiff.subarray(Number(a), end), { status: 206,
        headers: { "Content-Range": `bytes ${a}-${end - 1}/${tiff.length}` } });
    });
    const raf = t.mock.fn();
    const scope = { location: new URL("../host/worker.js", import.meta.url), postMessage: null };
    globalThis.self = scope;
    globalThis.requestAnimationFrame = raf;
    t.after(() => { delete globalThis.self; delete globalThis.requestAnimationFrame; });
    await import(new URL(`../host/worker.js?relay-e2e=${Date.now()}`, import.meta.url).href);
    // Bridge: layer <-> worker scope, asynchronously like a real MessagePort.
    const bridge = {
      onmessage: null, onerror: null, terminated: false, posted: [],
      postMessage(msg) { this.posted.push(msg); queueMicrotask(() => scope.onmessage({ data: msg })); },
      terminate() { this.terminated = true; },
    };
    scope.postMessage = (msg) => queueMicrotask(() => bridge.onmessage?.({ data: msg }));

    const gl = new MockWebGL2({ width: 512, height: 512 });
    const map = new FakeMap({ zoom: 21 });
    // seam_3857.tif: four 32x32 tiles covering x 1000..1064 m, y 1936..2000 m (1 m pixels). The camera
    // looks at the shared tile corner; the probe point is a pixel center inside the south-east tile.
    const toLngLat = (x, y) => [(x / CAP) * 180, (Math.atan(Math.exp((y / CAP) * Math.PI)) * 360) / Math.PI - 90];
    const [lng, lat] = toLngLat(1032, 1968);
    const probeAt = toLngLat(1041.5, 1957.5);
    const layer = new RastergeistLayer({ url: "https://tiles.test/seam.tif", range: [0, 256], colormap: "viridis",
      workerFactory: () => bridge, verifyState: "always" });
    const done = new Promise((resolve) => layer.on("done", resolve));
    const first = gl.nextId;
    layer.onAdd(map, gl);
    await new Promise((resolve) => layer.on("ready", resolve));
    const cam = maplibreMatrix({ lng, lat, zoom: 21.3, width: 512, height: 512 });
    layer.render(gl, cam.matrix);
    layer._plan(true);
    const deadline = performance.now() + 5000;
    await done;
    while ((layer.getTelemetry().queuedUploads || !layer.getTelemetry().activeTiles) && performance.now() < deadline) {
      layer.render(gl, cam.matrix);
      await sleep(1);
    }
    const tel = layer.getTelemetry();
    // Four fine tiles (plus any coarser underlay tile the planner keeps while they stream).
    assert.ok(tel.activeTiles >= 4 && tel.residentTiles >= 4, JSON.stringify(tel));
    assert.ok(tel.strips >= 4 && tel.uploadedBytes >= 4 * 32 * 32 * 4);
    assert.equal(tel.stateHygiene.leaks, 0);
    assert.deepEqual(gl.violations, []);
    assert.ok(gl.draws.length >= 4);
    assert.equal(raf.mock.callCount(), 0, "relay mode never schedules worker animation frames");
    // The host cache equals the worker mirror: same values under the cursor from both sides.
    const out = await layer.inspect(probeAt);
    assert.ok(out && out.valid, JSON.stringify(out));
    assert.equal(out.source, "gpu");
    assert.equal(out.value, out.exact.value, `drawn texel == engine readout ${JSON.stringify(out)}`);
    layer.onRemove(map, gl);
    assert.deepEqual(gl.live(first), {});
    assert.equal(bridge.terminated, true);
  });
