// MapLibre GL JS custom layer: WebGL2 state hygiene, v4/v5 matrix math (pitch, bearing, world
// copies, df64 at z18–z22), bounded uploads, idleness, context loss and runtime controls.
// Run: node --test js/tests/maplibre_layer.test.mjs
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { glob, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { deflateSync } from "node:zlib";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { acquireChromeLock } from "./chrome_lock.mjs";
import test, { describe } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";

import { RastergeistLayer } from "../maplibre/rastergeist-layer.js";
import {
  CAP, WORLD, GLStateGuard, SharedTileRenderer, TEXTURE_UNITS, cameraCenter3857, colorRampLut, emulateVertexF32, extractMatrix, frameGuardScope, fromMercatorUnits, invert4, lightVector, normalizeColormap, planViewport, relativeMatrix, splitDf64, toMercatorUnits, transform4, visibleBounds3857, worldCopyRange,
} from "../maplibre/internals.js";
import { compileFormula, lonLatTo3857 } from "../rastergeist.js";
import { mercator3857ToLonLat } from "../geo/mercator.js";
import {
  FakeMap, FakeWorker, MockWebGL2, clipToScreen, dirtyMapLibreState, drawnCopies, encodeR32ui, maplibreMatrix,
  mercX, mercY, relayMirror, stripDesc,
} from "./maplibre_harness.mjs";
import { PagedFixture, V4, encodeV4, takeSeq } from "./paged_harness.mjs";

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
  const tile = tiles[0], nx = Math.max(...tiles.map(t => t.tx)) + 1;
  const ny = Math.max(...tiles.map(t => t.ty)) + 1;
  const f = new PagedFixture({
    origin: tile.origin, res: tile.extent[2] / tile.w, pageLog2: 5, rgba, cells: 2,
    levels: [{ ifd: tile.ifd, dims: [tile.w * nx, tile.h * ny], tile: [tile.w, tile.h],
      value: (x, y) => {
        const t = tiles.find(t => t.tx === Math.floor(x/tile.w) && t.ty === Math.floor(y/tile.h));
        if (!t) return null;
        return rgba ? [180, 180, 180, 255] : valueAt(t, y % tile.h, x % tile.w);
      }}]
  });
  mirror.manifest(f.manifest());
  for (const t of tiles) for (let row = 0; row < t.h; row += rows) {
    mirror.upload(...f.strip(0, t.tx, t.ty, row, rows));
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
    // The probe takes the path every tile draw takes: its origin is a per-instance attribute.
    assert.ok(h.gl.calls.some(([name, , , , instances]) => name === "drawArraysInstanced" && instances === 1));
    assert.equal(h.gl.calls.filter(([name, , divisor]) => name === "vertexAttribDivisor" && divisor === 1).length, 2);
    assert.ok(tel.stateHygiene.checks >= 2 && tel.stateHygiene.leaks === 0);
    // The probe's FBO, TF object, buffers and textures are gone; only the layer's programs, LUT and
    // world-copy origin buffer live.
    assert.deepEqual(h.gl.live(h.firstId), { Buffer: 1, Program: 3, Texture: 1 });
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
      const h = setup(t, { dirty: true, layer: { hillshade: v.hillshade, showMesh: v.mesh, verifyState: "always", uploadBudget: { bytes: Infinity, ms: Infinity } } });
      const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) });
      feed(h.mirror, tiles, { rgba: v.rgba });
      h.mirror.flush(h.worker);
      for (const [i, arg] of [h.cam.matrix, { defaultProjectionData: { mainMatrix: h.cam.matrix } }].entries()) {
        h.gl.draws.length = 0;
        h.layer.render(h.gl, arg);
        assertSameState(h.gl.state(), h.initial, `frame ${i}`);
        assert.ok(h.gl.draws.length === (v.mesh ? 2 : 1), `frame ${i} drew ${h.gl.draws.length}`);
      }
      assert.deepEqual(h.gl.violations, [], "uploads saw default unpack state; draws saw the compositing state");
      assert.ok(h.gl.uploads.length >= 16, "page segments were uploaded");
      const draw = h.gl.draws[0];
      assert.equal(draw.pool.format, v.rgba ? h.gl.RGBA8 : h.gl.R32UI);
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
    // The bad strip is the last op: on a slow machine the per-frame time budget would defer it.
    const h = setup(t, { dirty: true, layer: { uploadBudget: { bytes: Infinity, ms: Infinity } } });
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

  test("a bound PIXEL_PACK_BUFFER and dirty PACK_* survive the self-test readback without INVALID_OPERATION", (t) => {
    const h = setup(t, { dirty: true });
    assert.ok(h.initial.packBuffer && h.initial.pixel.PACK_ROW_LENGTH === 9, "MapLibre-like dirty pack state");
    assert.ok(h.gl.calls.some(([name]) => name === "readPixels"), "the probe read its pixel back");
    assert.deepEqual(h.gl.violations, [], "readPixels saw no pack buffer and default PACK_* state");
    assert.equal(h.layer.getTelemetry().selfTest.tested, true);
    assertSameState(h.gl.state(), h.initial);
    assert.equal(h.gl.state().packBuffer, h.objects.packBo, "the pack buffer is rebound afterwards");
  });

  test("a driver that drops TwoSum's error term fails the instanced df64 probe, and the layer with it", (t) => {
    const h = setup(t, { dirty: true, gl: { df64: false } });
    const tel = h.layer.getTelemetry();
    assert.equal(tel.state, "failed");
    assert.match(tel.lastError, /df64 TwoSum precision probe failed/);
    assert.deepEqual(h.gl.live(h.firstId), {}, "the probe's objects are gone");
    assertSameState(h.gl.state(), h.initial);
    assert.deepEqual(h.gl.violations, []);
  });

  test("a failed program link frees the programs linked before it", () => {
    for (const failAt of [1, 2, 3]) {
      const gl = new MockWebGL2({ failLink: failAt });
      const first = gl.nextId;
      const caps = { maxTextureSize: 8192, gpuBudgetBytes: 1 << 26, tested: true, reason: null };
      assert.throws(() => new SharedTileRenderer(gl, caps));
      assert.deepEqual(gl.live(first), {}, `link ${failAt} failed: no program, shader or LUT left behind`);
      assert.deepEqual(gl.violations, []);
    }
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

  // ----------------------------------------------------------------------------------------
  // Issue #84: scoped GLStateGuard footprint per frame
  // ----------------------------------------------------------------------------------------

  function dirtyAllUnits(gl) {
    dirtyMapLibreState(gl);
    for (let u = 0; u < 16; u++) {
      gl.activeTexture(gl.TEXTURE0 + u);
      gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, gl.createTexture());
      gl.bindSampler(u, gl.createSampler());
    }
    gl.activeTexture(gl.TEXTURE5);
    if (gl.rawInputs) {
      const ubo = gl.createBuffer();
      const idxUbo = gl.createBuffer();
      gl.bindBufferRange(gl.UNIFORM_BUFFER, 22, idxUbo, 256, 512);
      gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
    }
  }

  function countGlCalls(gl, fn) {
    const proto = Object.getPrototypeOf(gl);
    const names = new Set([
      ...Object.getOwnPropertyNames(proto),
      ...Object.getOwnPropertyNames(gl),
    ]);
    const saved = [];
    let total = 0, getParameter = 0;
    const byName = Object.create(null);
    const skip = new Set(["constructor", "log", "violate", "make", "alive", "check", "live", "state",
      "resetState", "setCap", "stencilState", "deleteObject", "setUniform", "boundBuffer",
      "attribute", "tileAttributes", "isContextLost"]);
    for (const name of names) {
      if (skip.has(name)) continue;
      const own = Object.hasOwn(gl, name);
      const orig = gl[name];
      if (typeof orig !== "function") continue;
      saved.push([name, own, orig]);
      gl[name] = function (...args) {
        total++;
        if (name === "getParameter") getParameter++;
        byName[name] = (byName[name] ?? 0) + 1;
        return orig.apply(this, args);
      };
    }
    try {
      fn();
    } finally {
      for (const [name, own, orig] of saved) {
        if (own) gl[name] = orig;
        else delete gl[name];
      }
    }
    return { total, getParameter, byName };
  }

  function encodeRawManifest(cx, cy, res, inputCount) {
    const f32Bits = (x) => new Uint32Array(Float32Array.of(x).buffer)[0];
    const f = new PagedFixture({
      origin: [cx - 32 * res, cy + 32 * res], res, pageLog2: 5, cells: 2,
      levels: [{ ifd: 0, dims: [64, 64], tile: [64, 64], value: () => 42 }],
    });
    const scene = f.scene();
    scene.levels[0].window = 0;
    // Build a 1-segment program with `inputCount` BAND instructions (one per raw input).
    const segWords = [
      inputCount, 0, 1, (inputCount << 8) | inputCount,
      ...Array.from({ length: Math.ceil(inputCount / 4) * 4 }, (_, k) => (k < inputCount ? (k << 8) : 0)),
    ];
    for (let i = 0; i < inputCount; i++) {
      segWords.push(i, f32Bits(1.0), f32Bits(0.0), 0);
    }
    const layerWords = [inputCount, 1];
    for (let i = 0; i < inputCount; i++) {
      // binding: poolId=i+1, source=i, band=0, dtype=2 (U16), flags=0, nodata(2), scale, addOffset, levels=1, (ifd=0, win=0)
      layerWords.push(i + 1, i, 0, 2, 0, 0, 0, f32Bits(1.0), f32Bits(0.0), 1, 0, 0);
    }
    layerWords.push(segWords.length, 1, ...segWords, f32Bits(0), f32Bits(100), 2);
    const layerSection = Uint32Array.from(layerWords);
    const commands = [];
    for (let i = 0; i < inputCount; i++) {
      const poolId = i + 1;
      commands.push(
        [(poolId << 8) | V4.POOL, 5 | (1 << 8) | (3 << 16), 1, 1 | (1 << 16), 1],
        [(poolId << 8) | V4.WIN, 0, 0, 0, 0],
        [(poolId << 8) | V4.MAP, 0, 0, 0, 0],
      );
    }
    // flags: V4_FLAG_ROW_STREAMING (4) | V4_FLAG_GPU_EXPR (16)
    const base = encodeV4({ seq: takeSeq(), flags: 4 | 16, commands, scenes: [scene] });
    const cmdEnd = 32 + 20 * commands.length;
    const blob = new Uint8Array(base.byteLength + layerSection.byteLength);
    blob.set(base.subarray(0, cmdEnd), 0);
    blob.set(new Uint8Array(layerSection.buffer), cmdEnd);
    blob.set(base.subarray(cmdEnd), cmdEnd + layerSection.byteLength);
    new DataView(blob.buffer).setUint32(28, layerSection.length, true);
    return blob;
  }

  test("scoped GLStateGuard: scalar draw-only frame leaks 0 state across all 16 units and cuts GL/getParameter calls", (t) => {
    const h = setup(t, { dirty: true, layer: { verifyState: false, uploadBudget: { bytes: Infinity, ms: Infinity } } });
    dirtyAllUnits(h.gl);
    const initial = h.gl.state();
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    // First frame drains manifest + strips (conservative), then draws.
    h.layer.render(h.gl, h.cam.matrix);
    assertSameState(h.gl.state(), initial, "after manifest+upload frame");
    assert.deepEqual(h.gl.violations, []);

    // Measure unscoped 15-unit guard baseline on the same context.
    const unscopedGuard = new GLStateGuard(h.gl);
    const baseline = countGlCalls(h.gl, () => {
      unscopedGuard.save(false);
      unscopedGuard.prepareDraw();
      unscopedGuard.restore(false);
    });
    assertSameState(h.gl.state(), initial, "after baseline");

    // Measure an ordinary steady-state scalar draw frame.
    const scope = frameGuardScope(h.layer._renderer, h.layer._queue, h.layer._queueHead, h.layer._uploadBudget.bytes, false);
    assert.deepEqual(scope, { units: [0, 1, 2], full: false, upload: false, draw: true, ubo: false });
    h.gl.draws.length = 0;
    const scoped = countGlCalls(h.gl, () => h.layer.render(h.gl, h.cam.matrix));
    assert.equal(h.gl.draws.length, 1);
    assertSameState(h.gl.state(), initial, "0 leaks across all 16 units on scalar draw");
    assert.deepEqual(h.gl.violations, []);

    // Verify major reduction vs 15-unit baseline (~204 guard calls / 67 getParameter -> <= 97 / <= 31).
    assert.ok(baseline.total >= 200, `baseline guard calls ${baseline.total} >= 200`);
    assert.equal(baseline.getParameter, 67, "baseline guard uses 67 getParameter calls");
    assert.ok(scoped.total <= 120, `scoped full frame total GL calls ${scoped.total} <= 120 (baseline guard alone was ${baseline.total})`);
    assert.ok(scoped.getParameter <= 31, `scoped frame getParameter calls ${scoped.getParameter} <= 31 (baseline guard alone was ${baseline.getParameter})`);
  });

  test("scoped GLStateGuard: RGB draw-only frame guards only units [0, 2] with 0 leaks across all 16 units", (t) => {
    const h = setup(t, { dirty: true, layer: { verifyState: false, uploadBudget: { bytes: Infinity, ms: Infinity } } });
    dirtyAllUnits(h.gl);
    const initial = h.gl.state();
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }), { rgba: true });
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, h.cam.matrix);
    assertSameState(h.gl.state(), initial, "after RGB manifest+upload frame");

    const scope = frameGuardScope(h.layer._renderer, h.layer._queue, h.layer._queueHead, h.layer._uploadBudget.bytes, false);
    assert.deepEqual(scope, { units: [0, 2], full: false, upload: false, draw: true, ubo: false });
    h.gl.draws.length = 0;
    const scoped = countGlCalls(h.gl, () => h.layer.render(h.gl, h.cam.matrix));
    assert.equal(h.gl.draws.length, 1);
    assertSameState(h.gl.state(), initial, "0 leaks across all 16 units on RGB draw (including untouched unit 1)");
    assert.deepEqual(h.gl.violations, []);
    assert.ok(scoped.getParameter <= 25, `RGB draw getParameter ${scoped.getParameter} <= 25`);
  });

  test("scoped GLStateGuard: 2-input and 7-input raw GPU expression frames scope units and UBO with 0 leaks", (t) => {
    for (const inputs of [2, 7]) {
      const h = setup(t, { dirty: true, gl: { rawInputs: true }, layer: { verifyState: false, uploadBudget: { bytes: Infinity, ms: Infinity } } });
      dirtyAllUnits(h.gl);
      const initial = h.gl.state();
      const blob = encodeRawManifest(h.cx, h.cy, resAt(VIEW.zoom), inputs);
      h.worker.emit({
        type: "relay", epoch: h.init.epoch, bytes: blob.byteLength,
        ops: [
          { op: "layer", sources: `raw-${inputs}`, expr: "raw", rgba: false },
          { op: "style", min: 0, max: 100, bilinear: true, lut: LUT, discrete: false },
          { op: "manifest", bytes: blob },
        ],
      });
      // Frame 1: manifest install (conservative 15-unit guard).
      h.layer.render(h.gl, h.cam.matrix);
      assertSameState(h.gl.state(), initial, `${inputs}-input raw after manifest`);
      assert.deepEqual(h.gl.violations, []);

      // Frame 2: steady-state raw draw.
      const scope = frameGuardScope(h.layer._renderer, h.layer._queue, h.layer._queueHead, h.layer._uploadBudget.bytes, false);
      const expectedUnits = inputs === 7 ? [...TEXTURE_UNITS] : [0, 1, 2, 3, 14];
      assert.deepEqual(scope, { units: expectedUnits, full: false, upload: false, draw: true, ubo: true });
      h.gl.draws.length = 0;
      const scoped = countGlCalls(h.gl, () => h.layer.render(h.gl, h.cam.matrix));
      assert.equal(h.gl.draws.length, 1);
      assertSameState(h.gl.state(), initial, `0 leaks across all 16 units + UBO on ${inputs}-input raw draw`);
      assert.deepEqual(h.gl.violations, []);
      if (inputs === 2) {
        assert.ok(scoped.getParameter <= 36, `2-input raw getParameter ${scoped.getParameter} <= 36`);
      }
    }
  });

  test("scoped GLStateGuard: upload-only frame skips draw state and guards only upload units with 0 leaks", (t) => {
    const h = setup(t, { dirty: true, layer: { verifyState: false, uploadBudget: { bytes: Infinity, ms: Infinity } } });
    dirtyAllUnits(h.gl);
    const initial = h.gl.state();
    // Queue a style LUT upload before any manifest is installed (drawsData === false -> upload-only).
    h.worker.emit({
      type: "relay", epoch: h.init.epoch, bytes: LUT.byteLength,
      ops: [{ op: "style", min: 0, max: 4000, bilinear: true, lut: LUT, discrete: false }],
    });
    const scope = frameGuardScope(h.layer._renderer, h.layer._queue, h.layer._queueHead, h.layer._uploadBudget.bytes, false);
    assert.deepEqual(scope, { units: [0], full: false, upload: true, draw: false, ubo: false });
    h.gl.draws.length = 0;
    const scoped = countGlCalls(h.gl, () => h.layer.render(h.gl, h.cam.matrix));
    assert.equal(h.gl.draws.length, 0);
    assertSameState(h.gl.state(), initial, "0 leaks across all 16 units on upload-only frame");
    assert.deepEqual(h.gl.violations, []);
    assert.ok(scoped.getParameter <= 16, `upload-only getParameter ${scoped.getParameter} <= 16`);
    assert.ok(scoped.total <= 60, `upload-only total GL calls ${scoped.total} <= 60`);
  });

  test("scoped GLStateGuard: mixed upload + draw frame guards exact union [0, 1, 2] with 0 leaks", (t) => {
    const h = setup(t, { dirty: true, layer: { verifyState: false, uploadBudget: { bytes: Infinity, ms: Infinity } } });
    dirtyAllUnits(h.gl);
    const initial = h.gl.state();
    const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), nx: 1, ny: 1 });
    const f = new PagedFixture({
      origin: tiles[0].origin, res: tiles[0].extent[2] / tiles[0].w, pageLog2: 5, cells: 2,
      levels: [{ ifd: 0, dims: [64, 64], tile: [64, 64], value: (x, y) => valueAt(tiles[0], y, x) }],
    });
    // Frame 1: install manifest only (no strips yet).
    h.mirror.layer("https://example.test/dem.tif,0", "b0", false);
    h.mirror.style(0, 4000, true, LUT, false);
    h.mirror.manifest(f.manifest());
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, h.cam.matrix);
    assertSameState(h.gl.state(), initial, "after manifest frame");

    // Frame 2: stream a strip into the installed view (mixed upload + draw).
    h.mirror.upload(...f.strip(0, 0, 0, 0, 16));
    h.mirror.flush(h.worker);
    const scope = frameGuardScope(h.layer._renderer, h.layer._queue, h.layer._queueHead, h.layer._uploadBudget.bytes, false);
    assert.deepEqual(scope, { units: [0, 1, 2], full: false, upload: true, draw: true, ubo: false });
    h.gl.draws.length = 0;
    const scoped = countGlCalls(h.gl, () => h.layer.render(h.gl, h.cam.matrix));
    assert.equal(h.gl.draws.length, 1);
    assertSameState(h.gl.state(), initial, "0 leaks across all 16 units on mixed upload+draw frame");
    assert.deepEqual(h.gl.violations, []);
    // Note: withUnpackState inside PagePool.upload adds 3 getParameter calls (alignment, rowLength, unpackBuffer).
    assert.ok(scoped.getParameter <= 38, `mixed upload+draw getParameter ${scoped.getParameter} <= 38`);
  });

  test("frameGuardScope falls back conservatively on transition and unknown ops, and scopes stack/composite/readback", () => {
    const emptyRenderer = { drawsData: false, installed: false, stale: false, mosaicClaims: false, pools: new Map() };
    for (const op of [
      { op: "manifest", bytes: new Uint8Array(0) },
      { op: "layer", sources: "s", expr: "b0", rgba: false },
      { op: "viewportComposite", bounds: [0, 0, 1, 1], width: 8, height: 8 },
      { op: "unknownFutureOp" },
    ]) {
      assert.deepEqual(
        frameGuardScope(emptyRenderer, [{ op, cost: 0 }], 0, Infinity, false),
        { units: TEXTURE_UNITS, full: true, upload: true, draw: true, ubo: true },
        `conservative fallback for ${op.op}`,
      );
    }
    assert.deepEqual(
      frameGuardScope(emptyRenderer, [{ op: { op: "stackAnalytics" }, cost: 0 }], 0, Infinity, false),
      { units: [], full: true, upload: true, draw: false, ubo: false },
    );
    assert.deepEqual(
      frameGuardScope({ ...emptyRenderer, drawsData: true, viewportComposite: {} }, [], 0, Infinity, false),
      { units: [0, 1], full: false, upload: false, draw: true, ubo: false },
    );
    assert.deepEqual(
      frameGuardScope({ ...emptyRenderer, drawsData: true, stack: { op: 1 } }, [], 0, Infinity, false),
      { units: [0, 1, 2], full: false, upload: false, draw: true, ubo: false },
    );
  });

  test("scoped GLStateGuard regression: 2-input raw expression + pending viewportComposite with 0 ms budget leaks 0 state", (t) => {
    const h = setup(t, { dirty: true, gl: { rawInputs: true }, layer: { verifyState: "always", uploadBudget: { bytes: Infinity, ms: Infinity } } });
    dirtyAllUnits(h.gl);
    const initial = h.gl.state();
    const blob = encodeRawManifest(h.cx, h.cy, resAt(VIEW.zoom), 2);
    h.worker.emit({
      type: "relay", epoch: h.init.epoch, bytes: blob.byteLength,
      ops: [
        { op: "layer", sources: "raw-2", expr: "raw", rgba: false },
        { op: "style", min: 0, max: 100, bilinear: true, lut: LUT, discrete: false },
        { op: "manifest", bytes: blob },
      ],
    });
    h.layer.render(h.gl, h.cam.matrix);
    assertSameState(h.gl.state(), initial, "after 2-input raw manifest");

    // 0 ms budget stops after the first op so viewportComposite stays queued while raw still draws.
    h.layer._uploadBudget.ms = 0;
    h.worker.emit({
      type: "relay", epoch: h.init.epoch, bytes: 0,
      ops: [
        { op: "style", min: 0, max: 100, bilinear: true, lut: null, discrete: false },
        { op: "viewportComposite", bounds: [h.cx - 100, h.cy - 100, h.cx + 100, h.cy + 100], width: 16, height: 16 },
      ],
    });
    assert.deepEqual(
      frameGuardScope(h.layer._renderer, h.layer._queue, h.layer._queueHead, h.layer._uploadBudget.bytes, false),
      { units: TEXTURE_UNITS, full: true, upload: true, draw: true, ubo: true },
    );
    h.gl.draws.length = 0;
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.layer.getTelemetry().queuedUploads, 1, "viewportComposite was deferred by 0 ms upload budget");
    assert.equal(h.gl.draws.length, 1, "2-input raw expression still drew");
    assertSameState(h.gl.state(), initial, "0 leaks across all 16 units + UBO");
    assert.deepEqual(h.gl.violations, []);
    assert.equal(h.layer.getTelemetry().stateHygiene.leaks, 0);
  });

  test("scoped GLStateGuard regression: stale RGB layer reactivating scalar view leaks 0 state on unit 1", (t) => {
    const h = setup(t, { dirty: true, layer: { verifyState: "always", uploadBudget: { bytes: Infinity, ms: Infinity } } });
    dirtyAllUnits(h.gl);
    const initial = h.gl.state();
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), nx: 1, ny: 1 }));
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, h.cam.matrix);
    assertSameState(h.gl.state(), initial, "after initial scalar install");

    // Switch to RGB layer (marks installed scalar view stale -> drawsData = false, isRgba = true).
    h.worker.emit({
      type: "relay", epoch: h.init.epoch, bytes: 0,
      ops: [{ op: "layer", sources: "https://example.test/rgb.tif,0", expr: "rgb", rgba: true }],
    });
    h.gl.draws.length = 0;
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.gl.draws.length, 0);
    assert.equal(h.layer._renderer.stale, true);
    assert.equal(h.layer._renderer.isRgba, true);
    assertSameState(h.gl.state(), initial, "after RGB stale transition");

    // Restore original scalar layer (reactivates scalar draw using LUT on unit 1).
    h.worker.emit({
      type: "relay", epoch: h.init.epoch, bytes: 0,
      ops: [{ op: "layer", sources: "https://example.test/dem.tif,0", expr: "b0", rgba: false }],
    });
    assert.deepEqual(
      frameGuardScope(h.layer._renderer, h.layer._queue, h.layer._queueHead, h.layer._uploadBudget.bytes, false),
      { units: TEXTURE_UNITS, full: true, upload: true, draw: true, ubo: true },
    );
    h.gl.draws.length = 0;
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.gl.draws.length, 1, "scalar view reactivated and drew");
    assertSameState(h.gl.state(), initial, "0 leaks on unit 1 or any other unit");
    assert.deepEqual(h.gl.violations, []);
    assert.equal(h.layer.getTelemetry().stateHygiene.leaks, 0);
  });

  test("GLStateGuard verify mode captures an independent full snapshot that catches unguarded leaks", () => {
    const gl = new MockWebGL2({ rawInputs: true });
    dirtyAllUnits(gl);
    const guard = new GLStateGuard(gl);
    guard.save({ units: [0], full: false, upload: false, draw: true, ubo: false }, true);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.bindBuffer(gl.UNIFORM_BUFFER, gl.createBuffer());
    const leaked = guard.restore(true);
    assert.ok(leaked.includes("textures[3]"), `expected textures[3] in ${JSON.stringify(leaked)}`);
    assert.ok(leaked.includes("ubo"), `expected ubo in ${JSON.stringify(leaked)}`);
    assert.ok(guard.leaks >= 2);
  });

  test("_runProbe() calls prepareDraw() so dirty host colorMask/culling/samplers do not fail self-test", (t) => {
    const gl = new MockWebGL2();
    gl.colorMask(false, false, false, false);
    gl.enable(gl.CULL_FACE);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.SCISSOR_TEST);
    gl.bindSampler(0, gl.createSampler());
    const initial = gl.state();

    let observedColorMask = null;
    let observedCull = null;
    let observedSampler0 = null;
    const origDrawArrays = gl.drawArrays.bind(gl);
    gl.drawArrays = (...args) => {
      if (!observedColorMask) {
        observedColorMask = Array.from(gl.getParameter(gl.COLOR_WRITEMASK));
        observedCull = gl.isEnabled(gl.CULL_FACE);
        gl.activeTexture(gl.TEXTURE0);
        observedSampler0 = gl.getParameter(gl.SAMPLER_BINDING);
      }
      return origDrawArrays(...args);
    };

    const map = new FakeMap(gl);
    const workers = [];
    const layer = new RastergeistLayer({
      id: "cog",
      url: "https://example.test/dem.tif",
      range: [0, 4000],
      verifyState: "always",
      workerFactory: (url) => { const w = new FakeWorker(url); workers.push(w); return w; },
    });
    t.after(() => { if (layer.map) layer.onRemove(map, gl); });
    layer.onAdd(map, gl);
    workers[0]?.emit({ type: "ready", renderer: "relay" });

    assert.equal(layer.ready, true, "self-test must succeed despite dirty host draw state");
    assert.equal(layer.getTelemetry().selfTest.tested, true);
    assert.deepEqual(observedColorMask, [true, true, true, true], "probe must run with all color channels enabled");
    assert.equal(observedCull, false, "probe must run with CULL_FACE disabled");
    assert.equal(observedSampler0, null, "probe must clear sampler bindings on unit 0");
    assertSameState(gl.state(), initial, "dirty host state must be fully restored after _runProbe()");
    assert.equal(layer.getTelemetry().stateHygiene.leaks, 0);
  });

  test("nested full save (inspectRendered in error listener) inside lean draw guard restores pack state", () => {
    const gl = new MockWebGL2();
    const hostPackBuf = gl.createBuffer();
    const hostReadFbo = gl.createFramebuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, hostPackBuf);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 8);
    gl.pixelStorei(gl.PACK_ROW_LENGTH, 17);
    gl.pixelStorei(gl.PACK_SKIP_PIXELS, 3);
    gl.pixelStorei(gl.PACK_SKIP_ROWS, 2);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, hostReadFbo);
    const initial = gl.state();

    const guard = new GLStateGuard(gl);
    // Outer lean draw-only guard (full: false).
    guard.save({ units: [0, 1], full: false, upload: false, draw: true, ubo: false }, true);
    assert.equal(guard.saved.full, false, "outer lean guard does not snapshot full state eagerly");
    // Nested full readback guard (as called by inspectRendered() inside an error listener).
    guard.run(() => {
      guard.prepareReadback();
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, gl.createFramebuffer());
      assert.equal(gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING), null);
      assert.equal(gl.getParameter(gl.PACK_ALIGNMENT), 4);
      assert.equal(gl.getParameter(gl.PACK_ROW_LENGTH), 0);
    }, { full: true });
    const leaked = guard.restore(true);
    assert.deepEqual(leaked, [], `nested full readback must leak 0 state, got ${JSON.stringify(leaked)}`);
    assertSameState(gl.state(), initial, "host pack buffer, pack store, and read framebuffer must be restored");
    assert.equal(guard.leaks, 0);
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
      results.push(h.gl.draws.map((d) => [Array.from(d.uniforms.u_matrix), d.origins]));
      assert.equal(h.layer.getTelemetry().apiVersion, variant.startsWith("v4") ? 4 : 5);
    }
    assert.ok(results[0].length === 1);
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
    let checked = 0;
    for (const d of drawnCopies(h.gl)) {
      for (const [xh, yh, xl, yl, u, v] of d.vertices) {
        const x=xh+xl, y=yh+yl;
        assert.ok(Math.abs(x-u*resAt(VIEW.zoom))<1e-6 && Math.abs(y+v*resAt(VIEW.zoom))<1e-6);
        const gpu = emulateVertexF32(d.uniforms.u_matrix, d.originHi, d.originLo, [xh, yh], [xl, yl]);
        const [mx, my] = toMercatorUnits(tiles[0].origin[0] + x, tiles[0].origin[1] + y);
        const truth = transform4(cam.matrix, mx, my);
        assert.ok(pxError(clipToScreen(gpu, W, H), clipToScreen(truth, W, H)) < 1e-3, "sub-milli-pixel agreement");
        checked++;
      }
    }
    assert.equal(new Set(h.gl.draws.map((d) => d.vao)).size, 1, "one vertex array for the scene");
    assert.equal(checked, 24, "every index of the scene mesh");
  });

  test("world copies: antimeridian crossing and zoomed-out wrap draw k ∈ {−1, 0, +1}", (t) => {
    // Camera just west of +180°: a tile just east of −180° must be drawn one world to the east.
    const view = { lng: 179.97, lat: 10, zoom: 13 };
    const h = setup(t, { view });
    const res = resAt(view.zoom), size = 64 * res;
    const east = { id: 0, ifd: 0, tx: 0, ty: 0, w: 64, h: 64, origin: [-CAP, h.cy + size / 2], extent: [0, -size, size, 0] };
    const west = { id: 1, ifd: 0, tx: 1, ty: 0, w: 64, h: 64, origin: [CAP - size, h.cy + size / 2], extent: [0, -size, size, 0] };
    const samples = [east,west].map((tile, group) => new PagedFixture({
      group, origin:tile.origin, res, pageLog2:6,
      levels:[{ifd:0,dims:[64,64],tile:[64,64],value:()=>group+1}]}));
    h.mirror.layer("world","b0",false);
    const scenes = samples.map((f,i)=>{const scene=f.scene();scene.index=i;scene.levels[0].window=i;return scene;});
    h.mirror.manifest(encodeV4({seq:takeSeq(),flags:5,scenes,commands:[[V4.POOL,6,2,1<<16,1],
      [V4.WIN,0,0],[V4.WIN,1,1],[V4.MAP,0,0,0,0],[V4.MAP,1,0,0,1]]}));
    for(const f of samples)h.mirror.upload(...f.strip(0,0,0));
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, h.cam.matrix);
    const tel = h.layer.getTelemetry();
    assert.deepEqual(tel.worldCopies, [0, 1]);
    for (const d of drawnCopies(h.gl)) {
      const rx = d.originHi[0] + d.originLo[0];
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

  test("world copies are instances: a tile costs one draw call per pass, whatever the number of copies", (t) => {
    // Zoom 0 on a 2048 px canvas shows four worlds of one global tile. MapLibre's context is dirty.
    const h = setup(t, { dirty: true, view: { lng: 0, lat: 0, zoom: 0 }, gl: { width: 2048, height: 512 },
      layer: { verifyState: "always" } });
    const globe = { id: 0, ifd: 0, tx: 0, ty: 0, w: 64, h: 64, origin: [-CAP, CAP], extent: [0, -WORLD, WORLD, 0] };
    feed(h.mirror, [globe]);
    h.mirror.flush(h.worker);
    drain(h);
    const uploads = () => h.gl.calls.filter(([name]) => name === "bufferSubData").length;
    const frame = (matrix = h.cam.matrix) => {
      const before = uploads();
      h.gl.draws.length = 0;
      h.layer.render(h.gl, matrix);
      assertSameState(h.gl.state(), h.initial);
      return { tel: h.layer.getTelemetry(), uploads: uploads() - before };
    };
    // The camera of the frames that drained the uploads: nothing new to stream.
    const still = frame(), copies = still.tel.worldCopies;
    assert.ok(copies.length >= 3, `copies ${copies}`);
    // One call where a draw per copy took `copies.length`: at least 3x fewer.
    assert.deepEqual([still.tel.drawCalls, still.tel.instances, still.uploads], [1, copies.length, 0]);
    assert.equal(h.gl.draws.length, 1);
    // Each instance is one world copy: the tile's origin k worlds away, relative to the camera at (0, 0).
    const drawn = drawnCopies(h.gl).map((d) => Math.round((d.originHi[0] + d.originLo[0] + CAP) / WORLD) || 0);
    assert.deepEqual(drawn, copies);
    // A moved camera streams the new origins once; the overlay pass reuses them.
    const moved = maplibreMatrix({ lng: 20, lat: 0, zoom: 0, width: 2048, height: 512 }).matrix;
    assert.deepEqual([frame(moved).uploads, frame(moved).uploads], [1, 0]);
    h.layer.setMeshOverlay(true);
    const overlay = frame(moved);
    assert.deepEqual([overlay.tel.drawCalls, overlay.tel.instances, overlay.uploads], [2, 2 * overlay.tel.worldCopies.length, 0]);
    // renderWorldCopies: false leaves one instance.
    h.layer.setMeshOverlay(false);
    h.map.worldCopies = false;
    const single = frame(moved);
    assert.deepEqual([single.tel.drawCalls, single.tel.instances], [1, 1]);
    // Divisors were only ever set on the probe's and the scene's own vertex arrays.
    assert.equal(h.gl.calls.filter(([name]) => name === "vertexAttribDivisor").length, 4);
    assert.deepEqual(h.gl.violations, []);
    assert.equal(still.tel.stateHygiene.mode, "always");
    assert.equal(h.layer.getTelemetry().stateHygiene.leaks, 0);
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

  test("steep pitch: world copies beyond the horizon-clamped planner bounds are still drawn", (t) => {
    const view = { lng: 0, lat: 20, zoom: 1.2, pitch: 80, bearing: 0 };
    const h = setup(t, { view, layer: { maxPitchExtent: 0.5, uploadBudget: { bytes: Infinity, ms: Infinity } } });
    const cam = maplibreMatrix({ ...view, width: h.gl.drawingBufferWidth, height: h.gl.drawingBufferHeight });
    const globe = { id: 0, ifd: 0, tx: 0, ty: 0, w: 64, h: 64, origin: [-CAP, CAP], extent: [0, -WORLD, WORLD, 0] };
    feed(h.mirror, [globe]);
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, cam.matrix);
    const clamped = visibleBounds3857(cam.matrix, h.gl.drawingBufferWidth, h.gl.drawingBufferHeight, { maxExtent: 0.5 });
    const [k0, k1] = worldCopyRange(-CAP, 0, WORLD, clamped.bounds[0], clamped.bounds[2]);
    const drawn = h.layer.getTelemetry().worldCopies;
    assert.ok(drawn.length > k1 - k0 + 1, `drawn ${drawn} vs clamped range [${k0}, ${k1}]`);
    assert.ok(drawn.every((k) => Math.abs(k) <= 4), "bounded by maxWorldCopies");
  });

  test("uploaded camera-relative origins equal (origin + k·WORLD − center) to df64 precision", (t) => {
    const h = setup(t, { view: { ...VIEW, zoom: 21 } });
    const cam = maplibreMatrix({ ...VIEW, zoom: 21, width: h.gl.drawingBufferWidth, height: h.gl.drawingBufferHeight });
    const tiles = tilesAround(h.cx + 0.123456, h.cy - 0.654321, { res: resAt(21) });
    feed(h.mirror, tiles);
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, cam.matrix);
    const center = cameraCenter3857(cam.matrix);
    for (const d of drawnCopies(h.gl)) {
      const rx = d.originHi[0] + d.originLo[0], ry = d.originHi[1] + d.originLo[1];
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
    assert.ok(h.layer.getTelemetry().maxUploadBytesPerFrame <= Math.max(budget + 16 * 1024, ...ops.map(SharedTileRenderer.cost)));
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
    // Nine tile textures and the LUT; one scene (vertex array, vertex and index buffer) and the origin buffer.
    assert.deepEqual(live, { Texture: 3, Buffer: 3, VertexArray: 1, Program: 3 });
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

  test("changing the formula over installed raw bands preserves the relay epoch", t => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    const {urls} = h.layer.getSource();
    h.layer._renderer.gpuLayer = {bindings: []};
    const before = h.worker.posted.length;
    h.layer.setSource({urls, formula: "b0+1"});
    const posts = h.worker.posted.slice(before);
    assert.deepEqual(posts.map(m => m.type), ["nativeTiles3857"]);
    assert.deepEqual(posts[0].irBytes, compileFormula("b0+1", {b0:0}));
  });

  test("setSource() mid-stream drops the old source's queued ops and starts a fresh relay epoch", (t) => {
    const h = setup(t, { layer: { uploadBudget: { bytes: 16 * 1024, ms: 1e9 } } });
    h.layer.render(h.gl, h.cam.matrix);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), w: 128, h: 128 }));
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, h.cam.matrix); // partially uploaded
    while (h.layer.getTelemetry().queuedUploads && !h.layer.getTelemetry().residentPages) h.layer.render(h.gl, h.cam.matrix);
    assert.ok(h.layer.getTelemetry().queuedUploads > 0 && h.layer.getTelemetry().residentPages > 0);
    const posts = h.worker.posted.length;
    h.layer.setUrl("https://example.test/other.tif");
    const [resync, query] = h.worker.posted.slice(posts);
    assert.deepEqual([resync.type, resync.resubmit, query.type], ["relayResync", false, "nativeTiles3857"],
      "resync first (no resubmit of the old query), then the new source");
    const tel = h.layer.getTelemetry();
    assert.deepEqual([tel.queuedUploads, tel.queuedBytes, tel.residentPages], [0, 0, 0], "obsolete ops and tiles dropped");
    // Late batches of the old epoch are ignored and never acked: the worker reset its window on resync.
    const acks = h.worker.of("relayAck").length;
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }), { style: false });
    h.mirror.flush(h.worker, h.init.epoch);
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.worker.of("relayAck").length, acks);
    // The new epoch streams normally and acks again.
    const fresh = relayMirror(h.init.capabilities, resync.epoch);
    fresh.resetSequence(); // this stand-in worker restarts its numbering; a live engine keeps counting
    feed(fresh, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    fresh.flush(h.worker);
    drain(h);
    assert.ok(h.worker.of("relayAck").length > acks && h.worker.last("relayAck").epoch === resync.epoch);
    assert.equal(h.layer.getTelemetry().mappedPages, 16);
    assert.deepEqual(h.gl.violations, []);
  });

  test("relay batches of a stale epoch are dropped without acknowledgement", (t) => {
    const h = setup(t);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker, h.init.epoch + 7);
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.worker.of("relayAck").length, 0);
    assert.equal(h.layer.getTelemetry().mappedPages, 0);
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
    assert.ok(h.gl.draws.length >= 120, "every MapLibre frame still draws the tiles");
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

  test("paged replans ignore subpixel jitter, accumulate drags, and retain pitch and bearing changes", (t) => {
    let now = 1000;
    t.mock.method(performance, "now", () => now);
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const tick = ms => { now += ms; t.mock.timers.tick(ms); };
    const h = setup(t, { layer: { planDelayMs: 50, planMaxWaitMs: 120 } });
    const width = h.gl.drawingBufferWidth, height = h.gl.drawingBufferHeight;
    const render = (offsetPx, pitch = 0, bearing = 0) => {
      const lng = VIEW.lng + offsetPx * 360 / h.cam.worldSize;
      const m = maplibreMatrix({ ...VIEW, lng, pitch, bearing, width, height }).matrix;
      h.layer.render(h.gl, m);
      return Array.from(m);
    };
    const plans = () => h.worker.of("nativeTiles3857");
    const base = render(0);
    tick(1);
    assert.deepEqual(plans()[0].projection.matrix, base);

    // Both sides of the anchor can move indefinitely within a half pixel.
    for (const delta of [0.2, -0.3, 0.4, 0.1]) { render(delta); tick(130); }
    assert.equal(plans().length, 1);
    // A sequence of individually subpixel moves is measured from the submitted
    // camera, so a slow drag eventually crosses the replan threshold.
    for (const delta of [0.2, 0.35, 0.45, 0.6]) { render(delta); tick(1); }
    assert.equal(plans().length, 2);

    // A sustained drag submits the latest matrix at the maximum wait bound.
    let latest;
    for (let step = 1; step <= 6; step++) {
      latest = render(step * 3);
      tick(20);
    }
    assert.equal(plans().length, 3);
    assert.deepEqual(plans()[2].projection.matrix, latest);

    // A half turn has the same top-down AABB, but reverses the ground-to-screen
    // transform. A pitch change must likewise carry a new perspective matrix.
    const rotated = render(18, 0, 180);
    tick(50);
    assert.deepEqual(plans()[3].projection.matrix, rotated);
    plans()[2].bounds.forEach((v, i) => assert.ok(Math.abs(v - plans()[3].bounds[i]) < 1e-3));
    const pitched = render(18, 60, 180);
    tick(50);
    assert.deepEqual(plans()[4].projection.matrix, pitched);
    for (const delta of [-0.03, 0.02, -0.04, 0]) { render(18 + delta, 60, 180); tick(130); }
    assert.equal(plans().length, 5);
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
    const h = setup(t, { dirty: true, layer: { uploadBudget: { ms: 0 } } });
    const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) });
    feed(h.mirror, tiles);
    h.mirror.flush(h.worker);
    drain(h);
    assert.ok(h.gl.draws.length >= 1);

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
    assert.deepEqual(h.gl.live(sinceRestore), { Buffer: 1, Program: 3, Texture: 1 }, `programs, LUT and origin buffer rebuilt ${JSON.stringify(h.gl.objects.filter((o) => o.id >= sinceRestore).map((o) => [o.type, o.id, o.deleted, o.gen]))}`);

    // The worker answers with a fresh epoch from an empty mirror: every visible tile again.
    const fresh = relayMirror(h.init.capabilities, resync.epoch);
    fresh.resetSequence(); // this stand-in worker restarts its numbering; a live engine keeps counting
    feed(fresh, tiles);
    fresh.flush(h.worker);
    h.gl.draws.length = 0;
    drain(h);
    assert.ok(h.gl.draws.length >= 1, "tiles drawn again after restore");
    // The paged shader samples the array pool, the page table and the LUT.
    // The 2D binding on the pool's unit can be empty between upload frames.
    for (const draw of h.gl.draws) {
      for (const texture of [draw.pool, draw.pageTable, draw.lut]) {
        assert.ok(h.gl.alive(texture) && texture.id >= sinceRestore, "sampled texture belongs to the restored context");
      }
    }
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

  test("setSource rejects an over-budget mosaic before discarding the old source (#271)", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    const before = h.layer.getSource();
    const posted = h.worker.posted.length;
    const scene = { inputs: Array.from({ length: 8 }, (_, b) => ({ url: "https://example.test/a.tif", band: b })) };
    assert.throws(() => h.layer.setSource({ mosaic: Array.from({ length: 513 }, () => scene), formula: "b0" }),
      /Too many mosaic inputs/);
    assert.deepEqual(h.layer.getSource(), before);
    assert.equal(h.worker.posted.length, posted);
  });

  test("header-pack and block-stats outcomes reach layer listeners", (t) => {
    const h = setup(t), seen = [];
    const messages = [
      { type: "packInstalled", entries: ["Installed", "Rejected"] },
      { type: "packError", message: "bad pack" },
      { type: "statsError", message: "bad stats" },
    ];
    for (const { type } of messages) h.layer.on(type, (e) => seen.push(e));
    for (const m of messages) h.worker.emit(m);
    // Sampled statistics of a superseded plan are stale.
    h.worker.emit({ type: "statsError", message: "stale", viewportId: -1, qid: 1 });
    assert.deepEqual(seen, messages);
  });

  test("a cmaps colormap keeps its name", () => {
    assert.equal(normalizeColormap("terrain").name, "terrain");
    assert.equal(normalizeColormap("Viridis").name, "viridis");
    assert.equal(normalizeColormap(3).name, "magma");
    assert.equal(new RastergeistLayer({ colormap: "terrain" })._style.colormap, "terrain");
  });

  test("a failed re-add after context restore is reported fatal (nothing retries)", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    h.layer.onRemove(h.map, h.gl);
    const errors = [];
    h.layer.on("error", (e) => errors.push(e));
    h.map.layers = ["background", "labels"];
    h.map.addLayer = () => { throw new Error("style gone"); };
    h.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    const e = errors.find((x) => /Re-adding after context restore failed/.test(x.message));
    assert.ok(e, "re-add failure is reported");
    assert.equal(e.fatal, true);
  });

  test("webglcontextlost posts relaySuspend; setSource while lost waits for the restore", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    assert.equal(h.worker.posted.at(-1).type, "relaySuspend");
    const posted = h.worker.posted.length;
    h.layer.setSource({ url: "https://example.test/other.tif" });
    assert.equal(h.worker.posted.length, posted, "nothing wakes the suspended worker");
    h.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    const [resync, query] = h.worker.posted.slice(posted);
    assert.deepEqual([resync.type, resync.resubmit, query.type], ["relayResync", false, "nativeTiles3857"]);
    assert.deepEqual(query.sources, ["https://example.test/other.tif"]);
  });

  test("_fail() terminates the worker and settles pending requests; nothing is posted afterwards", async (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    const pending = h.layer.inspect([VIEW.lng, VIEW.lat], { timeoutMs: 0 });
    h.worker.onerror({ message: "boom" });
    assert.equal(h.worker.terminated, true);
    assert.equal(await pending, null);
    const posted = h.worker.posted.length;
    await sleep(450); // past any debounced re-plan: FakeWorker throws on postMessage after terminate
    h.map.fire("webglcontextlost");
    h.map.fire("webglcontextrestored");
    h.layer.setSource({ url: "https://example.test/other.tif" });
    assert.equal(await h.layer.getSourceBounds(), null, "no wait for a worker that is gone");
    assert.equal(h.worker.posted.length, posted);
    assert.equal(h.layer.getTelemetry().state, "failed");
  });

  test("view events carry the declared nativeView discriminant and viewport id", (t) => {
    const h = setup(t);
    const views = [];
    h.layer.on("view", (m) => views.push(m));
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan();
    const viewportId = h.worker.last("nativeTiles3857").viewportId;
    h.worker.emit({ type: "nativeView", qid: 1, viewportId, rowStreaming: true, proof: {} });
    assert.equal(views.length, 1);
    assert.equal(views[0].type, "nativeView");
    assert.equal(views[0].viewportId, viewportId);
    assert.equal(views[0].rowStreaming, true);
  });

  test("error events always carry a boolean fatal: false when recoverable, true when terminal", (t) => {
    const h = setup(t);
    const errors = [];
    h.layer.on("error", (e) => errors.push(e));
    h.worker.emit({ type: "error", message: "worker hiccup" });
    assert.equal(errors.at(-1).fatal, false);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    const ops = h.mirror.flush({ emit() {} });
    h.worker.emit({ type: "relay", epoch: h.init.epoch, ops, bytes: 0 });
    h.layer.render(h.gl, h.cam.matrix);
    h.worker.emit({ type: "relay", epoch: h.init.epoch, ops, bytes: 0 });
    h.layer.render(h.gl, h.cam.matrix);
    const render = errors.at(-1);
    assert.match(render.message, /Manifest v4 sequence/);
    assert.equal(render.fatal, false, "a resynchronizable render error is not fatal");
    for (let i = 0; i < 4 && h.layer.getTelemetry().state !== "failed"; i++) {
      const epoch = h.worker.last("relayResync").epoch;
      for (let k = 0; k < 2; k++) {
        h.worker.emit({ type: "relay", epoch, ops: ops.filter((op) => op.op === "manifest"), bytes: 0 });
        h.layer.render(h.gl, h.cam.matrix);
      }
    }
    assert.equal(h.layer.getTelemetry().state, "failed");
    assert.equal(errors.at(-1).fatal, true);
    assert.ok(errors.every((e) => typeof e.fatal === "boolean"), "every error event declares fatal");
  });

  test("an out-of-order manifest is reported, resynchronizes, and a persistent failure is fatal", (t) => {
    const h = setup(t);
    const errors = [];
    h.layer.on("error", (e) => errors.push(e));
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    const ops = h.mirror.flush({ emit() {} });
    h.worker.emit({ type: "relay", epoch: h.init.epoch, ops, bytes: 0 });
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(errors.length, 0);
    // The same batch again: its manifest's sequence number does not follow the host's.
    h.worker.emit({ type: "relay", epoch: h.init.epoch, ops, bytes: 0 });
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, /Manifest v4 sequence \d+ does not follow \d+/);
    assert.ok(h.worker.last("relayResync"), "the failed command resynchronizes");
    // The worker keeps sending the same bad batch in each new epoch: after three resyncs it is fatal.
    for (let i = 0; i < 4 && h.layer.getTelemetry().state !== "failed"; i++) {
      const epoch = h.worker.last("relayResync").epoch;
      h.worker.emit({ type: "relay", epoch, ops: ops.filter((op) => op.op === "manifest"), bytes: 0 });
      h.layer.render(h.gl, h.cam.matrix);
      h.worker.emit({ type: "relay", epoch, ops: ops.filter((op) => op.op === "manifest"), bytes: 0 });
      h.layer.render(h.gl, h.cam.matrix);
    }
    assert.equal(h.layer.getTelemetry().state, "failed");
  });

  test("a failing GLSL self-test is reported, not thrown, and leaves no GPU objects behind", (t) => {
    const errors = [];
    const gl = new MockWebGL2({ selfTestPixel: [0, 0, 0, 0] });
    const map = new FakeMap();
    const layer = new RastergeistLayer({ url: "https://example.test/a.tif", workerFactory: () => assert.fail("no worker") });
    layer.on("error", (e) => errors.push(e));
    assert.equal(layer.getTelemetry().state, "detached", "never added: not reported as removed");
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
    assert.equal(h.layer.getStyle().hillshade.enabled, false, "options without `enabled` keep hillshade off");
    h.layer.setHillshade(true);
    assert.equal(h.layer.getStyle().hillshade.azimuth, 270, "toggling keeps the light parameters");
    h.layer.setHillshade({ azimuth: 270 });
    assert.equal(h.layer.getStyle().hillshade.enabled, true, "…and keep it on once enabled");
    assert.equal(h.worker.posted.length, posts, "no worker round trip for opacity / hillshade");
    drain(h);
    const d = h.gl.draws.at(-1).uniforms;
    assert.equal(d.u_opacity, 0.25);
    assert.deepEqual(d.u_hillshade, [0.5, 2, 1, 0]);
    lightVector(270, 30).forEach((v, i) => assert.ok(Math.abs(d.u_light[i] - v) < 1e-12));
    assert.ok(d.u_light[0] < -0.8 && Math.abs(d.u_light[1]) < 1e-12, "west light");
    h.layer.setOpacity(1).setHillshade(false);
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.gl.draws.at(-1).uniforms.u_opacity, 1);
    assert.equal(h.gl.draws.at(-1).uniforms.u_hillshade[2], 0);
    for (const bad of ["x", "0.5", NaN, -0.01, 1.01, 7, Infinity, null, undefined]) {
      assert.throws(() => h.layer.setOpacity(bad), (e) => e instanceof RangeError && /\[0, 1\], received/.test(e.message), String(bad));
    }
    assert.equal(h.layer.getStyle().opacity, 1, "rejected values leave opacity unchanged");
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
    h.layer.render(h.gl, h.cam.matrix); // camera known: auto range applies to a submitted plan
    h.layer._plan();
    const { viewportId } = h.worker.last("nativeTiles3857");
    h.worker.emit({ type: "provisionalStretch", viewportId, p02: 4, p98: 40 });
    assert.deepEqual(h.layer._range, { kind: "provisional", rev: h.layer._sourceRev, range: [4, 40] });
    assert.deepEqual([style(h).vmin, style(h).vmax], [4, 40]);
    h.worker.emit({ type: "progress", bytesIn: 512, httpGets: 1 });
    assert.deepEqual([h.layer.getTelemetry().bytesFetched, h.layer.getTelemetry().httpRequests], [512, 1], "live run counted");
    h.worker.emit({ type: "done", viewportId, totalBytesIn: 2048, httpGets: 2,
      sketch: { valid: 100, invalid: 0, min: 0, max: 50, mean: 20, stddev: 5, p2: 3.5, p50: 20, p98: 41.25, bins: [1, 2] } });
    assert.deepEqual([style(h).vmin, style(h).vmax], [3.5, 41.25], "auto range = viewport P2–P98");
    assert.equal(h.layer.getStyle().autoRange, false);
    assert.deepEqual(h.layer.getStyle().range, [3.5, 41.25]);
    const tel = h.layer.getTelemetry();
    assert.equal(tel.bytesFetched, 2048);
    assert.equal(tel.httpRequests, 2);
    assert.equal(tel.sketch.p98, 41.25);
  });

  test("late messages from a superseded plan neither end the current plan nor restretch it", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan();
    h.layer.setRange("auto");
    const old = h.worker.last("nativeTiles3857").viewportId;
    h.layer.setUrl("https://example.test/b.tif", { range: "auto" });
    const current = h.worker.last("nativeTiles3857").viewportId;
    assert.notEqual(current, old);
    const before = h.layer.getStyle(), styles = h.worker.of("nativeStyle").length;
    const seen = [];
    for (const type of ["view", "done", "error"]) h.layer.on(type, () => seen.push(type));
    const sketch = { valid: 100, invalid: 0, min: 0, max: 50, mean: 20, stddev: 5, p2: 3.5, p50: 20, p98: 41.25, bins: [1] };

    h.worker.emit({ type: "done", qid: 1, viewportId: old, totalBytesIn: 2048, httpGets: 2, sketch });
    h.worker.emit({ type: "error", qid: 1, viewportId: old, message: "stale failure" });
    assert.equal(h.layer.getTelemetry().state, "streaming", "the current plan is still in flight");
    assert.deepEqual(h.layer.getStyle(), before, "no stale P2–P98 stretch");
    assert.equal(h.layer.getStyle().autoRange, true);
    assert.equal(h.worker.of("nativeStyle").length, styles);
    assert.equal(h.layer.getTelemetry().sketch, null);
    assert.equal(h.layer.getTelemetry().lastError, null);

    h.worker.emit({ type: "done", qid: 2, viewportId: current, sketch });
    h.worker.emit({ type: "nativeView", qid: 1, viewportId: old });
    assert.equal(h.layer.getTelemetry().state, "idle", "a late view does not reopen the plan");
    assert.deepEqual(h.layer.getStyle().range, [3.5, 41.25]);
    assert.deepEqual(seen, ["done"]);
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

  test("a superseded getSourceBounds rejects at once without re-planning", async (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    const pending = h.layer.getSourceBounds();
    await sleep(0);
    const { seq } = h.worker.last("probe");
    const posted = h.worker.posted.length;
    h.worker.emit({ type: "probeError", seq, superseded: true, message: "Probe superseded" });
    await assert.rejects(pending, (e) => e.superseded === true);
    assert.equal(h.worker.posted.length, posted);
  });

  test("a getSourceBounds timeout cancels only its probe; refused restyles and mode reports are quiet", async (t) => {
    const h = setup(t);
    assert.equal(await h.layer.getSourceBounds({ timeoutMs: 5 }), null);
    assert.equal(h.worker.last("cancelProbe").seq, h.worker.last("probe").seq);
    assert.equal(h.worker.of("cancel").length, 0);
    const styled = [];
    h.layer.on("styled", (m) => styled.push(m));
    h.worker.emit({ type: "mode", mode: "patches", viewportId: 1 });
    h.worker.emit({ type: "nativeStyled", applied: false, qid: 0 });
    h.worker.emit({ type: "nativeStyled", applied: true, qid: 0, bins: null });
    assert.equal(styled.length, 1);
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

  test("RGB sources default to an 8-bit [0, 255] stretch; setSource keeps or resets ranges sensibly", (t) => {
    const rgbUrls = ["https://example.test/r.tif", "https://example.test/g.tif", "https://example.test/b.tif"];
    const fresh = new RastergeistLayer({ url: rgbUrls, rgb: true });
    assert.deepEqual([fresh.getStyle().range, fresh.getStyle().autoRange], [[0, 255], false], "no sketch-less 'auto' for RGB");
    assert.deepEqual(new RastergeistLayer({ url: rgbUrls, rgb: true, range: [0, 3000] }).getStyle().range, [0, 3000]);
    assert.equal(new RastergeistLayer({ url: "https://example.test/dem.tif" }).getStyle().autoRange, true, "scalar default: auto");

    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    const query = () => h.worker.last("nativeTiles3857");
    h.layer.setSource({ url: rgbUrls, rgb: true });
    assert.deepEqual([query().vmin, query().vmax], [0, 255], "switching into RGB without a range");
    h.layer.setSource({ url: "https://example.test/dem.tif" });
    assert.equal(h.layer.getStyle().autoRange, true, "leaving RGB without a range: auto stretch");
    h.layer.setRange(10, 500);
    h.layer.setSource({ url: "https://example.test/dem2.tif", formula: "b0 * 2" });
    assert.deepEqual([h.layer.getStyle().range, query().vmin, query().vmax], [[10, 500], 10, 500], "scalar → scalar keeps the stretch");
    h.layer.setSource({ url: "https://example.test/dem3.tif", range: "auto" });
    assert.equal(h.layer.getStyle().autoRange, true, "unless 'auto' is requested");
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

/**
 * Resolves with the layer's next `done`, rejects at once with the worker's message on its next
 * `error`: a failed relay render must fail its test, not hang waiting for a `done` that never comes.
 */
function nextDone(layer, timeoutMs = 10000) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(reject, Error(`no done within ${timeoutMs} ms`)), timeoutMs);
    const onDone = (e) => finish(resolve, e), onError = (e) => finish(reject, Error(e.message));
    function finish(settle, value) {
      clearTimeout(timer);
      layer.off("done", onDone);
      layer.off("error", onError);
      settle(value);
    }
    layer.on("done", onDone);
    layer.on("error", onError);
  });
}

// Five tiled IFDs on a 2048² EPSG:3857 metre grid. Lay out the TIFF directories first,
// then the deflated 128² tiles in coarse-to-fine order, as in a range-readable COG.
function pitchedCog() {
  const tile = deflateSync(Buffer.alloc(128 * 128, 123));
  const SHORT = 3, LONG = 4, DOUBLE = 12;
  const width = { [SHORT]: 2, [LONG]: 4, [DOUBLE]: 8 };
  let cursor = 8;
  const levels = [2048, 1024, 512, 256, 128].map((size, level) => {
    const tiles = (size / 128) ** 2;
    const offsets = Array(tiles).fill(0);
    const tags = [
      [254, LONG, [Number(level > 0)]], [256, LONG, [size]], [257, LONG, [size]],
      [258, SHORT, [8]], [259, SHORT, [8]], [262, SHORT, [1]], [277, SHORT, [1]],
      [322, LONG, [128]], [323, LONG, [128]], [324, LONG, offsets],
      [325, LONG, Array(tiles).fill(tile.length)],
    ];
    if (level === 0) tags.push(
      [33550, DOUBLE, [1, 1, 0]], [33922, DOUBLE, [0, 0, 0, 0, size, 0]],
      [34735, SHORT, [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857]],
    );
    const start = cursor;
    cursor += 2 + tags.length * 12 + 4;
    const entries = tags.map(([tag, type, values], i) => {
      const entry = start + 2 + i * 12;
      const bytes = width[type] * values.length;
      const valueAt = bytes <= 4 ? entry + 8 : cursor;
      if (bytes > 4) cursor += bytes;
      return { tag, type, values, entry, valueAt };
    });
    return { start, entries, offsets };
  });
  for (const { offsets } of [...levels].reverse()) {
    for (let i = 0; i < offsets.length; i++) {
      offsets[i] = cursor;
      cursor += tile.length;
    }
  }
  const file = Buffer.alloc(cursor);
  file.write("II", 0);
  file.writeUInt16LE(42, 2);
  file.writeUInt32LE(levels[0].start, 4);
  const writeValue = { [SHORT]: file.writeUInt16LE, [LONG]: file.writeUInt32LE, [DOUBLE]: file.writeDoubleLE };
  for (const [i, { start, entries, offsets }] of levels.entries()) {
    file.writeUInt16LE(entries.length, start);
    file.writeUInt32LE(levels[i + 1]?.start ?? 0, start + 2 + entries.length * 12);
    for (const { tag, type, values, entry, valueAt } of entries) {
      file.writeUInt16LE(tag, entry);
      file.writeUInt16LE(type, entry + 2);
      file.writeUInt32LE(values.length, entry + 4);
      values.forEach((v, j) => writeValue[type].call(file, v, valueAt + j * width[type]));
      if (valueAt !== entry + 8) file.writeUInt32LE(valueAt, entry + 8);
    }
    for (const offset of offsets) tile.copy(file, offset);
  }
  return file;
}

/** The real relay worker and WASM engine bridged to a layer on the strict GL mock. */
async function realRelay(t, tag, { interrupt = null, layer: layerOptions = {}, tiff = null,
  center = [1032, 1968], zoom = 21.3, pitch = 0, size = 512 } = {}) {
  const wasm = await readFile(wasmPath);
  tiff ??= await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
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
  await import(new URL(`../host/worker.js?relay-${tag}=${Date.now()}`, import.meta.url).href);
  // Bridge: layer <-> worker scope, asynchronously like a real MessagePort.
  const bridge = {
    onmessage: null, onerror: null, terminated: false, posted: [],
    postMessage(msg) {
      // A near-zero frame slice makes the pump yield right after the manifest, before any strip.
      if (interrupt && msg.type === "nativeTiles3857") msg = { ...msg, sliceMs: 1e-9 };
      this.posted.push(msg);
      if (!this.terminated) queueMicrotask(() => scope.onmessage({ data: msg }));
    },
    terminate() { this.terminated = true; },
  };
  const emitted = [];
  scope.postMessage = (msg) => {
    emitted.push(msg);
    if (interrupt && msg.type === "nativeView") {
      const data = interrupt.message;
      interrupt.mark = emitted.length;
      interrupt = null;
      queueMicrotask(() => { scope.onmessage({ data }); });
    }
    queueMicrotask(() => { if (!bridge.terminated) bridge.onmessage?.({ data: msg }); });
  };
  const gl = new MockWebGL2({ width: size, height: size });
  const map = new FakeMap({ zoom });
  // seam_3857.tif: four 32x32 tiles covering x 1000..1064 m, y 1936..2000 m (1 m pixels). The camera
  // looks at the shared tile corner; the probe point is a pixel center inside the south-east tile.
  const toLngLat = (x, y) => [(x / CAP) * 180, (Math.atan(Math.exp((y / CAP) * Math.PI)) * 360) / Math.PI - 90];
  const [lng, lat] = toLngLat(...center);
  const layer = new RastergeistLayer({ url: "https://tiles.test/seam.tif", range: [0, 256], colormap: "viridis",
    workerFactory: () => bridge, verifyState: "always", ...layerOptions });
  const first = gl.nextId;
  t.after(async () => {
    // Abort the engine's fetches and let the worker drain its message before `self` goes away.
    if (!bridge.terminated) bridge.postMessage({ type: "cancel" });
    else queueMicrotask(() => scope.onmessage({ data: { type: "cancel" } }));
    await sleep(20);
    if (layer.map) layer.onRemove(map, gl);
    bridge.terminated = true;
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  const ready = new Promise((resolve) => layer.on("ready", resolve));
  layer.onAdd(map, gl);
  await ready;
  const cam = maplibreMatrix({ lng, lat, zoom, pitch, width: size, height: size });
  /** Render MapLibre frames until a query completes and every relayed op is uploaded. */
  async function settle() {
    const done = nextDone(layer);
    layer.render(gl, cam.matrix);
    await done;
    const deadline = performance.now() + 5000;
    do {
      layer.render(gl, cam.matrix);
      await sleep(1);
    } while ((layer.getTelemetry().queuedUploads || !(layer.getTelemetry().mappedPages || layer.getTelemetry().scenesDrawn)) &&
      performance.now() < deadline);
    return layer.getTelemetry();
  }
  return { layer, gl, map, cam, bridge, emitted, raf, first, settle, probeAt: toLngLat(1041.5, 1957.5) };
}

test("end to end: relay-mode worker decodes seam_3857.tif and the layer's cache mirrors it exactly",
  { skip: wasmPath ? false : "build rg_wasm.wasm (scripts/build-pages.sh) to run the WASM relay test" }, async (t) => {
    const { layer, gl, map, raf, first, bridge, settle, probeAt } = await realRelay(t, "e2e");
    const tel = await settle();
    // Four fine tiles (plus any coarser underlay tile the planner keeps while they stream).
    assert.ok(tel.mappedPages > 0 && tel.residentPages >= tel.mappedPages, JSON.stringify(tel));
    assert.ok(tel.strips >= 4 && tel.uploadedBytes >= 4 * 32 * 32 * 4);
    assert.equal(tel.stateHygiene.leaks, 0);
    assert.deepEqual(gl.violations, []);
    assert.ok(gl.draws.length >= 1);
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

test("end to end: a relay render the worker fails rejects immediately instead of waiting forever for done",
  { skip: wasmPath ? false : "build rg_wasm.wasm (scripts/build-pages.sh) to run the WASM relay test" }, async (t) => {
    const { layer, bridge, settle } = await realRelay(t, "rejects");
    await settle();
    const started = performance.now();
    const waiting = nextDone(layer, 5000);
    // An invalid scene list fails before submission.
    bridge.postMessage({ type: "nativeMosaic3857", scenes: [] });
    await assert.rejects(waiting, /scene/i);
    assert.ok(performance.now() - started < 2000, "rejected on the worker's error, not on a timeout");
  });

test("end to end: the relay worker streams two TIFF scenes into the layer's private mosaic target",
  { skip: wasmPath ? false : "build rg_wasm.wasm to run the relay test" }, async t => {
    const scenes = ["a","b"].map(name => ({url: `https://tiles.test/${name}.tif`}));
    const { layer, gl, map, first, settle, emitted } = await realRelay(t, "mosaic", {layer:{ scenes }});
    const tel = await settle();
    assert.equal(tel.claimTarget, "private");
    assert.equal(tel.scenesDrawn, 2);
    assert.equal(tel.stateHygiene.leaks, 0);
    assert.deepEqual(gl.violations, []);
    assert.equal(emitted.filter(m => m.type === "error").length, 0);
    layer.onRemove(map, gl);
    assert.deepEqual(gl.live(first), {});
  });

test("relay reports an unfunded private mosaic target before allocating or drawing", async t => {
  const scenes = ["https://tiles.test/a.tif", "https://tiles.test/b.tif"];
  const { layer, gl, map, first, settle } = await realRelay(t, "claim-budget", {
    layer: { scenes, gpuBudgetBytes: 1 << 20 },
  });
  await assert.rejects(settle(), /private mosaic claim target/);
  const stats = layer.getTelemetry();
  assert.equal(stats.claimTarget, "budget-exceeded");
  assert.equal(stats.drawCalls, 0);
  assert.equal(stats.stateHygiene.leaks, 0);
  layer.onRemove(map, gl);
  assert.deepEqual(gl.live(first), {});
});

test("end to end: private mosaic claim target byte accounting stays exact across 512²→256²→512² viewport-only resizes, restore, release and 32 MiB cap",
  { skip: wasmPath ? false : "build rg_wasm.wasm to run the relay test" }, async t => {
    const cap = 32 * 1024 * 1024;
    const scenes = ["a", "b"].map(name => ({ url: `https://tiles.test/${name}.tif` }));
    const { layer, gl, map, first, settle, emitted } = await realRelay(t, "viewport-claim-accounting", {
      size: 512,
      layer: { scenes, gpuBudgetBytes: cap, verifyState: "always" },
    });
    const lastDoneLedger = () => emitted.filter(m => m.type === "done").at(-1)?.proof?.pagedLedger;

    // 1. Initial 512x512 at 32 MiB mobile-low cap.
    const t512a = await settle();
    const l512a = lastDoneLedger();
    assert.ok(l512a, "worker reported ResidencyLedger stats");
    assert.equal(t512a.claimTarget, "private");
    assert.equal(layer._renderer.claim.bytes, 512 * 512 * 8);
    assert.equal(t512a.gpuBytes, l512a.gpuBytes, `512² initial: GpuLedger (${t512a.gpuBytes}) == ResidencyLedger (${l512a.gpuBytes})`);
    assert.ok(t512a.gpuBytes <= cap);

    // 2. Viewport-only resize 512² -> 256² (drawingBufferWidth/Height remain 512).
    gl.viewport(0, 0, 256, 256);
    assert.equal(gl.drawingBufferWidth, 512);
    assert.equal(gl.drawingBufferHeight, 512);
    const t256 = await settle();
    const l256 = lastDoneLedger();
    assert.equal(t256.claimTarget, "private");
    assert.equal(layer._renderer.claim.bytes, 256 * 256 * 8);
    assert.equal(t256.gpuBytes, l256.gpuBytes, `256² viewport-only: GpuLedger (${t256.gpuBytes}) == ResidencyLedger (${l256.gpuBytes})`);
    assert.equal(t512a.gpuBytes - t256.gpuBytes, 8 * (512 * 512 - 256 * 256), "exact 1,572,864 B delta on shrink");
    assert.ok(t256.gpuBytes <= cap);

    // 3. Viewport-only resize back 256² -> 512².
    gl.viewport(0, 0, 512, 512);
    const t512b = await settle();
    const l512b = lastDoneLedger();
    assert.equal(t512b.claimTarget, "private");
    assert.equal(layer._renderer.claim.bytes, 512 * 512 * 8);
    assert.equal(t512b.gpuBytes, l512b.gpuBytes, `512² restored: GpuLedger (${t512b.gpuBytes}) == ResidencyLedger (${l512b.gpuBytes})`);
    assert.ok(t512b.gpuBytes <= cap);

    // 4. Context loss and restore at 256² viewport.
    gl.viewport(0, 0, 256, 256);
    await settle();
    gl.loseContext();
    map.fire("webglcontextlost");
    gl.restoreContext();
    gl.viewport(0, 0, 256, 256);
    map.fire("webglcontextrestored");
    const tRestore = await settle();
    const lRestore = lastDoneLedger();
    assert.equal(tRestore.claimTarget, "private");
    assert.equal(layer._renderer.claim.bytes, 256 * 256 * 8);
    assert.equal(tRestore.gpuBytes, lRestore.gpuBytes, `after context restore: GpuLedger (${tRestore.gpuBytes}) == ResidencyLedger (${lRestore.gpuBytes})`);

    // 5. Release private claim target by switching to a single COG source.
    layer.setSource({ url: "https://tiles.test/a.tif" });
    const tSingle = await settle();
    const lSingle = lastDoneLedger();
    assert.equal(layer._renderer.claim, null, "claim target released for single source");
    assert.equal(tSingle.gpuBytes, lSingle.gpuBytes, `after release: GpuLedger (${tSingle.gpuBytes}) == ResidencyLedger (${lSingle.gpuBytes})`);
    assert.equal(tSingle.stateHygiene.leaks, 0);
    assert.deepEqual(gl.violations, []);

    layer.onRemove(map, gl);
    assert.deepEqual(gl.live(first), {});
  });

test("end to end: relayResync after a context restore re-sends the LUT and every visible tile",
  { skip: wasmPath ? false : "build rg_wasm.wasm (scripts/build-pages.sh) to run the WASM relay test" }, async (t) => {
    const { layer, gl, map, settle, probeAt } = await realRelay(t, "resync");
    const before = await settle();
    const lutBefore = layer._renderer.lut;
    assert.ok(gl.uploads.some((u) => u.texture === lutBefore && u.nonzero), "initial LUT upload");

    gl.loseContext();
    map.fire("webglcontextlost");
    gl.restoreContext();
    const sinceRestore = gl.uploads.length, callsBefore = gl.calls.length;
    map.fire("webglcontextrestored");
    assert.ok(gl.calls.slice(callsBefore).some(([name]) => name === "readPixels"), "self-test re-ran on the restored context");
    const resync = layer._worker.posted.filter((m) => m.type === "relayResync").at(-1);
    assert.ok(resync && resync.resubmit !== false, "the worker re-runs its last query");

    const after = await settle();
    const lut = layer._renderer.lut;
    assert.notEqual(lut, lutBefore, "a fresh renderer owns a fresh LUT texture");
    // Regression: the mirror used to remember its ramp and skip the LUT, leaving the new texture zeroed.
    const lutUploads = gl.uploads.slice(sinceRestore).filter((u) => u.texture === lut);
    assert.ok(lutUploads.length >= 1 && lutUploads.every((u) => u.nonzero && u.w === 256), "restored LUT is non-zero");
    assert.equal(after.mappedPages, before.mappedPages, "every visible tile re-uploaded");
    assert.ok(gl.draws.slice(-after.drawCalls).every((d) => d.lut === lut && gl.alive(d.pool)), "draws use restored objects");
    assert.deepEqual(gl.violations, []);
    assert.equal(after.contextRestores, 1);
    const out = await layer.inspect(probeAt);
    assert.equal(out.value, out.exact.value, "restored texels match the engine");
  });

/** A real relay run that receives `message` after its manifest and before its first strip. */
async function interruptedRelay(t, tag, message) {
  const interrupt = { message, mark: 0 };
  const relay = await realRelay(t, tag, { interrupt });
  relay.layer.render(relay.gl, relay.cam.matrix);
  const deadline = performance.now() + 3000;
  while (!interrupt.mark && performance.now() < deadline) await sleep(1);
  assert.ok(interrupt.mark, "the run reached its manifest");
  await sleep(250); // beyond two pace-gate watchdog periods
  assert.deepEqual(strips(relay.emitted), [], "no strip was relayed");
  return { ...relay, mark: interrupt.mark };
}

const streamed = (messages) => messages.filter((m) => ["relay", "progress", "done", "error"].includes(m.type));
const strips = (messages) => messages.flatMap((m) => (m.type === "relay" ? m.ops : [])).filter((op) => op.op === "strip");

test("end to end: relayResync { resubmit: false } retires the active run; no stale strip is uploaded",
  { skip: wasmPath ? false : "build rg_wasm.wasm (scripts/build-pages.sh) to run the WASM relay test" }, async (t) => {
    const { emitted, mark } = await interruptedRelay(t, "retire", { type: "relayResync", epoch: 99, resubmit: false });
    const after = streamed(emitted.slice(mark));
    assert.deepEqual(after.filter((m) => m.type !== "relay"), [], "no error, progress or done from the retired run");
    // The manifest batch may still flush after the interrupt; the mirror's clear must come last.
    assert.equal(after.flatMap((m) => m.ops.map((op) => op.op)).at(-1), "clear");
  });

test("end to end: relaySuspend stops the relay pump until relayResync restarts the query",
  { skip: wasmPath ? false : "build rg_wasm.wasm (scripts/build-pages.sh) to run the WASM relay test" }, async (t) => {
    const { bridge, emitted, mark } = await interruptedRelay(t, "suspend", { type: "relaySuspend" });
    bridge.postMessage({ ...bridge.posted.findLast((m) => m.type === "nativeTiles3857") }); // recorded, not run
    await sleep(50);
    assert.deepEqual(streamed(emitted.slice(mark)).filter((m) => m.type !== "relay"), []);
    bridge.postMessage({ type: "relayResync", epoch: 99, resubmit: true });
    const deadline = performance.now() + 3000;
    while (!emitted.slice(mark).some((m) => m.type === "done") && performance.now() < deadline) await sleep(5);
    const done = emitted.findIndex((m, i) => i >= mark && m.type === "done");
    assert.equal(emitted[done]?.epoch, 99);
    const uploads = strips(emitted.slice(mark, done));
    assert.ok(uploads.length >= 4);
    assert.equal(uploads.reduce((n, op) => n + op.values.byteLength, 0), emitted[done].stripBytes);
    assert.ok(!emitted.some((m) => m.type === "error"));
  });

// ==========================================================================================
// Real WebGL2: the layer's GLSL ES 3.00 programs in headless Chrome (SwiftShader)
// ==========================================================================================

// Runs in the page. One 16×16 R32UI tile fills a 64×64 framebuffer (4 px per texel) at z20 over
// (0°, 0°); the framebuffer is cleared to opaque blue first so compositing is observable.
async function pixelOracle(layerUrl, harnessUrl) {
  const { RastergeistLayer } = await import(layerUrl);
  const { FakeMap, FakeWorker, encodeR32ui, maplibreMatrix, relayMirror, stripDesc } = await import(harnessUrl);
  const {PagedFixture} = await import(new URL("./paged_harness.mjs",harnessUrl));
  const W = 64, H = 64, WORLD = 2 * Math.PI * 6378137;
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false,
    preserveDrawingBuffer: true, depth: true, stencil: true });
  const texel = 4 * WORLD / (512 * 2 ** 20), T = 16 * texel;
  const tile = { id: 0, ifd: 0, tx: 0, ty: 0, w: 16, h: 16, origin: [-T / 2, T / 2], extent: [0, -T, T, 0] };
  const matrix = maplibreMatrix({ lng: 0, lat: 0, zoom: 20, width: W, height: H }).matrix;
  function render({ value, rows = 16, lut, range, discrete = false, opacity = 1, hillshade = false }) {
    const map = new FakeMap({ zoom: 20 });
    let worker;
    const layer = new RastergeistLayer({ url: "https://oracle.test/a.tif", range, opacity, hillshade, filter: "nearest",
      uploadBudget: { bytes: Infinity, ms: Infinity },
      workerFactory: (u) => (worker = new FakeWorker(u)), verifyState: "always" });
    layer.onAdd(map, gl);
    worker.emit({ type: "ready", renderer: "relay" });
    const init = worker.posted[0];
    const mirror = relayMirror(init.capabilities, init.epoch);
    mirror.layer("oracle", "b0", false);
    mirror.style(range[0], range[1], false, lut, discrete);
    const f = new PagedFixture({origin:tile.origin,res:texel,pageLog2:4,
      levels:[{ifd:0,dims:[16,16],tile:[16,16],value:(x,y)=>value(y,x)}]});
    mirror.manifest(f.manifest());
    mirror.upload(...f.strip(0,0,0,0,rows));
    mirror.flush(worker);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    layer.render(gl, matrix);
    const pixels = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    const tel = layer.getTelemetry();
    layer.onRemove(map, gl);
    // Screen (x, y) with y down -> texel (x >> 2, y >> 2).
    const at = (x, y) => Array.from(pixels.subarray(4 * ((H - 1 - y) * W + x), 4 * ((H - 1 - y) * W + x) + 4));
    return { at, draws: tel.drawCalls, leaks: tel.stateHygiene.leaks, selfTest: tel.selfTest?.tested, error: gl.getError() };
  }
  const gray = Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : i >> 2));
  const flat = Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : 128));
  const out = {};
  // Compositing: left half 100, right half 200, texel (2, 2) nodata, rows 12–15 not arrived yet.
  const comp = { value: (r, c) => (r === 2 && c === 2 ? null : c < 8 ? 100 : 200), rows: 12, lut: gray, range: [0, 255] };
  const half = render({ ...comp, opacity: 0.5 }), full = render({ ...comp, opacity: 1 });
  out.composite = { half100: half.at(6, 6), half200: half.at(42, 6), nodata: half.at(10, 10), unarrived: half.at(6, 54),
    full100: full.at(6, 6), full200: full.at(42, 6), draws: half.draws, leaks: half.leaks + full.leaks,
    selfTest: half.selfTest, error: half.error || full.error };
  // Hillshade: the surface rises 1 m per meter eastward, so the slope faces west.
  const ramp = { value: (r, c) => c * texel, lut: flat, range: [0, 1000] };
  const shade = (azimuth, discrete = false) => render({ ...ramp, discrete,
    hillshade: { enabled: true, azimuth, altitude: 45, strength: 1, exaggeration: 1 } }).at(30, 30);
  out.hillshade = { west: shade(270), east: shade(90), off: render(ramp).at(30, 30),
    discreteWest: shade(270, true), discreteEast: shade(90, true) };
  return out;
}

test("SwiftShader WebGL2 pixel oracle: premultiplied opacity, nodata/unarrived transparency, Horn hillshade",
  { timeout: 90000 }, async (t) => {
    const shells = process.platform === "darwin" ? await Array.fromAsync(glob(join(homedir(),
      "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))) : [];
    const chrome = process.env.CHROME_BIN ?? [...shells.sort().reverse(), "/usr/bin/google-chrome", "/usr/bin/chromium",
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
    if (!chrome) return t.skip("Set CHROME_BIN to run the WebGL2 pixel oracle");
    const release = await acquireChromeLock();
    const dir = await mkdtemp(join(tmpdir(), "rg-maplibre-"));
    let browser, closed;
    t.after(async () => {
      browser?.kill();
      await closed;
      await rm(dir, { recursive: true, force: true, maxRetries: 4 });
      await release();
    });
    const layerUrl = new URL("../maplibre/rastergeist-layer.js", import.meta.url).href;
    const harnessUrl = new URL("./maplibre_harness.mjs", import.meta.url).href;
    const page = join(dir, "oracle.html");
    await writeFile(page, `<script type="module">
      try {
        const result = await (${pixelOracle.toString()})(${JSON.stringify(layerUrl)}, ${JSON.stringify(harnessUrl)});
        console.log("RG_MAPLIBRE_ORACLE " + JSON.stringify(result));
      } catch (err) {
        console.log("RG_MAPLIBRE_ORACLE " + JSON.stringify({ error: String(err.stack ?? err) }));
      }
    </script>`);
    const processFlags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
    browser = spawn(chrome, ["--headless", "--no-sandbox", ...processFlags, "--disable-gpu-compositing", "--use-gl=angle",
      "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files", "--enable-logging=stderr",
      "--disable-background-networking", "--disable-dev-shm-usage", "--user-data-dir=" + join(dir, "profile"),
      new URL(`file://${page}`).href], { stdio: ["ignore", "ignore", "pipe"] });
    closed = new Promise((resolve) => browser.once("close", resolve));
    let result;
    for await (const line of createInterface({ input: browser.stderr })) {
      const match = line.match(/RG_MAPLIBRE_ORACLE (\{.*\})", source:/);
      if (match) { result = JSON.parse(match[1]); break; }
    }
    assert.ok(result, "Chrome exited before reporting the pixel oracle");
    assert.ok(!result.error, result.error);
    const near = (actual, expected, tol = 2) => expected.every((v, i) => Math.abs(actual[i] - v) <= tol);
    const c = result.composite;
    t.diagnostic("composite " + JSON.stringify(c) + " hillshade " + JSON.stringify(result.hillshade));
    assert.equal(c.error, 0, "no GL error");
    assert.equal(c.selfTest, true, "the GLSL self-test passed on real WebGL2");
    assert.equal(c.leaks, 0, "verified state restore on a real context");
    assert.ok(c.draws >= 1);
    // Premultiplied "over" onto opaque blue: rgb = gray·α + blue·(1 − α), alpha stays 1.
    assert.ok(near(c.half100, [50, 50, 178, 255]), `opacity 0.5 over blue: ${c.half100}`);
    assert.ok(near(c.half200, [100, 100, 228, 255]), `opacity 0.5 over blue: ${c.half200}`);
    assert.ok(near(c.full100, [100, 100, 100, 255]) && near(c.full200, [200, 200, 200, 255]), "opaque texels");
    assert.deepEqual(c.nodata, [0, 0, 255, 255], "nodata is transparent");
    assert.deepEqual(c.unarrived, [0, 0, 255, 255], "rows past the ready frontier are transparent");
    const h = result.hillshade;
    assert.ok(near(h.off, [128, 128, 128, 255]), `hillshade off: ${h.off}`);
    assert.ok(h.west[0] > 170, `west-lit west-facing slope is brighter than flat: ${h.west}`);
    assert.ok(h.east[0] < 20, `east light leaves the west-facing slope in shadow: ${h.east}`);
    assert.ok(near(h.discreteWest, [128, 128, 128, 255]) && near(h.discreteEast, [128, 128, 128, 255]),
      "categorical rasters are never hillshaded");
  });

describe("P2-PR-06 layer hardening", () => {
  const SKETCH = (p2, p98) => ({ valid: 100, invalid: 0, min: 0, max: 50, mean: 20, stddev: 5, p2, p50: 20, p98, bins: [1] });
  const OTHER = "https://example.test/other.tif";

  test("setSource() is atomic: a rejected candidate changes nothing and cannot be activated by a pan", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const before = h.layer.getSource(), style = h.layer.getStyle(), posts = h.worker.posted.length;
    assert.throws(() => h.layer.setSource({ url: OTHER, range: [9, 2], colormap: "magma" }), RangeError);
    assert.throws(() => h.layer.setSource({ url: OTHER, colormap: "nope-not-a-map" }));
    assert.deepEqual(h.layer.getSource(), before);
    assert.deepEqual(h.layer.getStyle(), style);
    assert.equal(h.worker.posted.length, posts, "nothing posted (no resync, no plan)");
    h.layer._plan(true);
    assert.deepEqual(h.worker.last("nativeTiles3857").sources, before.urls);
  });

  test("setRange('auto') during a newer plan never applies the previous plan's sketch", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const a = h.worker.last("nativeTiles3857").viewportId;
    h.worker.emit({ type: "done", viewportId: a, sketch: SKETCH(1, 9), stats: {} });
    h.layer._plan(true); // plan B starts
    const b = h.worker.last("nativeTiles3857").viewportId;
    h.layer.setRange("auto");
    assert.equal(h.layer.getStyle().autoRange, true, "still armed");
    assert.deepEqual(h.layer.getStyle().range, [0, 4000], "A's range was not applied");
    h.worker.emit({ type: "done", viewportId: b, sketch: SKETCH(2, 8), stats: {} });
    assert.deepEqual(h.layer.getStyle().range, [2, 8]);
    assert.equal(h.layer.getStyle().autoRange, false);
  });

  test("switching source while context-lost: the old plan's done cannot bake its range into the new source", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const old = h.worker.last("nativeTiles3857").viewportId;
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    h.layer.setSource({ url: OTHER, range: "auto" });
    h.worker.emit({ type: "done", viewportId: old, sketch: SKETCH(1, 9), stats: {} });
    h.worker.emit({ type: "progress", viewportId: old, bytesIn: 77, httpGets: 3 });
    assert.deepEqual(h.layer.getStyle().range, [0, 4000]);
    assert.equal(h.layer.getStyle().autoRange, true);
    assert.equal(h.layer.getTelemetry().sketch, null);
    assert.equal(h.layer.getTelemetry().bytesFetched, 0, "stale progress ignored");
    h.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    const q = h.worker.last("nativeTiles3857");
    assert.deepEqual(q.sources, [OTHER]);
    h.worker.emit({ type: "done", viewportId: q.viewportId, sketch: SKETCH(3, 4), stats: {} });
    assert.deepEqual(h.layer.getStyle().range, [3, 4]);
  });

  test("range ownership: duplicate provisional stretch is ignored and authoritative final sketch resolves both awaiting and provisional", (t) => {
    const h = setup(t, { layer: { range: "auto" } });
    assert.equal("autoRange" in h.layer._style, false, "autoRange is derived from _range, not stored in _style");
    assert.equal(h.layer.getStyle().autoRange, true);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const vp1 = h.worker.last("nativeTiles3857").viewportId;

    // First provisional stretch transitions awaitingSketch -> provisional.
    h.worker.emit({ type: "provisionalStretch", viewportId: vp1, p02: 10, p98: 90 });
    assert.deepEqual(h.layer._range, { kind: "provisional", rev: h.layer._sourceRev, range: [10, 90] });
    assert.deepEqual(h.layer.getStyle().range, [10, 90]);
    assert.equal(h.layer.getStyle().autoRange, true, "provisional still awaits authoritative final sketch");
    const styleCountAfterFirst = h.worker.of("nativeStyle").length;

    // Second provisional stretch is ignored (must not overwrite the first).
    h.worker.emit({ type: "provisionalStretch", viewportId: vp1, p02: 20, p98: 80 });
    assert.deepEqual(h.layer._range, { kind: "provisional", rev: h.layer._sourceRev, range: [10, 90] });
    assert.deepEqual(h.layer.getStyle().range, [10, 90]);
    assert.equal(h.worker.of("nativeStyle").length, styleCountAfterFirst, "no duplicate nativeStyle sent");

    // Authoritative final sketch from provisional transitions provisional -> applied.
    h.worker.emit({ type: "done", viewportId: vp1, sketch: SKETCH(12, 88), stats: {} });
    assert.deepEqual(h.layer._range, { kind: "applied", rev: h.layer._sourceRev, range: [12, 88] });
    assert.deepEqual(h.layer.getStyle().range, [12, 88]);
    assert.equal(h.layer.getStyle().autoRange, false);

    // Authoritative final sketch directly from awaitingSketch (without provisional).
    h.layer._plan(true);
    const vp2 = h.worker.last("nativeTiles3857").viewportId;
    h.layer.setRange("auto");
    assert.deepEqual(h.layer._range, { kind: "awaitingSketch", rev: h.layer._sourceRev });
    assert.equal(h.layer.getStyle().autoRange, true);
    h.worker.emit({ type: "done", viewportId: vp2, sketch: SKETCH(5, 95), stats: {} });
    assert.deepEqual(h.layer._range, { kind: "applied", rev: h.layer._sourceRev, range: [5, 95] });
    assert.deepEqual(h.layer.getStyle().range, [5, 95]);
    assert.equal(h.layer.getStyle().autoRange, false);
  });

  test("range ownership: manual override, source replacement, and stale viewport provisional stretches", (t) => {
    const h = setup(t, { layer: { range: "auto" } });
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const vp1 = h.worker.last("nativeTiles3857").viewportId;

    // Stale viewport provisional stretch is ignored.
    h.layer._plan(true);
    const vp2 = h.worker.last("nativeTiles3857").viewportId;
    const styleCountBeforeStale = h.worker.of("nativeStyle").length;
    h.worker.emit({ type: "provisionalStretch", viewportId: vp1, p02: 1, p98: 2 });
    assert.deepEqual(h.layer._range, { kind: "awaitingSketch", rev: h.layer._sourceRev });
    assert.equal(h.worker.of("nativeStyle").length, styleCountBeforeStale);

    // Current viewport provisional stretch applies, then source replacement re-arms awaitingSketch for new rev.
    h.worker.emit({ type: "provisionalStretch", viewportId: vp2, p02: 10, p98: 50 });
    assert.deepEqual(h.layer._range, { kind: "provisional", rev: h.layer._sourceRev, range: [10, 50] });
    const revBefore = h.layer._sourceRev;
    h.layer.setSource({ url: OTHER });
    const vp3 = h.worker.last("nativeTiles3857").viewportId;
    assert.equal(h.layer._sourceRev, revBefore + 1);
    assert.deepEqual(h.layer._range, { kind: "awaitingSketch", rev: h.layer._sourceRev });
    assert.equal(h.layer.getStyle().autoRange, true);

    // Stale provisional & done from old source are rejected; new source accepts a fresh provisional stretch.
    h.worker.emit({ type: "provisionalStretch", viewportId: vp2, p02: 7, p98: 77 });
    assert.deepEqual(h.layer._range, { kind: "awaitingSketch", rev: h.layer._sourceRev });
    h.worker.emit({ type: "provisionalStretch", viewportId: vp3, p02: 15, p98: 65 });
    assert.deepEqual(h.layer._range, { kind: "provisional", rev: h.layer._sourceRev, range: [15, 65] });
    assert.deepEqual(h.layer.getStyle().range, [15, 65]);

    // Manual override from provisional locks range and rejects subsequent provisional and done sketches.
    h.layer.setRange(100, 200);
    assert.deepEqual(h.layer._range, { kind: "manual" });
    assert.equal(h.layer.getStyle().autoRange, false);
    assert.deepEqual(h.layer.getStyle().range, [100, 200]);
    const styleCountAfterManual = h.worker.of("nativeStyle").length;
    h.worker.emit({ type: "provisionalStretch", viewportId: vp3, p02: 1, p98: 9 });
    h.worker.emit({ type: "done", viewportId: vp3, sketch: SKETCH(2, 8), stats: {} });
    assert.deepEqual(h.layer._range, { kind: "manual" });
    assert.deepEqual(h.layer.getStyle().range, [100, 200]);
    assert.equal(h.worker.of("nativeStyle").length, styleCountAfterManual);

    // Manual override from awaitingSketch also blocks both provisional and final sketch.
    h.layer._plan(true);
    const vp4 = h.worker.last("nativeTiles3857").viewportId;
    h.layer.setRange("auto");
    assert.equal(h.layer._range.kind, "awaitingSketch");
    h.layer.setRange(300, 400);
    assert.deepEqual(h.layer._range, { kind: "manual" });
    assert.equal(h.layer.getStyle().autoRange, false);
    h.worker.emit({ type: "provisionalStretch", viewportId: vp4, p02: 3, p98: 33 });
    h.worker.emit({ type: "done", viewportId: vp4, sketch: SKETCH(4, 44), stats: {} });
    assert.deepEqual(h.layer.getStyle().range, [300, 400]);
  });

  test("a relay startup failure is terminal: the layer fails and detaches its worker", (t) => {
    const h = setup(t, { ready: false });
    const errors = [];
    h.layer.on("error", (e) => errors.push(e));
    h.worker.emit({ type: "error", message: "Relay init failed: no wasm", fatal: true, startup: true });
    assert.equal(h.layer.getTelemetry().state, "failed");
    assert.equal(h.worker.terminated, true);
    assert.equal(errors.length, 1);
    assert.equal(errors[0].fatal, true);
  });

  test("even an unflagged pre-ready error is terminal", (t) => {
    const h = setup(t, { ready: false });
    h.worker.emit({ type: "error", message: "Relay init failed: x" });
    assert.equal(h.layer.getTelemetry().state, "failed");
    assert.equal(h.worker.terminated, true);
  });

  test("a pending readiness wait settles when startup fails", async (t) => {
    const h = setup(t, { ready: false });
    const wait = h.layer._whenReady(60000);
    h.worker.emit({ type: "error", message: "WASM init failed", fatal: true });
    assert.equal(await wait, false);
  });

  test("transport death settles probe waiters too", async (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    const probe = h.layer.getSourceBounds({ timeoutMs: 0 });
    h.worker.onerror({ message: "boom" });
    assert.equal(await probe, null);
    assert.equal(h.layer._waiters.size, 0);
  });

  function startRecovery(t) {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const { viewportId, bounds } = h.worker.last("nativeTiles3857");
    h.layer._onRenderError(new Error("replay"));
    const { epoch } = h.worker.last("relayResync");
    return { ...h, epoch, viewportId, bounds };
  }

  test("a replayed viewport composite resets recovery after the patch draws", (t) => {
    const { layer, worker, gl, cam, epoch, viewportId, bounds } = startRecovery(t);
    worker.emit({ type: "relay", epoch, ops: [
      { op: "style", min: 0, max: 4000, bilinear: true, lut: LUT, discrete: false },
      { op: "viewportComposite", bounds, width: 1, height: 1 },
      { op: "compositePatch", rect: [0, 0, 1, 1], values: new Uint32Array([1]) },
    ] });
    worker.emit({ type: "done", epoch, viewportId, stripBytes: 4 });
    assert.equal(layer._recovery?.attempt, 1);
    layer.render(gl, cam.matrix);
    assert.equal(layer._recovery, null);
    assert.equal(layer.getTelemetry().strips, 0);
  });

  test("an empty replay needs a matching completion and a successful drain", (t) => {
    const { layer, worker, gl, cam, epoch, viewportId } = startRecovery(t);
    const done = { type: "done", epoch, viewportId, stripBytes: 0 };
    worker.emit({ ...done, epoch: epoch - 1 });
    worker.emit({ ...done, viewportId: viewportId - 1 });
    worker.emit({ ...done, epoch: undefined });
    worker.emit({ ...done, stripBytes: 4 });
    assert.equal(layer._recovery?.attempt, 1);
    worker.emit({ type: "relay", epoch, ops: [{ op: "clear" }] });
    worker.emit(done);
    assert.equal(layer._recovery?.attempt, 1);
    layer.render(gl, cam.matrix);
    assert.equal(layer._recovery, null);

    layer._onRenderError(new Error("another replay"));
    assert.equal(layer._recovery?.attempt, 1);
    worker.emit({ ...done, epoch: worker.last("relayResync").epoch });
    assert.equal(layer._recovery, null, "no uploads or draw required");
  });

  test("context loss and a resync without resubmission retire the in-flight plan", (t) => {
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    assert.equal(h.layer._t.inFlight, true);
    h.layer._resync("source changed", false);
    assert.equal(h.layer._t.inFlight, false);
    h.layer._plan(true);
    assert.equal(h.layer._t.inFlight, true);
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    assert.equal(h.layer._t.inFlight, false);
  });

  test("recovery keeps its attempt count across replayed manifests: a manifest-then-bad-strip loop is fatal", (t) => {
    const h = setup(t);
    const errors = [];
    h.layer.on("error", (e) => errors.push(e));
    const [tile] = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom), nx: 1, ny: 1 });
    const bad = { op: "strip", desc: [1, 9, 0, 9, 9, 0, 1, 64, 64, 3], values: new Uint32Array(64) };
    let epoch = h.init.epoch, resyncs = 0;
    const mirror = h.mirror; // its manifest sequence keeps advancing, so each replayed manifest applies
    for (let i = 0; i < 8 && h.layer.getTelemetry().state !== "failed"; i++) {
      feed(mirror, [tile], { style: i === 0 });
      const manifest = mirror.flush({ emit() {} }).filter((op) => op.op === "manifest");
      h.worker.emit({ type: "relay", epoch, ops: [...manifest, bad], bytes: 0 });
      h.layer.render(h.gl, h.cam.matrix);
      const r = h.worker.last("relayResync");
      if (r && r.epoch !== epoch) { epoch = r.epoch; resyncs++; }
    }
    assert.equal(h.layer.getTelemetry().state, "failed");
    assert.ok(resyncs <= 3, `gave up after ${resyncs} resyncs`);
  });

  test("a recovery that applies and draws a replayed batch ends cleanly (streak resets)", (t) => {
    const h = setup(t);
    const tiles = tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) });
    h.worker.emit({ type: "relay", epoch: h.init.epoch, bytes: 0, ops: [
      { op: "strip", desc: [1, 9, 0, 9, 9, 0, 1, 64, 64, 3], values: new Uint32Array(64) }] });
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.layer._recovery?.attempt, 1);
    const epoch = h.worker.last("relayResync").epoch;
    const mirror = relayMirror(h.init.capabilities, epoch);
    feed(mirror, tiles);
    h.worker.emit({ type: "relay", epoch, ops: mirror.flush({ emit() {} }), bytes: 0 });
    drain(h);
    assert.equal(h.layer._recovery, null);
    assert.notEqual(h.layer.getTelemetry().state, "failed");
  });
});

// ==========================================================================================
// 7. Paged native (Manifest v4, issue #68 PR 2): the GPU page pool on MapLibre's context
// ==========================================================================================

describe("7. Paged native (Manifest v4)", () => {
  // A 64 x 64 raster in 32-texel tiles over a 32 x 32 overview, in 16-texel pages, centred on the view.
  const pagedFixture = (h, options = {}) => {
    const res = resAt(VIEW.zoom);
    return new PagedFixture({ levels: [
      { ifd: 0, dims: [64, 64], tile: [32, 32], value: (x, y) => 1 + x + 64 * y },
      { ifd: 1, dims: [32, 32], tile: [32, 32], value: (x, y) => 5000 + x + 32 * y },
    ], pageLog2: 4, atlasLog2: 1, origin: [h.cx - 32 * res, h.cy + 32 * res], res, ...options });
  };
  function feedPaged(h, f, mirror = h.mirror, { style = true, manifest = f.manifest() } = {}) {
    mirror.layer("src", "b0", false);
    if (style) mirror.style(0, 6000, true, LUT, false);
    mirror.manifest(manifest);
    for (const l of [1, 0]) for (const [tx, ty] of f.tiles(l)) mirror.upload(...f.strip(l, tx, ty));
  }

  test("the layer defaults to paged rendering where the self-test verifies the pool, and says so to the worker", (t) => {
    const off = setup(t, { layer: { pagedNative: false } });
    assert.equal(off.layer.getTelemetry().state,"failed");
    assert.equal(off.workers.length,0);

    const on = setup(t, { dirty: true });
    assertSameState(on.gl.state(), on.initial);
    assert.equal(on.init.pagedNative, true);
    assert.equal(on.init.capabilities.pagedNative, true);
    assert.equal(on.init.capabilities.maxArrayTextureLayers, 2048);
    // Two more programs (the paged scalar and RGBA passes); still one texture and one buffer.
    assert.deepEqual(on.gl.live(on.firstId), { Buffer: 1, Program: 3, Texture: 1 });
    assert.equal(on.layer.getTelemetry().stateHygiene.leaks, 0);

    // A context whose probe fails keeps the per-tile path and asks the worker for nothing paged.
    const weak = setup(t, { layer: { pagedNative: true }, gl: { maxArrayTextureLayers: 64 } });
    assert.equal(weak.workers.length,0);
    assert.deepEqual(weak.gl.live(weak.firstId), {});
    assert.equal(weak.layer.getTelemetry().state,"failed");

  });

  test("render(): a paged view uploads into the pool, flushes the page table once and draws once, restoring all state", (t) => {
    // pageTableBytes accumulates across frames. Keep this single-flush fixture
    // in one frame even if the test process is descheduled between uploads.
    const h = setup(t, { dirty: true, layer: {
      pagedNative: true, verifyState: "always", uploadBudget: { bytes: Infinity, ms: Infinity },
    } });
    const f = pagedFixture(h);
    feedPaged(h, f);
    h.mirror.flush(h.worker);
    const before = h.gl.state(), draws = h.gl.draws.length;
    drain(h);
    assertSameState(h.gl.state(), before);
    assert.deepEqual(h.gl.violations, []);
    const tel = h.layer.getTelemetry();
    assert.equal(tel.stateHygiene.leaks, 0);
    assert.ok(tel.stateHygiene.checks >= 3);
    assert.deepEqual([tel.residentPages, tel.mappedPages, tel.drawCalls, tel.scenesDrawn, tel.instances], [f.mapped.size, f.mapped.size, 1, 1, 1]);
    assert.equal(tel.paged.divergences, 0);
    assert.deepEqual(tel.paged.pool, { pageSize: 16, atlas: 2, layers: 5, slots: 20, used: 20, parked: 0, rgba: false });
    assert.equal(tel.gpuBytes, 1024 + 4096 + f.poolBytes + f.tableBytes + 4 * 24 + 6 * 2, "LUT + origins + pool + page table + mesh");
    assert.ok(tel.pageTableBytes > 0 && tel.pageTableBytes <= f.tableBytes);
    // Every frame since the manifest drew the scene exactly once, through the pool and the page table.
    const frames = h.gl.draws.slice(draws);
    assert.equal(frames.length, 1);
    assert.ok(frames[0].pool && frames[0].pageTable && frames[0].uniforms.u_levels === 2);
    // A second frame uploads nothing and re-sends no scene uniform.
    const uploads = h.gl.uploads.length;
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.gl.uploads.length, uploads);
    assert.equal(h.gl.draws.length, draws + frames.length + 1);
    // The value under the cursor comes back from the pool.
    assert.deepEqual(h.layer._lookup(h.cx + 0.5 * resAt(VIEW.zoom), h.cy - 0.5 * resAt(VIEW.zoom)),
      { value: 1 + 32 + 64 * 32, valid: true, ifd: 0, tx: 1, ty: 1, col: 0, row: 0 });
    assertSameState(h.gl.state(), before);
    h.layer.onRemove(h.map, h.gl);
    assert.deepEqual(h.gl.live(h.firstId), {});
  });

  test("firstPaintMs waits for a frame that draws the plan's rows inside the frustum (#60)", (t) => {
    const h = setup(t, { layer: { pagedNative: true, uploadBudget: { bytes: Infinity, ms: Infinity } } });
    const paints = [];
    h.layer.on("firstPaint", (m) => paints.push(m));
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan();
    const viewportId = h.worker.last("nativeTiles3857").viewportId;
    h.worker.emit({ type: "nativeView", qid: 1, viewportId, rowStreaming: true, proof: {} });
    // The raster's top 16 rows lie above the viewport; row 16 is its first visible row.
    const res = resAt(VIEW.zoom), half = h.gl.drawingBufferHeight / 2;
    const f = pagedFixture(h, { origin: [h.cx - 32 * res, h.cy + (half + 16) * res] });
    h.mirror.layer("src", "b0", false);
    h.mirror.style(0, 6000, true, LUT, false);
    h.mirror.manifest(f.manifest());
    const frame = (...strips) => {
      for (const strip of strips) h.mirror.upload(...strip);
      h.mirror.flush(h.worker);
      drain(h);
      return h.layer.getTelemetry();
    };
    // Rows 0..15 of both top tiles are uploaded and a frame is drawn: nothing visible yet.
    let tel = frame(f.strip(0, 0, 0, 0, 16), f.strip(0, 1, 0, 0, 16));
    assert.deepEqual([tel.strips, tel.drawCalls, tel.firstPaintMs, paints.length], [2, 1, null, 0]);
    // A strip of another query (a superseded plan's stragglers) is not this plan's paint.
    const stale = f.strip(0, 0, 0, 16, 4);
    stale[0][0] = 7;
    tel = frame(stale);
    assert.deepEqual([tel.strips, tel.firstPaintMs, paints.length], [3, null, 0]);
    // Its first visible rows, then the frame that draws them.
    tel = frame(f.strip(0, 1, 0, 16, 4));
    assert.ok(tel.firstPaintMs >= 0, `first paint ${tel.firstPaintMs}`);
    assert.deepEqual(paints, [{ type: "firstPaint", viewportId, firstPaintMs: tel.firstPaintMs }]);
    // Reported once per plan: later strips and the plan's completion leave it alone.
    const first = tel.firstPaintMs;
    frame(f.strip(1, 0, 0));
    h.worker.emit({ type: "done", viewportId, stats: {}, firstEmitMs: 1, elapsedMs: 2, stripBytes: 1 });
    assert.deepEqual([h.layer.getTelemetry().firstPaintMs, paints.length], [first, 1]);
    // The next plan starts over.
    h.layer._plan(true);
    assert.equal(h.layer.getTelemetry().firstPaintMs, null);
  });

  // A plan with its NativeView seen, and a 64 x 64 raster whose top 16 rows lie above the viewport.
  function paintPlan(t) {
    const h = setup(t, { layer: { pagedNative: true, uploadBudget: { bytes: Infinity, ms: Infinity } } });
    const paints = [];
    h.layer.on("firstPaint", (m) => paints.push(m));
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan();
    const viewportId = h.worker.last("nativeTiles3857").viewportId;
    h.worker.emit({ type: "nativeView", qid: 1, viewportId, rowStreaming: true, proof: {} });
    const res = resAt(VIEW.zoom), half = h.gl.drawingBufferHeight / 2;
    const f = pagedFixture(h, { origin: [h.cx - 32 * res, h.cy + (half + 16) * res] });
    h.mirror.layer("src", "b0", false);
    h.mirror.style(0, 6000, true, LUT, false);
    h.mirror.manifest(f.manifest());
    // The same camera moved `px` screen pixels north.
    const north = (px) => {
      const [lng, lat] = mercator3857ToLonLat(h.cx, h.cy + px * res);
      return maplibreMatrix({ ...VIEW, lng, lat, width: h.gl.drawingBufferWidth, height: h.gl.drawingBufferHeight }).matrix;
    };
    const frame = (matrix, ...strips) => {
      for (const strip of strips) h.mirror.upload(...strip);
      h.mirror.flush(h.worker);
      drain(h, matrix);
      return h.layer.getTelemetry();
    };
    return { ...h, paints, viewportId, f, res, north, frame };
  }

  test("a firstPaint listener may remove the layer: the frame ends cleanly", (t) => {
    const h = paintPlan(t), errors = [];
    h.layer.on("error", (e) => errors.push(e.message));
    h.frame(h.cam.matrix, h.f.strip(0, 0, 0, 0, 16));
    const before = h.gl.state();
    h.layer.on("firstPaint", () => {
      assertSameState(h.gl.state(), before);
      h.layer.onRemove(h.map, h.gl);
    });
    h.frame(h.north(24));
    assert.equal(h.paints.length, 1);
    assert.deepEqual(errors, []);
    assertSameState(h.gl.state(), before);
    assert.equal(h.layer.getTelemetry().state, "removed");
  });

  test("rows uploaded while the camera did not show them count on the frame that does, without a new plan (#60)", (t) => {
    const h = paintPlan(t);
    // Rows 0..15 arrive and frames draw the raster's visible (still empty) rows: not a paint.
    let tel = h.frame(h.cam.matrix, h.f.strip(0, 0, 0, 0, 16));
    h.layer.render(h.gl, h.cam.matrix);
    tel = h.layer.getTelemetry();
    assert.ok(h.layer._stats.draws > 0, "the scene itself is drawn");
    assert.deepEqual([tel.strips, tel.firstPaintMs, h.paints.length], [1, null, 0]);
    // The camera pans north over those rows. No strip is uploaded and no plan is posted.
    const posted = h.worker.posted.length;
    tel = h.frame(h.north(24));
    assert.ok(tel.firstPaintMs >= 0, `the retained rows were drawn: ${tel.firstPaintMs}`);
    assert.deepEqual([tel.strips, h.paints.length], [1, 1]);
    assert.ok(h.worker.posted.slice(posted).every((m) => m.type !== "nativeTiles3857"), "no new plan");
    assert.equal(h.layer._paint.strips.size, 0, "the coverage is released once the paint is recorded");
  });

  test("a failed plan reports no first paint, and a resubmitted query starts its coverage over (#60)", (t) => {
    const h = paintPlan(t);
    h.frame(h.cam.matrix, h.f.strip(0, 0, 0, 0, 16));
    assert.equal(h.layer._paint.strips.size, 1);
    // The same plan resubmitted under another query (a resync): the old query's rows are gone.
    h.worker.emit({ type: "nativeView", qid: 2, viewportId: h.viewportId, rowStreaming: true, proof: {} });
    assert.equal(h.layer._paint.strips.size, 0);
    h.frame(h.cam.matrix, h.f.strip(0, 0, 0, 16, 4)); // a straggler of query 1, visible rows
    assert.deepEqual([h.layer._paint.strips.size, h.layer.getTelemetry().firstPaintMs, h.paints.length], [0, null, 0]);

    // A plan that fails before any frame shows its uploaded rows.
    const g = paintPlan(t);
    g.frame(g.cam.matrix, g.f.strip(0, 0, 0, 0, 16));
    assert.equal(g.layer._paint.strips.size, 1);
    g.layer.on("error", () => {});
    g.worker.emit({ type: "error", viewportId: g.viewportId, message: "engine failed" });
    const tel = g.frame(g.north(24));
    assert.ok(g.layer._stats.draws > 0);
    assert.deepEqual([tel.firstPaintMs, g.paints.length, g.layer._paint.strips.size], [null, 0, 0]);
  });

  test("a composite patch is a first paint only for the plan that emitted it and where the frustum shows it (#60)", (t) => {
    const h = setup(t, { layer: { uploadBudget: { bytes: Infinity, ms: Infinity } } });
    const paints = [];
    h.layer.on("firstPaint", (m) => paints.push(m));
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const viewportId = h.worker.last("nativeTiles3857").viewportId;
    const { epoch } = h.init;
    h.worker.emit({ type: "nativeView", qid: 5, viewportId, rowStreaming: false, proof: {} });
    // A 64 x 64 composite reaching two viewports from the camera on every side.
    const res = resAt(VIEW.zoom), reach = 2 * Math.max(h.gl.drawingBufferWidth, h.gl.drawingBufferHeight) * res;
    const bounds = [h.cx - reach, h.cy - reach, h.cx + reach, h.cy + reach];
    const patch = (query, rect) => ({ op: "compositePatch", rect, values: new Uint32Array(rect[2] * rect[3]).fill(encodeR32ui(1)), query });
    const frame = (...ops) => {
      h.worker.emit({ type: "relay", epoch, ops });
      drain(h);
      return h.layer.getTelemetry().firstPaintMs;
    };
    assert.equal(frame({ op: "style", min: 0, max: 4000, bilinear: true, lut: LUT, discrete: false },
      { op: "viewportComposite", bounds, width: 64, height: 64, query: 5 }), null);
    // A superseded plan's straggling patch, right under the camera: not this plan's paint.
    assert.equal(frame(patch(4, [30, 30, 4, 4])), null);
    assert.equal(frame({ op: "compositePatch", rect: [30, 30, 4, 4], values: new Uint32Array(16).fill(encodeR32ui(1)) }), null, "an unowned patch");
    // This plan's patch in the composite's off-screen corner: drawn, but not inside the frustum.
    assert.equal(frame(patch(5, [0, 0, 2, 2])), null);
    assert.equal(h.layer._stats.draws, 1);
    assert.equal(paints.length, 0);
    // Its patch under the camera.
    const ms = frame(patch(5, [31, 31, 2, 2]));
    assert.ok(ms >= 0, `first paint ${ms}`);
    assert.deepEqual(paints, [{ type: "firstPaint", viewportId, firstPaintMs: ms }]);
  });

  test("a POOL-bearing manifest gets a frame's upload budget to itself", (t) => {
    const h = setup(t, { layer: { pagedNative: true, uploadBudget: { bytes: 4096, ms: 1e9 } } });
    const f = pagedFixture(h);
    feedPaged(h, f);
    h.mirror.flush(h.worker);
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.layer.getTelemetry().strips,0);
    const firstAck = h.worker.last("relayAck").bytes;
    h.layer.render(h.gl,h.cam.matrix);
    const tel = h.layer.getTelemetry();
    // layer + style + manifest: the pool's bytes exhaust the budget before any strip.
    assert.equal(tel.strips, 0);
    assert.equal(tel.paged.pools, 1);
    assert.ok(tel.maxUploadBytesPerFrame >= f.poolBytes + f.tableBytes, "the allocation is charged to the budget");
    assert.ok(tel.uploadedBytes < 4096, "but only wire bytes count as uploaded and are acknowledged");
    assert.equal(firstAck + h.worker.last("relayAck").bytes, tel.uploadedBytes);
    drain(h);
    assert.equal(h.layer.getTelemetry().strips, 5);
    assert.deepEqual(h.gl.violations, []);
  });

  test("context loss: the restored layer resyncs with its capabilities and the replayed stream starts with POOL", (t) => {
    const h = setup(t, { layer: { pagedNative: true, verifyState: "always" } });
    feedPaged(h, pagedFixture(h));
    h.mirror.flush(h.worker);
    drain(h);
    assert.equal(h.layer.getTelemetry().paged.pools, 1);
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    assert.equal(h.worker.last("relaySuspend").type, "relaySuspend");
    h.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    const resync = h.worker.last("relayResync");
    assert.deepEqual([resync.capabilities.pagedNative, resync.capabilities.maxArrayTextureLayers], [true, 2048],
      "the re-probed limits travel with the resync");
    // The worker's ledger was cleared: its next manifest leads with POOL again.
    const fresh = relayMirror(h.init.capabilities, resync.epoch), f = pagedFixture(h);
    const manifest = f.manifest();
    assert.equal(new DataView(manifest.buffer).getUint32(32, true), V4.POOL);
    feedPaged(h, f, fresh, { manifest });
    fresh.flush(h.worker);
    drain(h);
    const tel = h.layer.getTelemetry();
    assert.deepEqual([tel.paged.pools, tel.paged.divergences, tel.drawCalls, tel.stateHygiene.leaks], [1, 0, 1, 0]);
    assert.equal(tel.paged.pool.used, 20);
    assert.deepEqual(h.gl.violations, []);
    h.layer.onRemove(h.map, h.gl);
    assert.deepEqual(h.gl.live(h.firstId), {});
  });

  for (const [name, error] of [["OUT_OF_MEMORY", 0x505], ["INVALID_VALUE", 0x501], ["INVALID_OPERATION", 0x502]]) {
    test(`a ${name} pool allocation on the shared context resynchronises, leaks nothing and recovers (#269)`, (t) => {
      const h = setup(t, { layer: { pagedNative: true, verifyState: "always" } });
      const baseline = h.gl.live(h.firstId);
      const errors = [];
      h.layer.on("error", (e) => errors.push(e));
      h.gl.pendingError = 0x502; // MapLibre's own earlier error is not charged to the layer
      h.gl.allocFault = { error };
      feedPaged(h, pagedFixture(h));
      h.mirror.flush(h.worker);
      drain(h);
      assert.equal(h.layer.getTelemetry().paged?.pools ?? 0, 0, "no pool was published");
      assert.ok(errors.length >= 1, "the refusal is reported");
      assert.ok(h.worker.last("relayResync"), "the failed manifest resynchronises");
      assert.deepEqual(h.gl.live(h.firstId), baseline, "the partial pool and page table were deleted");
      assert.equal(h.gl.getError(), 0, "the shared context's error flag is left clean");
      h.gl.allocFault = null;
      const resync = h.worker.last("relayResync");
      const fresh = relayMirror(h.init.capabilities, resync.epoch), f = pagedFixture(h);
      feedPaged(h, f, fresh, { manifest: f.manifest() });
      fresh.flush(h.worker);
      drain(h);
      const tel = h.layer.getTelemetry();
      assert.deepEqual([tel.paged.pools, tel.paged.pool.used, tel.paged.divergences], [1, 20, 0], "a fitting stream recovers");
      assert.deepEqual(h.gl.violations, []);
      h.layer.onRemove(h.map, h.gl);
      assert.deepEqual(h.gl.live(h.firstId), {});
    });
  }

  test("context loss mid-pool-allocation (MapLibre v4 in-place) is not an allocation failure, and the restore resyncs (#269)", (t) => {
    const h = setup(t, { layer: { pagedNative: true, verifyState: "always" } });
    h.gl.allocFault = { lose: true };
    feedPaged(h, pagedFixture(h));
    h.mirror.flush(h.worker);
    drain(h);
    assert.equal(h.gl.isContextLost(), true);
    assert.equal(h.layer.getTelemetry().paged?.pools ?? 0, 0);
    h.gl.allocFault = null;
    h.map.fire("webglcontextlost");
    h.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    const resync = h.worker.last("relayResync");
    assert.ok(resync.epoch > h.init.epoch);
    const fresh = relayMirror(h.init.capabilities, resync.epoch), f = pagedFixture(h);
    feedPaged(h, f, fresh, { manifest: f.manifest() });
    fresh.flush(h.worker);
    drain(h);
    assert.equal(h.layer.getTelemetry().paged.pool.used, 20);
    assert.deepEqual(h.gl.violations, []);
  });

  test("a restore with reduced limits resyncs the lower capabilities, and one below the pool probe fails cleanly (#269)", (t) => {
    const h = setup(t, { layer: { pagedNative: true, verifyState: "always" } });
    feedPaged(h, pagedFixture(h));
    h.mirror.flush(h.worker);
    drain(h);
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    h.gl.restoreContext();
    h.gl.maxArrayTextureLayers = 256;
    h.map.fire("webglcontextrestored");
    const resync = h.worker.last("relayResync");
    assert.equal(resync.capabilities.maxArrayTextureLayers, 256, "the restored limits travel with the resync");
    assert.deepEqual(h.gl.violations, []);
    // A second loss that comes back below what the pool probe needs: failed, no resync, no GL leak.
    const posted = h.worker.posted.length;
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    h.gl.restoreContext();
    h.gl.maxArrayTextureLayers = 1;
    h.map.fire("webglcontextrestored");
    assert.equal(h.layer.getTelemetry().state, "failed");
    assert.ok(!h.worker.posted.slice(posted).some((m) => m.type === "relayResync"));
    assert.deepEqual(h.gl.violations, []);
  });

  test("a manifest the renderer cannot execute resynchronises: nothing paged survives, the worker restarts empty", (t) => {
    const h = setup(t, { layer: { pagedNative: true } });
    const f = pagedFixture(h);
    feedPaged(h, f);
    // A MAP outside its window (the stream is corrupt): the install fails after the pool exists.
    h.mirror.manifest(f.update([[V4.MAP, 0, 99, 99, 3]]));
    h.mirror.flush(h.worker);
    const errors = [];
    h.layer.on("error", (e) => errors.push(e.message));
    drain(h);
    assert.match(errors[0], /outside its window/);
    assert.equal(h.worker.last("relayResync").resubmit, true);
    const tel = h.layer.getTelemetry();
    assert.equal(tel.gpuBytes, 1024 + 4096, "the pool, the page table and the mesh are gone");
    assert.equal(tel.paged.pool, null);
    assert.deepEqual(h.gl.live(h.firstId), { Buffer: 1, Program: 3, Texture: 1 });
  });

  test("60° pitch requests fine foreground pages and coarser horizon pages", { skip: !wasmPath }, async (t) => {
    // 2048² metre-grid EPSG:3857 COG, 128² tiles, constant value 123 at each overview.
    const h = await realRelay(t, "pitched", { tiff: pitchedCog(), center: [1024, 820],
      zoom: Math.log2(WORLD / (512 * 1.75)), pitch: 60, size: 256 });
    const tel = await h.settle();
    const msg = h.bridge.posted.find(m => m.type === "nativeTiles3857");
    assert.deepEqual(msg.projection.matrix, Array.from(h.cam.matrix));
    assert.deepEqual([msg.projection.width, msg.projection.height], [256, 256]);
    const { pool, paged } = h.layer._renderer;
    assert.equal(paged.lodBias, Math.fround(Math.log2(1.15)), "renderer receives the planner's bias over the wire");
    // Independent screen projection of two points along the central ground transect.
    const sample = (x, y) => {
      const c = transform4(h.cam.matrix, ...toMercatorUnits(x, y));
      assert.ok(Math.abs(c[0] / c[3]) < 1 && Math.abs(c[1] / c[3]) < 1, "inside the viewport");
      return paged.levels.filter(l => pool.locate(l.ifd,
        Math.floor(x * l.dims[0] / 2048), Math.floor((2048 - y) * l.dims[1] / 2048))).map(l => l.ifd);
    };
    const near = sample(1024, 565), far = sample(1024, 1630);
    assert.ok(near.includes(0), `foreground levels ${near}`);
    assert.ok(!far.includes(0) && far.some(l => l > 0), `horizon levels ${far}`);
    assert.equal(tel.stateHygiene.leaks, 0);
    assert.equal(tel.drawCalls, 1);
    t.diagnostic(`60° pitched COG, foreground IFDs [${near}], horizon IFDs [${far}]`);
  });

  test("end to end: the relay worker's engine streams seam_3857.tif as Manifest v4 into the layer's pool",
    { skip: wasmPath ? false : "build rg_wasm.wasm (scripts/build-pages.sh) to run the WASM relay test" }, async (t) => {
      const { layer, gl, map, first, bridge, emitted, settle, probeAt } = await realRelay(t, "paged");
      const tel = await settle();
      assert.equal(bridge.posted[0].pagedNative, true);
      assert.ok(tel.paged.manifests >= 1 && tel.paged.pools >= 1, JSON.stringify(tel.paged));
      assert.equal(tel.paged.divergences, 0, "host and ledger never diverged");
      // 32-texel tiles: the ledger picks 128-texel pages, one per level of the 64 x 64 raster.
      assert.equal(tel.paged.pool.pageSize, 128);
      assert.deepEqual([tel.residentPages, tel.mappedPages, tel.drawCalls, tel.scenesDrawn], [tel.paged.pool.used, tel.paged.pool.used, 1, 1]);
      assert.equal(tel.stateHygiene.leaks, 0);
      assert.deepEqual(gl.violations, []);
      // The ledger's bytes equal the layer's GL ledger, to the byte.
      const proof = emitted.findLast((m) => m.type === "done").proof;
      assert.equal(proof.pagedLedger.gpuBytes, tel.gpuBytes, "Rust's residency ledger and the host's GpuLedger agree");
      assert.equal(proof.pagedLedger.streaming, 0);
      // The pool holds the source: sample (x, y) = 1 + x + 2y, nodata at (31, 31).
      const pool = layer._renderer.pool;
      for (const [x, y] of [[0, 0], [31, 30], [32, 31], [63, 63], [17, 44]]) {
        const at = pool.locate(0, x, y);
        assert.equal(pool.tex.image[(at[2] * pool.tex.h + at[1]) * pool.tex.w + at[0]], encodeR32ui(1 + x + 2 * y), `texel ${x},${y}`);
      }
      const hole = pool.locate(0, 31, 31);
      assert.equal(pool.tex.image[(hole[2] * pool.tex.h + hole[1]) * pool.tex.w + hole[0]], 0, "nodata is the zero word");
      // The value under the cursor is read back from the pool and equals the engine's readout.
      const out = await layer.inspect(probeAt);
      assert.ok(out && out.valid, JSON.stringify(out));
      assert.equal(out.source, "gpu");
      assert.equal(out.value, out.exact.value, `drawn texel == engine readout ${JSON.stringify(out)}`);
      layer.onRemove(map, gl);
      assert.deepEqual(gl.live(first), {});
    });
});

// Runs in the page. A 16 x 16 fine level over an 8 x 8 overview fills a 64 x 64 framebuffer (4 px
// per fine texel) at z20 over (0, 0), cleared to opaque blue first. Both levels are resident: the
// issue #60 failure is the overview blending under a translucent fine level.
async function pagedOpacityOracle(layerUrl, harnessUrl, pagedUrl) {
  const { RastergeistLayer } = await import(layerUrl);
  const { FakeMap, FakeWorker, encodeR32ui, maplibreMatrix, relayMirror, stripDesc } = await import(harnessUrl);
  const { PagedFixture } = await import(pagedUrl);
  const W = 64, H = 64, WORLD = 2 * Math.PI * 6378137;
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false,
    preserveDrawingBuffer: true, depth: true, stencil: true });
  const texel = 4 * WORLD / (512 * 2 ** 20), T = 16 * texel;
  const matrix = maplibreMatrix({ lng: 0, lat: 0, zoom: 20, width: W, height: H }).matrix;
  const gray = Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : i >> 2));
  const flat = Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : 128));
  const fineValue = (x, y) => (x === 2 && y === 2 ? null : x < 8 ? 100.5 : 200.5), rootValue = () => 40.5;
  function start({ opacity, hillshade = false, pagedNative, lut = gray, range = [0, 255], discrete = false }) {
    const map = new FakeMap({ zoom: 20 });
    let worker;
    const layer = new RastergeistLayer({ url: "https://oracle.test/a.tif", range, opacity, hillshade, filter: "nearest",
      uploadBudget: { bytes: Infinity, ms: Infinity }, pagedNative,
      workerFactory: (u) => (worker = new FakeWorker(u)), verifyState: "always" });
    layer.onAdd(map, gl);
    worker.emit({ type: "ready", renderer: "relay" });
    const init = worker.posted[0], mirror = relayMirror(init.capabilities, init.epoch);
    mirror.layer("oracle", "b0", false);
    mirror.style(range[0], range[1], false, lut, discrete);
    return { map, layer, worker, mirror, init };
  }
  function finish({ map, layer, worker, mirror }, clear = [0, 0, 1, 1]) {
    mirror.flush(worker);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.clearColor(...clear);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    layer.render(gl, matrix);
    const pixels = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    const tel = layer.getTelemetry();
    if (tel.lastError) throw Error(tel.lastError);
    layer.onRemove(map, gl);
    const at = (x, y) => Array.from(pixels.subarray(4 * ((H - 1 - y) * W + x), 4 * ((H - 1 - y) * W + x) + 4));
    return { at, pixels, draws: tel.drawCalls, scenes: tel.scenesDrawn, leaks: tel.stateHygiene.leaks, checks: tel.stateHygiene.checks,
      paged: tel.paged, initPaged: tel.paged !== null, error: gl.getError() };
  }
  // The paged layer: `fineRows` rows of the fine level have arrived, over the complete overview.
  function paged({ opacity, fineRows = 16, hillshade = false, fine = fineValue, lut, range, discrete, clear }) {
    const s = start({ opacity, hillshade, pagedNative: true, lut, range, discrete });
    const f = new PagedFixture({ levels: [{ ifd: 0, dims: [16, 16], tile: [16, 16], value: fine },
      { ifd: 1, dims: [8, 8], tile: [8, 8], value: rootValue }], pageLog2: 3, atlasLog2: 1, origin: [-T / 2, T / 2], res: texel });
    s.mirror.manifest(f.manifest());
    s.mirror.upload(...f.strip(1, 0, 0));
    if (fineRows) s.mirror.upload(...f.strip(0, 0, 0, 0, fineRows));
    return { ...finish(s, clear), fixture: f };
  }
  // Every pixel against 0.5 F + 0.5 B, F being what the paged fragment must resolve.
  function compare(shot, opacity, fineRows) {
    let bad = 0, worst = 0, overview = 0, first = null;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const want = shot.fixture.resolve([(x + 0.5) / 4, (y + 0.5) / 4], { bilinear: false });
        const f = want.state === "value" ? Math.trunc(want.value) : null;
        if (f !== null && want.level === 1) overview++;
        const expect = f === null ? [0, 0, 255, 255] : [f * opacity, f * opacity, f * opacity + 255 * (1 - opacity), 255];
        const got = shot.at(x, y), diff = Math.max(...expect.map((v, i) => Math.abs(got[i] - v)));
        worst = Math.max(worst, diff);
        if (diff > 1) { bad++; first ??= { x, y, got, expect }; }
      }
    }
    return { bad, worst, overview, first, fineRows };
  }
  const out = {};
  const half = paged({ opacity: 0.5 }), full = paged({ opacity: 1 }), partial = paged({ opacity: 0.5, fineRows: 12 });
  const rootOnly = paged({ opacity: 0.5, fineRows: 0 });
  out.opacity = { half: compare(half, 0.5, 16), full: compare(full, 1, 16), partial: compare(partial, 0.5, 12),
    rootOnly: compare(rootOnly, 0.5, 0),
    half100: half.at(6, 6), half200: half.at(42, 6), nodata: half.at(10, 10), unarrived: partial.at(6, 54), root: rootOnly.at(6, 6),
    draws: [half.draws, full.draws, partial.draws, rootOnly.draws], scenes: [half.scenes, partial.scenes],
    leaks: half.leaks + full.leaks + partial.leaks + rootOnly.leaks, checks: half.checks + partial.checks,
    initPaged: half.initPaged, divergences: half.paged.divergences + partial.paged.divergences,
    error: half.error || full.error || partial.error || rootOnly.error };
  // The layer's own premultiplied output, over a transparent framebuffer: its alpha is the
  // opacity wherever anything is drawn (never 0.75), and 0 in an arrived nodata hole.
  const bare = paged({ opacity: 0.5, fineRows: 12, clear: [0, 0, 0, 0] });
  out.alpha = { nodata: bare.at(10, 10), fine: bare.at(42, 6), unarrived: bare.at(6, 54), leaks: bare.leaks, error: bare.error,
    alphas: [...new Set(bare.pixels.filter((_, i) => i % 4 === 3))].sort((a, b) => a - b) };
  // Elevation rises east and north. Cardinal lights expose either Horn component
  // being clamped (or dropped) independently at a horizontal or vertical seam.
  const slope = { fine: (x, y) => ((x+.5) - .75*(y+.5)) * texel, lut: flat, range: [-1000, 1000] };
  const shade = (azimuth, discrete = false) => paged({ opacity: 1, ...slope, discrete,
    hillshade: { enabled: true, azimuth, altitude: 45, strength: 1, exaggeration: 1 } });
  const shots = [270, 90, 180, 0].map(azimuth => shade(azimuth));
  const [west, east, south, north] = shots;
  let seamDiff = 0;
  for (let i = 8; i < 56; i++) for (const shot of shots) {
    const interior = shot.at(12, 12)[0];
    for (let j = 28; j < 36; j++) {
      seamDiff = Math.max(seamDiff, Math.abs(shot.at(i,j)[0] - interior), Math.abs(shot.at(j,i)[0] - interior));
    }
  }
  out.hillshade = { seamDiff, west: west.at(30, 30), east: east.at(30, 30),
    south: south.at(30, 30), north: north.at(30, 30), off: paged({ opacity: 1, ...slope }).at(30, 30),
    discreteWest: shade(270, true).at(30, 30), leaks: shots.reduce((n, shot) => n + shot.leaks, 0),
    error: shots.find(shot => shot.error)?.error ?? 0 };
  return out;
}

test("SwiftShader #60 oracle: a paged layer at opacity 0.5 is exactly 0.5 F + 0.5 B, with no overview double blend",
  { timeout: 90000 }, async (t) => {
    const shells = process.platform === "darwin" ? await Array.fromAsync(glob(join(homedir(),
      "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))) : [];
    const chrome = process.env.CHROME_BIN ?? [...shells.sort().reverse(), "/usr/bin/google-chrome", "/usr/bin/chromium",
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
    if (!chrome) return t.skip("Set CHROME_BIN to run the WebGL2 pixel oracle");
    const release = await acquireChromeLock();
    const dir = await mkdtemp(join(tmpdir(), "rg-maplibre-paged-"));
    let browser, closed;
    t.after(async () => {
      browser?.kill();
      await closed;
      await rm(dir, { recursive: true, force: true, maxRetries: 4 });
      await release();
    });
    const urls = ["../maplibre/rastergeist-layer.js", "./maplibre_harness.mjs", "./paged_harness.mjs"]
      .map((path) => JSON.stringify(new URL(path, import.meta.url).href));
    const page = join(dir, "oracle.html");
    await writeFile(page, `<script type="module">
      try {
        const result = await (${pagedOpacityOracle.toString()})(${urls.join(", ")});
        console.log("RG_MAPLIBRE_PAGED " + JSON.stringify(result));
      } catch (err) {
        console.log("RG_MAPLIBRE_PAGED " + JSON.stringify({ error: String(err.stack ?? err) }));
      }
    </script>`);
    const processFlags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
    browser = spawn(chrome, ["--headless", "--no-sandbox", ...processFlags, "--disable-gpu-compositing", "--use-gl=angle",
      "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files", "--enable-logging=stderr",
      "--disable-background-networking", "--disable-dev-shm-usage", "--user-data-dir=" + join(dir, "profile"),
      new URL(`file://${page}`).href], { stdio: ["ignore", "ignore", "pipe"] });
    closed = new Promise((resolve) => browser.once("close", resolve));
    let result;
    for await (const line of createInterface({ input: browser.stderr })) {
      const match = line.match(/RG_MAPLIBRE_PAGED (\{.*\})", source:/);
      if (match) { result = JSON.parse(match[1]); break; }
    }
    assert.ok(result, "Chrome exited before reporting the paged pixel oracle");
    assert.ok(!result.error, result.error);
    const near = (actual, expected, tol = 1) => expected.every((v, i) => Math.abs(actual[i] - v) <= tol);
    const o = result.opacity;
    t.diagnostic("paged opacity " + JSON.stringify(o) + " hillshade " + JSON.stringify(result.hillshade));
    assert.equal(o.error, 0, "no GL error");
    assert.equal(o.initPaged, true, "the layer ran the paged path on real WebGL2");
    assert.equal(o.leaks, 0, "zero GLStateGuard leaks under verifyState: always (array bindings and unit 2 included)");
    assert.ok(o.checks >= 2);
    assert.equal(o.divergences, 0);
    assert.deepEqual(o.draws, [1, 1, 1, 1], "one draw per frame");
    assert.deepEqual(o.scenes, [1, 1]);
    // Every pixel is 0.5 F + 0.5 B within one LSB: F is the fine texel wherever it has arrived.
    for (const [name, c] of Object.entries({ half: o.half, full: o.full, partial: o.partial, rootOnly: o.rootOnly })) {
      assert.equal(c.bad, 0, `${name}: ${JSON.stringify(c.first)} (worst ${c.worst})`);
    }
    assert.equal(o.half.overview, 0, "with the fine level resident, no pixel takes its colour from the overview");
    assert.equal(o.partial.overview, 4 * 16 * 16, "unarrived fine rows show the overview, blended once");
    assert.ok(near(o.half100, [50, 50, 178, 255]) && near(o.half200, [100, 100, 228, 255]), `0.5 F + 0.5 B: ${o.half100} ${o.half200}`);
    assert.deepEqual(o.nodata, [0, 0, 255, 255], "fine nodata is transparent: the overview does not show through it");
    assert.ok(near(o.unarrived, [20, 20, 148, 255]), `an unarrived row is the overview blended once: ${o.unarrived}`);
    assert.ok(near(o.root, [20, 20, 148, 255]));
    // The per-tile path draws the overview and then the fine tile: 0.5 F + 0.25 U + 0.25 B (issue #60).
    const a = result.alpha;
    t.diagnostic("paged alpha " + JSON.stringify(a));
    assert.deepEqual([a.error, a.leaks], [0, 0]);
    assert.deepEqual(a.nodata, [0, 0, 0, 0], "arrived fine nodata writes nothing: alpha 0");
    assert.ok(near(a.fine, [100, 100, 100, 128]), `arrived fine texel, premultiplied at alpha 128: ${a.fine}`);
    assert.ok(near(a.unarrived, [20, 20, 20, 128]), `overview under unarrived rows at alpha 128, not 191: ${a.unarrived}`);
    assert.ok(a.alphas.every(v => v === 0 || Math.abs(v - 128) <= 1), `every pixel's alpha is 0 or the opacity: ${a.alphas}`);
    const h = result.hillshade;
    assert.equal(h.error, 0);
    assert.equal(h.leaks, 0);
    assert.equal(h.seamDiff, 0, "paged Horn relief is uniform across every internal page seam");
    assert.ok(near(h.off, [128, 128, 128, 255]), `hillshade off: ${h.off}`);
    // Unit normal (-1,-.75,1) / hypot(1,.75,1), normalized by the
    // 45-degree light's vertical component, times the flat grey of 128.
    const norm = Math.hypot(1, .75, 1);
    for (const [shot, dot] of [[h.west, 2], [h.east, 0], [h.south, 1.75], [h.north, .25]]) {
      assert.ok(Math.abs(shot[0] - 128*dot/norm) <= 1, `Horn illumination ${shot}, expected ${128*dot/norm}`);
    }
    assert.ok(near(h.discreteWest, [128, 128, 128, 255]), "categorical rasters are never hillshaded");
  });

async function privateClaimOracle(urls) {
  const { RastergeistLayer } = await import(urls[0]);
  const { FakeMap, FakeWorker, maplibreMatrix, relayMirror } = await import(urls[1]);
  const { mosaicStack } = await import(urls[2]);
  const W = 32, bg = [20, 60, 200];
  const world = 2 * Math.PI * 6378137, res = world / (512 * 2**20);
  const lut = Uint8Array.from({length:1024},(_,i) => i%4 === 3 ? 255 : (i>>2)*32);
  const runs = [];
  for (const rgba of [false, true]) {
    for (const opacity of [0.5, 1.0]) {
      const canvas = Object.assign(document.createElement("canvas"), {width:W,height:W});
      const gl = canvas.getContext("webgl2", {antialias:false, stencil:true, depth:true, preserveDrawingBuffer:true});
      const map = new FakeMap({zoom:20});
      let worker;
      const layer = new RastergeistLayer({
        scenes:["https://oracle.test/bottom","https://oracle.test/middle","https://oracle.test/upper","https://oracle.test/top"],
        opacity, range:[0,255], filter:"nearest", uploadBudget:{bytes:Infinity,ms:Infinity},
        workerFactory:u => (worker = new FakeWorker(u)), verifyState:"always",
      });
      layer.onAdd(map,gl);
      worker.emit({type:"ready",renderer:"relay"});
      const init = worker.posted[0], mirror = relayMirror(init.capabilities,init.epoch);
      const matrix = maplibreMatrix({lng:0,lat:0,zoom:20,width:W,height:W}).matrix;
      const stack = mosaicStack(4,{res,origin:[-16*res,16*res],rgba});
      mirror.layer("mosaic", rgba ? "rgb" : "b0", rgba);
      mirror.style(0,255,false,lut,true);
      mirror.manifest(stack.manifest);
      for (const strip of stack.strips) mirror.upload(...strip);
      mirror.flush(worker);
      gl.viewport(0,0,W,W);
      gl.clearColor(bg[0]/255, bg[1]/255, bg[2]/255, 1);
      gl.clearStencil(73);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
      gl.stencilFuncSeparate(gl.FRONT,gl.NEVER,17,15);
      gl.stencilFuncSeparate(gl.BACK,gl.GREATER,27,19);
      gl.stencilMaskSeparate(gl.FRONT,39);
      gl.stencilMaskSeparate(gl.BACK,91);
      gl.stencilOpSeparate(gl.FRONT, gl.INVERT,gl.REPLACE,gl.KEEP);
      gl.stencilOpSeparate(gl.BACK, gl.ZERO,gl.KEEP,gl.DECR);
      // Count actual writes to the map's depth/stencil attachments, including clears.
      let foreignMutations = 0, composites = 0;
      for (const method of ["clear","drawElementsInstanced","drawArrays"]) {
        const original = gl[method].bind(gl);
        gl[method] = (...args) => {
          if (!gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING)) {
            if (method === "clear" ? args[0] & (gl.DEPTH_BUFFER_BIT|gl.STENCIL_BUFFER_BIT) :
              gl.isEnabled(gl.STENCIL_TEST) || gl.getParameter(gl.DEPTH_WRITEMASK)) foreignMutations++;
            if (method === "drawArrays") composites++;
          }
          return original(...args);
        };
      }
      layer.render(gl,matrix);
      const telemetry = layer.getTelemetry(), px = new Uint8Array(4*W*W);
      gl.readPixels(0,0,W,W,gl.RGBA,gl.UNSIGNED_BYTE,px);
      let wrongPixels = 0;
      for (let i=0; i<W*W; i++) {
        const x=i%W, y=W-1-Math.floor(i/W);
        const fg = x ? 32*(1+(x+y)%4) : null;
        for (let c=0; c<3; c++) {
          const expected = fg === null ? bg[c] : Math.round(opacity * fg + (1 - opacity) * bg[c]);
          if (Math.abs(px[4*i+c] - expected) > 1) wrongPixels++;
        }
        if (px[4*i+3] !== 255) wrongPixels++;
      }
      layer.onRemove(map,gl);
      runs.push({rgba,opacity,wrongPixels,foreignMutations,composites,draws:telemetry.drawCalls,
        claimTarget:telemetry.claimTarget,leaks:telemetry.stateHygiene.leaks,error:gl.getError(),lastError:telemetry.lastError});
    }
  }
  return { runs };
}

test("SwiftShader MapLibre mosaic uses a private stencil and composites scalar+RGBA over colored bg at opacity 0.5 and 1.0", async t => {
  const {sandbox,runInChrome} = await import("./swiftshader.mjs");
  const box = await sandbox(t);
  assert.ok(box);
  const urls = ["../maplibre/rastergeist-layer.js","./maplibre_harness.mjs","./paged_harness.mjs"].map(p => new URL(p,import.meta.url).href);
  const page = join(box.dir,"private.html");
  await writeFile(page,`<script type="module">
    try { console.log("RG_PRIVATE " + JSON.stringify(await (${privateClaimOracle})(${JSON.stringify(urls)}))); }
    catch(e) { console.log("RG_PRIVATE " + JSON.stringify({error:String(e.stack ?? e)})); }
  </script>`);
  const result = await runInChrome(t,box.chrome,box.dir,page,"RG_PRIVATE");
  assert.ok(result);
  assert.ok(!result.error, result.error);
  for (const run of result.runs) {
    t.diagnostic(JSON.stringify(run));
    assert.equal(run.error, 0);
    assert.deepEqual([run.wrongPixels,run.foreignMutations,run.composites,run.draws,run.claimTarget,run.leaks],
      [0,0,1,4,"private",0]);
  }
});

// Drive actual WASM-generated manifests/strips through SharedTileRenderer under
// the same save/prepare/restore boundary as a custom layer.
async function rawMapOracle(root) {
  const mod=p=>import(new URL(p,root));
  const {NativeSession}=await mod("./raw_expr_harness.mjs");
  const {buildRegisteredTiff128}=await mod("./registered_tiff.mjs");
  const {SharedTileRenderer,GLStateGuard}=await mod("../maplibre/internals.js");
  const {NativeRenderer,GpuLedger}=await mod("../host/gl_native.js");
  const {program,PAN_COPY_VS}=await mod("../host/gl/programs.js");
  const {instance,module}=await WebAssembly.instantiate(await(await fetch(new URL("../../dist/wasm/rg_wasm.wasm",root))).arrayBuffer());
  const {RastergeistLayer}=await mod("../maplibre/rastergeist-layer.js");
  const wasm=instance.exports;
  const canvas=Object.assign(document.createElement("canvas"),{width:128,height:128});
  const gl=canvas.getContext("webgl2",{antialias:false,stencil:true,preserveDrawingBuffer:true});
  const guard=new GLStateGuard(gl);
  const caps=guard.run(()=>NativeRenderer.capabilities(gl),{full:true,verify:true});
  if(!caps.gpuExpr) throw Error("raw probe failed");
  const foreign=gl.createBuffer(), texture=gl.createTexture();
  const align=gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT);
  gl.bindBuffer(gl.UNIFORM_BUFFER,foreign);
  gl.bufferData(gl.UNIFORM_BUFFER,2*align,gl.STATIC_DRAW);
  const point=Math.min(gl.getParameter(gl.MAX_UNIFORM_BUFFER_BINDINGS)-2,22);
  gl.bindBufferRange(gl.UNIFORM_BUFFER,point,foreign,align,align);
  gl.bindBuffer(gl.UNIFORM_BUFFER,null);
  gl.activeTexture(gl.TEXTURE3);
  gl.bindTexture(gl.TEXTURE_2D_ARRAY,texture);
  guard.save();
  gl.bindBufferBase(gl.UNIFORM_BUFFER,point,null);
  gl.bindTexture(gl.TEXTURE_2D_ARRAY,null);
  const caught=GLStateGuard.diff(gl,guard.saved);
  guard.restore(true);
  const files=Array.from({length:6},(_,i)=>buildRegisteredTiff128((x,y)=>{
    if(i===5 && (x+y)%5===0) return 0;
    return 1+((x+2*y+19*i)%180);
  },"u16"));
  const mat=new Float64Array(16);
  mat[0]=mat[5]=1/64;mat[10]=mat[15]=1;
  const frame={u64:mat,u32:Float32Array.from(mat),center:[64,64],x0:0,x1:128,opacity:1,
    hillshade:{enabled:false,strength:0,exaggeration:1},light:[0,0,1],showMesh:false,maxCopies:0};
  const out={caught,rgb:[],maxWrites:0,ndvi:0,channels:[],inspect:0,specialized:0};
  async function render(raw,formula,slots,options) {
    const stacked=Boolean(options.counts);
    const session=new NativeSession(wasm,files,raw), ledger=new GpuLedger();
    const r=guard.run(()=>new SharedTileRenderer(gl,caps,ledger),{full:true,verify:true});
    const wrap=(fn,uploads=false)=>guard.run(()=>{
      if(uploads) guard.prepareUploads();
      return fn();
    },{full:true,verify:true});
    // Each relay operation is independently guarded. No guard spans a fetch.
    const cursor=Object.create(RastergeistLayer.prototype);
    cursor._cursorModule=module;
    const sink={
      layer:(...a)=>wrap(()=>r.layer(...a)),setScenes:(...a)=>wrap(()=>r.setScenes(...a)),
      manifest:b=>wrap(()=>r.manifest(b),true),upload:(...a)=>wrap(()=>r.upload(...a),true),
      set evalLane(fn){r.evalLane=raw?(samples,scene)=>cursor._cursorLane(samples,scene.rawLayer):fn;},
    };
    try {
      const lut=Uint8Array.from({length:1024},(_,i)=>i%4===3?255:i>>2);
      wrap(()=>r.style(-1,1,false,lut),true);
      await session.run(formula,slots,sink,options);
      if(Boolean(r.gpuLayer)!==raw) throw Error("Unexpected mosaic negotiation "+raw);
      const pixels=new Uint8Array(128*128*4);
      const stats=wrap(()=>{
        guard.prepareDraw();
        gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
        const s=r.drawLayer(frame);
        gl.readPixels(0,0,128,128,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
        return s;
      });
      if(stats.scenesDrawn!==(stacked?2:1)) throw Error("scene count "+stats.scenesDrawn);
      if(raw) {
        r.rawPass.cache.ext ??= {COMPLETION_STATUS_KHR:gl.LINK_STATUS};
        const tier1=r.rawPass.tiers.get(r.rawPass.signature);
        let ready=false;
        for(let i=0;i<300;i++) {
          ready=wrap(()=>r.rawPass.pass()!==tier1);
          if(ready) break;
          await new Promise(resolve=>setTimeout(resolve,5));
        }
        if(!ready) throw Error("MapLibre specialization did not complete");
        wrap(()=>{
          guard.prepareDraw();
          gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
          r.drawLayer(frame);
          const specialized=new Uint8Array(pixels.length);
          gl.readPixels(0,0,128,128,gl.RGBA,gl.UNSIGNED_BYTE,specialized);
          if(!pixels.every((v,i)=>v===specialized[i])) throw Error("MapLibre tier mismatch");
        });
        out.specialized++;
      }
      if(raw && stacked) {
        // Stencil is incremented on each passing fragment. Paint magenta
        // wherever its final value differs from one (the lower scene is dense).
        wrap(()=>{
          const p=program(gl,`#version 300 es
precision highp float;out vec4 color;void main(){color=vec4(1,0,1,1);}`,PAN_COPY_VS);
          try {
            gl.bindFramebuffer(gl.FRAMEBUFFER,r.claim.fbo);
            gl.enable(gl.STENCIL_TEST);
            gl.stencilFunc(gl.NOTEQUAL,1,255);
            gl.stencilOp(gl.KEEP,gl.KEEP,gl.KEEP);
            gl.disable(gl.BLEND);
            gl.useProgram(p.p);
            gl.drawArrays(gl.TRIANGLES,0,3);
            const check=new Uint8Array(pixels.length);
            gl.readPixels(0,0,128,128,gl.RGBA,gl.UNSIGNED_BYTE,check);
            for(let i=0;i<check.length;i+=4) if(check[i]===255 && check[i+1]===0 && check[i+2]===255) throw Error("invalid stencil count");
            out.maxWrites=1;
          } finally {gl.deleteProgram(p.p);}
        });
        for(let x=0;x<64;x++) {
          const y=x%7, hit=r.lookup(x+.5,127.5-y);
          const scene=(x+y)%5===0?0:1;
          if(hit?.scene!==scene||!hit.valid||hit.rgb.length!==3) throw Error("RGB inspection "+JSON.stringify(hit));
          const engine=session.abi.inspect(x+.5,127.5-y);
          if(!engine || !hit.rgb.every((v,i)=>v===engine.values[6+i])) throw Error("RGB VM cursor disagreement");
          if(!hit.rgba.every((v,i)=>Math.abs(v-((engine.values[9]>>>(8*i))&255))<=(options.gamma===1?0:1))) throw Error("RGB cursor stretch mismatch");
          out.inspect++;
        }
      }
      if(raw && stacked && options.gamma===1) {
        const before=session.fetches;
        // z contains zeros. Adding one proves opacity only after inspecting the
        // resident denominator. Reinstalling the original formula must reveal the lower scene.
        await session.run(["x","y","120/(z+1)"],slots,sink,options);
        out.certifiedScenes=r.pagedScenes.length;
        await session.run(formula,slots,sink,options);
        out.revealedScenes=r.pagedScenes.length;
        out.certificationFetches=session.fetches-before;
      }
      if(raw) out.channels.push(r.gpuLayer.bindings.length);
      return pixels;
    } finally {
      wrap(()=>r.dispose());session.dispose();
      if(cursor._cursor){ const a=cursor._cursor; a.x.rg_free(a.inPtr,a.inCap); a.x.rg_free(a.outPtr,a.outCap); a.x.rg_engine_free(a.handle); }
      if(ledger.bytes!==0) throw Error("renderer ledger after dispose "+ledger.bytes);
    }
  }
  const scalar="(y-x)/(y+x)";
  const scalarRef=await render(false,scalar,[0,1],{}), scalarRaw=await render(true,scalar,[0,1],{});
  for(let i=0;i<scalarRef.length;i++) if(scalarRef[i]!==scalarRaw[i]) out.ndvi++;
  for(const gamma of [1,2.2]) {
    const args=[["x","y","120/z"],[0,1,2,3,4,5],{counts:[3,3],gamma}];
    const cpu=await render(false,...args), gpu=await render(true,...args);
    let max=0, opaque=0;
    for(let i=0;i<gpu.length;i++) max=Math.max(max,Math.abs(gpu[i]-cpu[i]));
    for(let i=3;i<gpu.length;i+=4) opaque+=gpu[i]===255;
    out.rgb.push({gamma,max,opaque});
  }
  out.leaks=guard.leaks; out.checks=guard.checks; out.error=gl.getError();
  gl.deleteTexture(texture);gl.deleteBuffer(foreign);
  return out;
}

test("SwiftShader MapLibre raw NDVI and RGB mosaics, independent CPU colour and stencil oracles", async t=>{
  const {sandbox,runInChrome}=await import("./swiftshader.mjs");
  const browser=await sandbox(t);
  if(!browser) return t.skip("Chromium unavailable");
  const file=join(browser.dir,"raw-map.html");
  await writeFile(file,`<script type=module>try{console.log("RAWMAP "+JSON.stringify(await (${rawMapOracle})(${JSON.stringify(new URL("./",import.meta.url).href)})))}
    catch(e){console.log("RAWMAP "+JSON.stringify({error:e.stack}))}</script>`);
  const out=await runInChrome(t,browser.chrome,browser.dir,file,"RAWMAP");
  t.diagnostic(JSON.stringify(out));
  assert.equal(out?.error,0,out?.error);
  assert.equal(out.ndvi,0);
  assert.deepEqual(out.channels,[2,3,3]);
  assert.equal(out.maxWrites,1);
  assert.equal(out.inspect,128);
  assert.equal(out.specialized,3);
  assert.deepEqual([out.certifiedScenes,out.revealedScenes,out.certificationFetches],[1,2,0]);
  assert.equal(out.leaks,0);
  assert.ok(out.caught.includes("indexedUbo")&&out.caught.includes("arrayTextures[3]"));
  for(const {max,opaque,gamma} of out.rgb) {
    assert.ok(max <= (gamma===1?0:1));
    assert.equal(opaque,128*128);
  }
});

test("setSource accepts a calibrated mosaic and setComposite keeps its scene order", () => {
  const layer = new RastergeistLayer({id:"stack"});
  const mosaic = [{url:"https://example.test/a",id:"a"},{url:"https://example.test/b",id:"b"}];
  layer.setSource({mosaic, composite:"min"});
  assert.equal(layer.getComposite(),"min");
  layer.setComposite("median");
  assert.equal(layer.getComposite(),"median");
  layer.setComposite({op:"percentile",q:0.75});
  assert.deepEqual(layer.getComposite(),{op:"percentile",q:0.75});
  layer.setComposite({op:"best",key:"b0",maximize:false});
  assert.deepEqual(layer.getComposite(),{op:"best",key:"b0",maximize:false});
  assert.deepEqual(layer.getSource().scenes.map(s => s.id), ["a","b"]);
});

test("a single-source layer drills an explicit temporal stack at its Mercator coordinates", async t => {
  const h = setup(t);
  const samples = [];
  const pending = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one", "https://t/two"], {
    fetch: false, level: "finest", onSample: s => samples.push(s),
  });
  const req = h.worker.last("inspectSeries");
  assert.ok(Math.abs(req.x - h.cx) < 1e-6 && Math.abs(req.y - h.cy) < 1e-6);
  assert.equal(req.fetch, false);
  assert.equal(req.level, 0xfffffffe);
  assert.deepEqual(req.scenes.map(s => s.inputs[0].url), ["https://t/one", "https://t/two"]);
  const sample = {scene:1, valid:true, value:0};
  h.worker.emit({type:"seriesSample", seq:req.seq, sample});
  h.worker.emit({type:"inspectedSeries", seq:req.seq, result:{x:req.x, y:req.y, samples:[sample]}});
  assert.deepEqual((await pending).samples, samples);
  assert.equal(h.worker.posted.filter(m => m.type === "nativeMosaic3857").length, 0);
});

test("MapLibre resolves every scene against the page and drills the first RGB expression", async t => {
  const h = setup(t);
  drain(h);
  const original = globalThis.location;
  globalThis.location = { href: "https://app.example/maps/index.html" };
  t.after(() => { if (original) globalThis.location = original; else delete globalThis.location; });
  const scenes = ["./a.tif", { inputs: [{ url: "../b.tif?x=1", band: 2 }] }];
  h.layer.setSource({ scenes, rgb: ["b0 + 1", "b0", "b0"] });
  const expected = ["https://app.example/maps/a.tif", "https://app.example/b.tif?x=1"];
  const urls = msg => msg.scenes.map(s => s.inputs[0].url);
  assert.deepEqual(urls(h.worker.last("nativeMosaic3857")), expected);
  assert.equal(scenes[1].inputs[0].url, "../b.tif?x=1");
  const pending = h.layer.inspectSeries([VIEW.lng, VIEW.lat], scenes);
  const req = h.worker.last("inspectSeries");
  h.worker.emit({ type: "inspectedSeries", seq: req.seq, result: { samples: [] } });
  await pending;
  assert.deepEqual(urls(req), expected);
  assert.deepEqual(req.irBytes, compileFormula("b0 + 1", { b0: 0 }));
});

test("MapLibre seriesStarted replans an interrupted render once on completion/failure, not on warm or superseded series", async (t) => {
  const h = setup(t);
  // Establish an active plan for the initial camera.
  h.layer.render(h.gl, h.cam.matrix);
  h.layer._plan(true);
  const plans = () => h.worker.posted.filter((m) => m.type === "nativeTiles3857").length;
  assert.equal(plans(), 1);
  assert.equal(h.layer.getTelemetry().state, "streaming");

  // 1. Warm / cache-only series (no seriesStarted) must NOT replan.
  const warmP = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: false });
  const warmReq = h.worker.last("inspectSeries");
  h.worker.emit({ type: "inspectedSeries", seq: warmReq.seq, result: { samples: [] } });
  await warmP;
  assert.equal(plans(), 1, "warm series must not trigger a replan");

  // 2. Fetching series that interrupts the active render (seriesStarted) replans once on completion.
  const fetchP = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true });
  const fetchReq = h.worker.last("inspectSeries");
  h.worker.emit({ type: "seriesStarted", seq: fetchReq.seq });
  assert.equal(h.layer.getTelemetry().state, "idle", "seriesStarted clears inFlight for the interrupted render");
  h.worker.emit({ type: "inspectedSeries", seq: fetchReq.seq, result: { samples: [] } });
  await fetchP;
  assert.equal(plans(), 2, "interrupted render is replanned exactly once on series completion");

  // 3. Interrupted render also replans once when the fetching series fails.
  const errP = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true });
  const errReq = h.worker.last("inspectSeries");
  h.worker.emit({ type: "seriesStarted", seq: errReq.seq });
  h.worker.emit({ type: "seriesError", seq: errReq.seq, message: "HTTP 500" });
  await assert.rejects(errP, /HTTP 500/);
  assert.equal(plans(), 3, "interrupted render is replanned once on series error");

  // 4. If a newer render supersedes the interrupted revision before completion, do NOT replan.
  const supP = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true });
  const supReq = h.worker.last("inspectSeries");
  h.worker.emit({ type: "seriesStarted", seq: supReq.seq });
  h.layer._plan(true); // newer render supersedes the interrupted revision
  assert.equal(plans(), 4);
  h.worker.emit({ type: "inspectedSeries", seq: supReq.seq, result: { samples: [] } });
  await supP;
  assert.equal(plans(), 4, "superseded series must not trigger an extra replan");

  // 5. Concurrent back-to-back fetching series A -> B: A's rejection arriving before B's
  // seriesStarted must NOT trigger a replan that supersedes B; replan happens once after B ends.
  const aP = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true });
  const aReq = h.worker.last("inspectSeries");
  h.worker.emit({ type: "seriesStarted", seq: aReq.seq });
  const bP = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/two"], { fetch: true });
  const bReq = h.worker.last("inspectSeries");
  h.worker.emit({ type: "seriesError", seq: aReq.seq, message: "Series superseded" });
  await assert.rejects(aP, /superseded/i);
  assert.equal(plans(), 4, "A's rejection must not replan while fetching series B is still pending");
  h.worker.emit({ type: "seriesStarted", seq: bReq.seq });
  h.worker.emit({ type: "inspectedSeries", seq: bReq.seq, result: { samples: [] } });
  await bP;
  assert.equal(plans(), 5, "replan triggers once after the last concurrent fetching series finishes");

  // 6. Late seriesStarted for a missing/timed-out waiter must be ignored (no inFlight clear).
  assert.equal(h.layer.getTelemetry().state, "streaming");
  h.worker.emit({ type: "seriesStarted", seq: 99999 });
  assert.equal(h.layer.getTelemetry().state, "streaming", "orphan seriesStarted does not clear inFlight");
});

test("MapLibre null readAnalytics() triggers bounded _onRenderError/_resync recovery without leaking GL state", (t) => {
  const h = setup(t, { dirty: true, layer: { verifyState: "always" } });
  const errors = [];
  h.layer.on("error", (e) => errors.push(e));
  h.layer.render(h.gl, h.cam.matrix);
  h.layer._renderer.readAnalytics = () => null;
  const epochBefore = h.layer._epoch;

  // Deliver a stackAnalytics relay op whose readback returns null.
  h.worker.emit({
    type: "relay",
    epoch: epochBefore,
    ops: [{ op: "stackAnalytics", query: 7, request: [0, 0, 16, 16], address: 0 }],
  });
  h.layer.render(h.gl, h.cam.matrix);

  // Must not silently drop the reply; must trigger _onRenderError() -> relayResync with clean GL state.
  assert.equal(h.worker.posted.filter((m) => m.type === "stackAnalytics").length, 0);
  const resync = h.worker.last("relayResync");
  assert.ok(resync, "null readAnalytics() triggers relayResync recovery");
  assert.equal(resync.epoch, epochBefore + 1);
  assert.equal(resync.resubmit, true);
  assert.equal(errors.length, 1);
  assert.match(errors[0].message, /analytics readback/i);
  assert.equal(h.layer.getTelemetry().stateHygiene.leaks, 0);
});

for (const readd of [false, true]) {
  test(`an error listener that removes the layer${readd ? " and adds it again" : ""} during render() leaves the GL state intact`, (t) => {
    const h = setup(t, { dirty: true });
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._renderer.readAnalytics = () => null;
    h.worker.emit({ type: "relay", epoch: h.layer._epoch,
      ops: [{ op: "stackAnalytics", query: 7, request: [0, 0, 16, 16], address: 0 }] });
    const errors = [], before = h.gl.state();
    h.layer.on("error", (e) => {
      errors.push(e.message);
      assertSameState(h.gl.state(), before); // listeners already see MapLibre's state
      h.map.implementations.set("cog", h.layer);
      h.map.removeLayer("cog");
      if (readd) h.map.addLayer(h.layer, "labels");
    });
    h.layer.render(h.gl, h.cam.matrix);
    assertSameState(h.gl.state(), before);
    assert.deepEqual(errors, ["Analytics readback failed"]);
    assert.equal(h.layer.getTelemetry().stateHygiene.leaks, 0);
    assert.ok(h.worker.terminated);
    assert.equal(h.workers.length, readd ? 2 : 1);
    const { state, resyncs } = h.layer.getTelemetry();
    assert.deepEqual({ state, resyncs }, { state: readd ? "starting" : "removed", resyncs: 0 }, "no recovery of the removed layer");
    if (readd) assert.deepEqual(h.workers[1].posted.map((m) => m.type), ["init"]);
  });
}

test("MapLibre repeated composite-draw + null readAnalytics() cycles hit the bounded failure cap", (t) => {
  const h = setup(t);
  const errors = [];
  h.layer.on("error", (e) => errors.push(e));
  h.layer.render(h.gl, h.cam.matrix);
  h.layer._renderer.readAnalytics = () => null;
  // Stub apply/draw so each cycle draws composite pixels (resetting _recovery via _noteHealthy(true))
  // before hitting the next null readAnalytics().
  const origApply = h.layer._renderer.apply.bind(h.layer._renderer);
  h.layer._renderer.apply = (op) => { if (op.op !== "compositePatch") return origApply(op); };
  Object.defineProperty(h.layer._renderer, "drawsData", { get: () => true, configurable: true });
  h.layer._draw = () => false;

  for (let i = 0; i < 4; i++) {
    const epoch = h.layer._epoch;
    // Frame 1: composite pixels upload and draw -> _noteHealthy(true) clears _recovery.
    h.worker.emit({ type: "relay", epoch, ops: [{ op: "compositePatch", values: new Uint32Array(4) }] });
    h.layer.render(h.gl, h.cam.matrix);
    assert.equal(h.layer._recovery, null, `cycle ${i}: composite draw cleared _recovery`);
    // Frame 2: stackAnalytics readback returns null.
    h.worker.emit({
      type: "relay",
      epoch,
      ops: [{ op: "stackAnalytics", query: i + 1, request: [0, 0, 16, 16], address: 0 }],
    });
    h.layer.render(h.gl, h.cam.matrix);
  }
  assert.equal(h.layer._state, "failed", "4th consecutive null analytics readback terminates recovery loop");
  assert.equal(errors.at(-1)?.fatal, true);
  assert.match(errors.at(-1)?.message ?? "", /analytics readback/i);
});

test("MapLibre relayResync sends reprobed capabilities even when paging is disabled", (t) => {
  const h = setup(t);
  h.layer._pagedNative = false;
  h.layer._caps = { ...h.layer._caps, gpuBudgetBytes: 12 * 1024 * 1024, tier: "mobile", maxTextureSize: 2048 };
  h.layer._resync("context restored", true);
  const resync = h.worker.last("relayResync");
  assert.ok(resync?.capabilities, "relayResync carries capabilities even when pagedNative is false");
  assert.equal(resync.capabilities.gpuBudgetBytes, 12 * 1024 * 1024);
  assert.equal(resync.capabilities.tier, "mobile");
  assert.equal(resync.capabilities.maxTextureSize, 2048);
});

test("worker relayResync updates GPU budget, tier, and effective native byte cap before replay", async (t) => {
  const mem = new WebAssembly.Memory({ initial: 16 });
  let nextAlloc = 1024;
  const gpuBudgets = [];
  const residencyCaps = [];
  const submitSizes = [];
  let qid = 0;
  const fakeExports = new Proxy({
    memory: mem,
    rg_abi_version: () => 6,
    // Display profile masks (the Proxy below answers every other export with 0).
    rg_source_capabilities: () => 1,
    rg_target_capabilities: () => 1,
    rg_alloc: (n) => { const p = nextAlloc; nextAlloc = (nextAlloc + n + 7) & ~7; return p; },
    rg_free: () => {},
    rg_engine_new: () => 1,
    rg_engine_free: () => {},
    rg_poll: () => 0,
    rg_command: (_h, inPtr, _inLen, outPtr) => {
      const iv = new DataView(mem.buffer, inPtr);
      const ov = new DataView(mem.buffer, outPtr);
      const op = iv.getUint32(0, true);
      if (op === 2) { gpuBudgets.push(Number(iv.getBigUint64(4, true))); return 0; }
      if (op === 38) { residencyCaps.push(Number(iv.getBigUint64(4, true))); return 0; }
      if (op === 12) {
        // limits: EV.limits (tag 19) with 6 u32s
        ov.setUint32(0, 19, true); ov.setUint32(4, 24, true);
        ov.setUint32(8, 256, true); ov.setUint32(12, 16, true); ov.setUint32(16, 256, true);
        ov.setUint32(20, 16, true); ov.setUint32(24, 16, true); ov.setUint32(28, 0, true);
        return 32;
      }
      if (op === 9) {
        // resolveSource: EV.source (tag 16)
        ov.setUint32(0, 16, true); ov.setUint32(4, 4, true); ov.setUint32(8, 1, true);
        return 12;
      }
      if (op === 10) {
        // resolveOrigin: EV.origin (tag 17)
        ov.setUint32(0, 17, true); ov.setUint32(4, 4, true); ov.setUint32(8, 1, true);
        return 12;
      }
      if (op === 23) {
        // arena: EV.arena (tag 22) + 2 u64s
        ov.setUint32(0, 22, true); ov.setUint32(4, 16, true);
        ov.setBigUint64(8, 0n, true); ov.setBigUint64(16, 0n, true);
        return 24;
      }
      if (op === 27) {
        // rampLut: EV.rampLut (tag 26) + 1024 bytes
        ov.setUint32(0, 26, true); ov.setUint32(4, 1024, true);
        return 1032;
      }
      if (op === 16) {
        // submit: op(4) + bins(4) + min(4) + max(4) + paletteLen(4) + palette + flags(4) + kind(4) + pairCount(4) + pairs + bounds(32) + width(4) + height(4)
        let off = 4 + 4 + 4 + 4;
        const palLen = iv.getUint32(off, true); off += 4 + palLen;
        off += 4; // flags (no projection, no sceneValues)
        off += 4; // kind (6 = nativeCamera)
        const nPairs = iv.getUint32(off, true); off += 4 + nPairs * 8;
        off += 32; // bounds (4 * f64)
        submitSizes.push([iv.getUint32(off, true), iv.getUint32(off + 4, true)]);
        ov.setUint32(0, 1, true); ov.setUint32(4, 4, true); ov.setUint32(8, ++qid, true);
        return 12;
      }
      return 0;
    },
  }, { get: (target, prop) => (prop in target ? target[prop] : () => 0) });
  t.mock.method(globalThis, "fetch", async () => new Response(new Uint8Array(8), { headers: { "Content-Type": "application/wasm" } }));
  t.mock.method(WebAssembly, "instantiateStreaming", async () => ({ module: {}, instance: { exports: fakeExports } }));
  const emitted = [];
  const scope = { location: new URL("../host/worker.js", import.meta.url), postMessage: (m) => emitted.push(m) };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = () => 0;
  t.after(() => { delete globalThis.self; delete globalThis.requestAnimationFrame; });

  await import(new URL(`../host/worker.js?resync-caps=${Date.now()}`, import.meta.url).href);

  // 1. Init relay as desktop with 64 MiB GPU budget.
  await scope.onmessage({
    data: {
      type: "init", relay: true, epoch: 1, pagedNative: true, gpuExpr: false,
      capabilities: { maxTextureSize: 8192, gpuBudgetBytes: 64 << 20, tier: "desktop", pagedNative: true, maxArrayTextureLayers: 256 },
    },
  });
  const readyMsg = emitted.find((m) => m.type === "ready");
  assert.ok(readyMsg, `worker emitted ready: ${JSON.stringify(emitted)}`);
  assert.equal(readyMsg.gpuBudgetBytes, 64 << 20);
  assert.equal(readyMsg.tier, "desktop");

  // 2. Submit a render at 1000x800, dpr=2 (desktop plans at full pixels 1000x800).
  await scope.onmessage({
    data: {
      type: "nativeTiles3857",
      sources: ["https://tiles.test/a.tif"],
      irBytes: compileFormula("b0", { b0: 0 }),
      bounds: [0, 0, 1000, 800],
      width: 1000, height: 800, dpr: 2,
      rampKind: 0, vmin: 0, vmax: 1, resample: 0, discrete: false,
      arenaBytes: 16 << 20, bandRows: 16, mesh: false, slowMo: "off", viewportId: 1,
    },
  });
  assert.equal(residencyCaps.at(-1), 64 << 20, `initial residency cap reflects 64 MiB budget: ${JSON.stringify(emitted)}`);
  assert.deepEqual(submitSizes.at(-1), [1000, 800], "desktop tier plans at full pixels");

  // 3. Relay resync with restored mobile context and smaller 16 MiB GPU budget.
  await scope.onmessage({
    data: {
      type: "relayResync", epoch: 2, resubmit: true,
      capabilities: { maxTextureSize: 4096, gpuBudgetBytes: 16 << 20, tier: "mobile", pagedNative: true, maxArrayTextureLayers: 128 },
    },
  });
  assert.equal(residencyCaps.at(-1), 16 << 20, "resynced residency cap reflects restored 16 MiB budget");
  assert.ok(gpuBudgets.at(-1) < (16 << 20) && gpuBudgets.at(-1) > (15 << 20), "resynced native GPU budget recomputed from 16 MiB cap");
  assert.deepEqual(submitSizes.at(-1), [500, 400], "mobile tier plans at CSS pixels (width/dpr, height/dpr)");
});

// ---- Sweep #5: inspectSeries timeout tombstone and explicit plan status ----

test("MapLibre a timed-out fetching inspectSeries leaves a tombstone: its late seriesStarted restarts the tile stream", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const h = setup(t);
  h.layer.render(h.gl, h.cam.matrix);
  h.layer._plan(true);
  const plans = () => h.worker.of("nativeTiles3857").length;
  h.worker.emit({ type: "nativeView", viewportId: h.worker.last("nativeTiles3857").viewportId, rowStreaming: true });
  assert.equal(plans(), 1);
  assert.equal(h.layer.getTelemetry().state, "streaming");

  // The worker is busy: the series times out before it has even started.
  const pending = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 50 });
  const req = h.worker.last("inspectSeries");
  t.mock.timers.tick(50);
  await assert.rejects(pending, /did not complete/);
  assert.equal(h.worker.last("cancelSeries").seq, req.seq);
  assert.equal(plans(), 1, "nothing interrupted the render as far as the layer knows");
  assert.deepEqual(h.layer._waiters.get(req.seq), { tombstone: true, viewportId: h.layer._viewportId, sourceRev: h.layer._sourceRev });

  // Then the worker gets to it: the series supersedes the render, and is cancelled at once.
  h.worker.emit({ type: "seriesStarted", seq: req.seq });
  assert.equal(plans(), 2, "the late seriesStarted re-plans the superseded render");
  assert.equal(h.layer._lastPlan.status, "posted");
  assert.equal(h.layer.getTelemetry().state, "streaming");
  assert.equal(h.layer._waiters.has(req.seq), false, "the tombstone is spent");
  h.worker.emit({ type: "seriesSample", seq: req.seq, sample: { scene: 0 } });
  h.worker.emit({ type: "seriesError", seq: req.seq, message: "Series cancelled" });
  assert.equal(plans(), 2, "exactly one recovery");
  // The recovered plan completes normally.
  h.worker.emit({ type: "done", viewportId: h.worker.last("nativeTiles3857").viewportId, totalBytesIn: 1, httpGets: 1 });
  assert.equal(h.layer.getTelemetry().state, "idle");
});

test("MapLibre a timed-out series' late seriesStarted defers re-plan while another fetching series is active", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const h = setup(t);
  h.layer.render(h.gl, h.cam.matrix);
  h.layer._plan(true);
  const plans = () => h.worker.of("nativeTiles3857").length;
  h.worker.emit({ type: "nativeView", viewportId: h.worker.last("nativeTiles3857").viewportId, rowStreaming: true });
  assert.equal(plans(), 1);

  // Series A times out before starting, leaving a tombstone.
  const seriesA = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 50 });
  const reqA = h.worker.last("inspectSeries");
  t.mock.timers.tick(50);
  await assert.rejects(seriesA, /did not complete/);
  assert.equal(plans(), 1);

  // Series B starts fetching while A's tombstone is still outstanding.
  const seriesB = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 5000 });
  const reqB = h.worker.last("inspectSeries");
  assert.notEqual(reqB.seq, reqA.seq);

  // A's late seriesStarted arrives while B is active: must NOT re-plan and supersede B.
  h.worker.emit({ type: "seriesStarted", seq: reqA.seq });
  assert.equal(plans(), 1, "must defer re-plan while series B is still fetching");
  assert.equal(h.layer._waiters.has(reqA.seq), false, "A's tombstone is spent");

  // When B completes, its finally block triggers the deferred re-plan once.
  h.worker.emit({ type: "inspectedSeries", seq: reqB.seq, result: { samples: [] } });
  await seriesB;
  assert.equal(plans(), 2, "deferred re-plan runs once all fetching series finish");
});

for (const late of ["seriesError", "inspectedSeries"]) {
  test(`MapLibre a tombstoned inspectSeries also recovers on a late ${late} (no seriesStarted seen)`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const h = setup(t);
    h.layer.render(h.gl, h.cam.matrix);
    h.layer._plan(true);
    const plans = () => h.worker.of("nativeTiles3857").length;
    const pending = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 50 });
    const req = h.worker.last("inspectSeries");
    t.mock.timers.tick(50);
    await assert.rejects(pending, /did not complete/);
    h.worker.emit(late === "seriesError"
      ? { type: "seriesError", seq: req.seq, message: "injected submit failure" }
      : { type: "inspectedSeries", seq: req.seq, result: { samples: [] } });
    assert.equal(plans(), 2);
    assert.equal(h.layer._waiters.size, 0);
  });
}

test("MapLibre tombstones are only for fetching series that had not started, and never outlive their plan", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const h = setup(t);
  h.layer.render(h.gl, h.cam.matrix);
  h.layer._plan(true);
  const plans = () => h.worker.of("nativeTiles3857").length;

  // 1. Cache-only series: it cannot supersede the render, so no tombstone.
  const warm = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: false, timeoutMs: 50 });
  const warmReq = h.worker.last("inspectSeries");
  t.mock.timers.tick(50);
  await assert.rejects(warm, /did not complete/);
  assert.equal(h.layer._waiters.size, 0);
  h.worker.emit({ type: "inspectedSeries", seq: warmReq.seq, result: { samples: [] } });
  assert.equal(plans(), 1);

  // 2. seriesStarted was seen before the timeout: inspectSeries() itself re-plans, exactly once.
  const started = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 50 });
  const startedReq = h.worker.last("inspectSeries");
  h.worker.emit({ type: "seriesStarted", seq: startedReq.seq });
  t.mock.timers.tick(50);
  await assert.rejects(started, /did not complete/);
  assert.equal(plans(), 2);
  assert.equal(h.layer._waiters.size, 0, "no tombstone: the recovery already happened");
  h.worker.emit({ type: "seriesError", seq: startedReq.seq, message: "Series cancelled" });
  assert.equal(plans(), 2, "the worker's reply to the cancel must not re-plan again");

  // 3. A newer plan replaced the one the series could have interrupted: the tombstone is inert.
  const stale = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 50 });
  const staleReq = h.worker.last("inspectSeries");
  t.mock.timers.tick(50);
  await assert.rejects(stale, /did not complete/);
  assert.equal(h.layer._waiters.size, 1);
  h.layer._plan(true);
  assert.equal(plans(), 3);
  h.worker.emit({ type: "seriesStarted", seq: staleReq.seq });
  assert.equal(plans(), 3, "the newer plan was posted after the series: nothing to recover");
  assert.equal(h.layer._waiters.size, 0);

  // 4. Removing the layer with a tombstone outstanding neither throws nor leaks it.
  const last = h.layer.inspectSeries([VIEW.lng, VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 50 });
  t.mock.timers.tick(50);
  await assert.rejects(last, /did not complete/);
  assert.equal(h.layer._waiters.size, 1);
  h.layer.onRemove(h.map, h.gl);
  assert.equal(h.layer._waiters.size, 0);
});

test("MapLibre _lastPlan carries an explicit status: posted -> viewed -> done", (t) => {
  const h = setup(t);
  h.layer.render(h.gl, h.cam.matrix);
  h.layer._plan(true);
  const id = () => h.worker.last("nativeTiles3857").viewportId;
  assert.equal(h.layer._lastPlan.status, "posted");
  // Reports about another plan do not move it.
  h.worker.emit({ type: "nativeView", viewportId: id() - 1, rowStreaming: true });
  h.worker.emit({ type: "done", viewportId: id() - 1 });
  h.worker.emit({ type: "error", viewportId: id() - 1, message: "old" });
  assert.equal(h.layer._lastPlan.status, "posted");
  h.worker.emit({ type: "nativeView", viewportId: id(), rowStreaming: true });
  assert.equal(h.layer._lastPlan.status, "viewed");
  h.worker.emit({ type: "done", viewportId: id(), totalBytesIn: 1, httpGets: 1 });
  assert.equal(h.layer._lastPlan.status, "done");
  h.layer._plan(true);
  assert.equal(h.layer._lastPlan.status, "posted", "a new plan starts over");
});

test("MapLibre a failed plan does not cover the camera: the next sub-pixel move plans again", (t) => {
  let now = 1000;
  t.mock.method(performance, "now", () => now);
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const tick = (ms) => { now += ms; t.mock.timers.tick(ms); };
  const h = setup(t, { layer: { planDelayMs: 50, planMaxWaitMs: 120 } });
  h.layer.on("error", () => {});
  const width = h.gl.drawingBufferWidth, height = h.gl.drawingBufferHeight;
  const render = (offsetPx) => {
    const lng = VIEW.lng + offsetPx * 360 / h.cam.worldSize;
    h.layer.render(h.gl, maplibreMatrix({ ...VIEW, lng, width, height }).matrix);
  };
  const plans = () => h.worker.of("nativeTiles3857");
  render(0);
  tick(1);
  assert.equal(plans().length, 1);
  // While the plan is good, sub-pixel jitter stays inside its deadband.
  render(0.2); tick(130);
  assert.equal(plans().length, 1);
  assert.equal(h.layer._lastPlan.status, "posted");

  h.worker.emit({ type: "error", viewportId: plans()[0].viewportId, message: "Native mosaic unavailable: budget" });
  assert.equal(h.layer._lastPlan.status, "failed");
  assert.equal(h.layer.getTelemetry().state, "idle");
  // Same jitter, but the failed plan covers nothing: it plans again.
  render(0.3); tick(130);
  assert.equal(plans().length, 2, "a failed plan is retried on the next camera change");
  assert.equal(h.layer._lastPlan.status, "posted");
  // An unchanged camera never re-plans by itself (no retry loop).
  h.worker.emit({ type: "error", viewportId: plans()[1].viewportId, message: "still failing" });
  for (let i = 0; i < 10; i++) { render(0.3); tick(130); }
  assert.equal(plans().length, 2);
  // A worker-wide error (no viewportId) fails no plan.
  render(5); tick(130);
  assert.equal(plans().length, 3);
  h.worker.emit({ type: "error", message: "restyle threw" });
  assert.equal(h.layer._lastPlan.status, "posted");
});

// ==========================================================================================
// Access scopes (#264)
// ==========================================================================================

describe("RequestContext binding", () => {
  test("routes reach the worker; closing the scope retires worker and GPU bands and fails the layer", async (t) => {
    const { createRequestContext } = await import("../rastergeist.js");
    const requests = createRequestContext({ routes: [{ id: "tenant", match: "https://example.test/", cachePartition: "acct" }] });
    const h = setup(t, { layer: { requests } });
    assert.equal(h.init.scope.scopeId, requests.scopeId);
    assert.deepEqual(h.init.scope.routes.map((r) => r.id), ["tenant"]);
    feed(h.mirror, tilesAround(h.cx, h.cy, { res: resAt(VIEW.zoom) }));
    h.mirror.flush(h.worker);
    drain(h);
    const errors = [];
    h.layer.on("error", (e) => errors.push(e));
    const pending = h.layer.getSourceBounds();
    await requests.close();
    assert.equal(h.worker.posted.at(-1).type, "closeScope");
    assert.equal(h.worker.terminated, true, "the worker tree is retired");
    assert.equal(await pending, null, "a waiter is never satisfied after close");
    assert.equal(errors.at(-1)?.error?.name, "RequestContextClosedError");
    assert.equal(h.layer.getTelemetry().state, "failed");
    const posted = h.worker.posted.length;
    // A late relay batch paints nothing and posts nothing.
    h.worker.onmessage?.({ data: { type: "done", viewportId: 1 } });
    h.layer.setSource({ url: "https://example.test/other.tif" });
    assert.equal(h.worker.posted.length, posted);
    assert.equal(h.workers.length, 1);
  });

  test("each worker incarnation gets its own request broker; a replaced worker's calls are ignored", async (t) => {
    const { createRequestContext } = await import("../rastergeist.js");
    let signs = 0;
    const requests = createRequestContext({ routes: [{ id: "tenant", origin: "https://example.test",
      transformRequest: (r) => { signs++; return { headers: { "x-sig": String(r.attempt) } }; } }] });
    const h = setup(t, { layer: { requests } });
    const first = h.init.requestPort;
    assert.ok(first instanceof MessagePort);
    assert.equal(h.init.workerGen, 1);
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    h.layer.onRemove(h.map, h.gl);
    h.gl.restoreContext();
    h.layer.onAdd(h.map, h.gl);
    const second = h.workers.at(-1).of("init").at(-1);
    assert.equal(second.workerGen, 2);
    assert.notEqual(second.requestPort, first);
    const replies = [];
    const ask = (port, workerGen) => {
      port.onmessage = ({ data }) => replies.push([workerGen, data.type]);
      port.postMessage({ type: "prepare", routeId: "tenant", key: { scopeId: requests.scopeId, workerGen, requestId: 1, fetchId: "1", attempt: 0 },
        request: { kind: "raster", url: "https://example.test/a.tif", method: "GET", mode: "range", range: "bytes=0-1" } });
    };
    ask(first, 1);
    ask(second.requestPort, 2);
    const deadline = Date.now() + 500;
    while (replies.length === 0 && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.deepEqual(replies, [[2, "prepared"]], "only the live incarnation is served");
    assert.equal(signs, 1);
    first.close();
    second.requestPort.close();
    await requests.close();
  });

  test("closing the scope while the context is lost suppresses the MapLibre re-add", async (t) => {
    const { createRequestContext } = await import("../rastergeist.js");
    const requests = createRequestContext();
    const h = setup(t, { layer: { requests } });
    h.gl.loseContext();
    h.map.fire("webglcontextlost");
    h.layer.onRemove(h.map, h.gl); // MapLibre v5 destroys the style on loss and would re-add on restore
    await requests.close();
    h.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    assert.equal(h.map.added, undefined, "a closed scope is never re-added");
    assert.equal(h.workers.length, 1, "no fresh worker is started");
    assert.equal(h.layer.map, null);
    assert.throws(() => new RastergeistLayer({ id: "again", url: "https://example.test/dem.tif", requests }),
      { name: "RequestContextClosedError" });
  });
});
