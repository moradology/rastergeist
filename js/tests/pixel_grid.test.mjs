// Tests for Issue #54 PR 3: opt-in WASM and browser PixelGrid2D rendering.
//
// Run against the default (display) WASM, the pixel-grid (full profile) WASM, or both. CI sets
// RG_PIXEL_WASM=dist/wasm/rg_full.wasm:
//   RG_DEFAULT_WASM=dist/wasm/rg_wasm.wasm RG_PIXEL_WASM=dist/wasm/rg_full.wasm \
//   node --test js/tests/pixel_grid.test.mjs

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Abi, AbiError, POLL } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";
import { readV4, manifestVersion } from "../host/gl/manifest_codec.js";
import { createTexture } from "../host/gl_native.js";
import { PixelRenderer, pixelBoundsRegion, pixelBoundsToDisplay } from "../host/gl/pixel_view.js";
import { RastergeistClient } from "../rastergeist.js";
import { MockWebGL2 } from "./maplibre_harness.mjs";

/**
 * Build an uncompressed, tiled, multi-IFD **ungeoreferenced** TIFF (zero GeoTIFF tags):
 *   - IFD 0: 128 x 128, 64 x 64 tiles (4 tiles), u8
 *   - IFD 1:  64 x  64, 64 x 64 tiles (1 tile),  u8 (SubfileType = 1 reduced-resolution overview)
 */
function buildUngeoreferencedMultiIfdTiff(fn0, fn1) {
  const levels = [
    { w: 128, h: 128, tw: 64, th: 64, subfile: 0, fn: fn0 },
    { w: 64, h: 64, tw: 64, th: 64, subfile: 1, fn: fn1 },
  ];
  const nTags = 13; // 13 * 12 + 2 + 4 = 162 bytes per IFD -> align to 168
  const ifdStride = 168;
  const ifd0Off = 8;
  const ifd1Off = ifd0Off + ifdStride;
  let cursor = ifd1Off + ifdStride;

  const layout = levels.map((lvl) => {
    const tilesX = lvl.w / lvl.tw;
    const tilesY = lvl.h / lvl.th;
    const nTiles = tilesX * tilesY;
    const tileBytes = lvl.tw * lvl.th;
    const offOffsets = nTiles > 1 ? cursor : 0;
    if (nTiles > 1) cursor += nTiles * 4;
    const offCounts = nTiles > 1 ? cursor : 0;
    if (nTiles > 1) cursor += nTiles * 4;
    const dataOff = cursor;
    cursor += nTiles * tileBytes;
    return { ...lvl, tilesX, tilesY, nTiles, tileBytes, offOffsets, offCounts, dataOff };
  });

  const buf = new ArrayBuffer(cursor);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);

  // Little-endian classic TIFF header
  u8[0] = 0x49;
  u8[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifd0Off, true);

  layout.forEach((lvl, idx) => {
    const ifdOff = idx === 0 ? ifd0Off : ifd1Off;
    const nextOff = idx === 0 ? ifd1Off : 0;
    let p = ifdOff;
    dv.setUint16(p, nTags, true);
    p += 2;
    const tag = (id, type, count, val) => {
      dv.setUint16(p, id, true);
      dv.setUint16(p + 2, type, true);
      dv.setUint32(p + 4, count, true);
      dv.setUint32(p + 8, val, true);
      p += 12;
    };
    tag(254, 4, 1, lvl.subfile); // NewSubfileType
    tag(256, 4, 1, lvl.w); // ImageWidth
    tag(257, 4, 1, lvl.h); // ImageLength
    tag(258, 3, 1, 8); // BitsPerSample
    tag(259, 3, 1, 1); // Compression = None
    tag(262, 3, 1, 1); // Photometric = MinIsBlack
    tag(277, 3, 1, 1); // SamplesPerPixel = 1
    tag(284, 3, 1, 1); // PlanarConfiguration = Chunky
    tag(322, 4, 1, lvl.tw); // TileWidth
    tag(323, 4, 1, lvl.th); // TileLength
    tag(324, 4, lvl.nTiles, lvl.nTiles > 1 ? lvl.offOffsets : lvl.dataOff); // TileOffsets
    tag(325, 4, lvl.nTiles, lvl.nTiles > 1 ? lvl.offCounts : lvl.tileBytes); // TileByteCounts
    tag(339, 3, 1, 1); // SampleFormat = uint
    dv.setUint32(p, nextOff, true);

    for (let ty = 0; ty < lvl.tilesY; ty++) {
      for (let tx = 0; tx < lvl.tilesX; tx++) {
        const tIdx = ty * lvl.tilesX + tx;
        const off = lvl.dataOff + tIdx * lvl.tileBytes;
        if (lvl.nTiles > 1) {
          dv.setUint32(lvl.offOffsets + tIdx * 4, off, true);
          dv.setUint32(lvl.offCounts + tIdx * 4, lvl.tileBytes, true);
        }
        for (let y = 0; y < lvl.th; y++) {
          for (let x = 0; x < lvl.tw; x++) {
            u8[off + y * lvl.tw + x] = lvl.fn(tx * lvl.tw + x, ty * lvl.th + y);
          }
        }
      }
    }
  });

  return u8;
}

function resolveWasmPath(envKey, candidates) {
  const fromEnv = process.env[envKey];
  if (fromEnv && existsSync(fromEnv)) return fromEnv;
  for (const rel of candidates) {
    const url = new URL(rel, import.meta.url);
    if (existsSync(url)) return url;
  }
  return null;
}

async function instantiateAbi(t, wasmPath) {
  const bytes = await readFile(wasmPath);
  const { instance: { exports: wasm } } = await WebAssembly.instantiate(bytes);
  const abi = new Abi(wasm, wasm.rg_engine_new(1 << 24, 16));
  const slab = wasm.rg_alloc(65536);
  t.after(() => {
    wasm.rg_free(slab, 65536);
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
  });
  return { wasm, abi, slab };
}

function runPixelQuery(wasm, abi, slab, tiff, { bounds, width, height, ir, histogram = null }) {
  const qid = abi.submit("pixelCamera", { bindings: [1, 0], bounds, width, height, ir }, { histogram });
  let manifest = null;
  let manifestBytes = null;
  const strips = [];
  let gets = 0;
  let lastSeq = 0;
  for (let i = 0; i < 4000; i++) {
    const r = abi.poll(1e6);
    if (r.code === POLL.fetch) {
      gets++;
      const start = Number(r.offset);
      const end = Math.min(tiff.length, start + Number(r.len));
      const chunk = tiff.subarray(start, end);
      abi.fixtureRange(r, tiff.length);
      for (let at = 0; at < chunk.length; at += 65536) {
        const slice = chunk.subarray(at, Math.min(chunk.length, at + 65536));
        new Uint8Array(wasm.memory.buffer, slab, slice.length).set(slice);
        assert.equal(wasm.rg_ingest_bytes(abi.handle, r.fetchId, slab, slice.length), 0);
      }
      abi.fetchEnd(r.fetchId, true);
    } else if (r.code === POLL.view) {
      const ptr = wasm.rg_view_ptr(abi.handle, r.query);
      const len = wasm.rg_view_len(abi.handle, r.query);
      const copy = new Uint8Array(wasm.memory.buffer, ptr, len).slice();
      assert.equal(manifestVersion(copy), 4, "expected Manifest v4");
      manifestBytes = copy;
      manifest = readV4(copy, lastSeq);
      lastSeq = manifest.seq;
    } else if (r.code === POLL.strip) {
      const ptr = abi.fragmentPtr(r.token);
      const bytes = new Uint8Array(wasm.memory.buffer, ptr, r.len).slice();
      strips.push([r.desc, bytes]);
      abi.releaseFrag(r.token);
    } else if (r.code === POLL.emit) {
      abi.releaseFrag(r.token);
    } else if (r.code === POLL.done) {
      assert.equal(r.query, qid);
      const stats = abi.nativeStats(qid);
      const sketch = abi.sketchSummary(qid);
      return { qid, done: r, manifest, manifestBytes, strips, gets, stats, sketch };
    } else if (r.code === POLL.failed || r.code === POLL.gridMismatch) {
      assert.fail(`PixelGrid2D query failed: ${r.message}`);
    } else if (r.code === POLL.idle) {
      assert.fail("PixelGrid2D query went idle before done");
    }
  }
  assert.fail("PixelGrid2D query stalled");
}

test("pixelBoundsToDisplay converts Y-down pixel bounds to Y-up display bounds", () => {
  assert.deepEqual(pixelBoundsToDisplay([0, 0, 128, 128]), [0, -128, 128, 0]);
  assert.deepEqual(pixelBoundsToDisplay([10, 20, 110, 80]), [10, -80, 110, -20]);
});

test("RastergeistClient validates targetGrid/camera, rejects conflicts/bad bounds, and preserves pixelGrid2D on clearCache()", async () => {
  const posted = [];
  class FakeWorker {
    constructor(pixelGrid) {
      this._pixelGrid = pixelGrid;
      this.listeners = new Map();
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    removeEventListener(type, fn) {
      const list = this.listeners.get(type);
      if (list) this.listeners.set(type, list.filter((x) => x !== fn));
    }
    postMessage(msg) {
      posted.push(msg);
      if (msg.type === "init") {
        queueMicrotask(() => this.emit("message", {
          data: {
            type: "ready",
            renderer: "webgl2",
            tier: "desktop",
            gpuBudgetBytes: 192 * 1024 * 1024,
            generation: 1,
            capabilities: { tested: true, reason: null, pixelGrid: this._pixelGrid },
          },
        }));
      } else if (msg.type === "inspectPixel") {
        queueMicrotask(() => this.emit("message", {
          data: {
            type: "inspected",
            seq: msg.seq,
            x: msg.u,
            y: msg.v,
            gpu: null,
            exact: { kind: "scalar", valid: true, value: 42, srcX: Math.floor(msg.u), srcY: Math.floor(msg.v), ifd: 0, raw: 42, rgb: null, rgba: null },
          },
        }));
      }
    }
    emit(type, ev) {
      if (type === "message") this.onmessage?.(ev);
      for (const fn of this.listeners.get(type) ?? []) fn(ev);
    }
    terminate() {}
  }

  const canvas = { transferControlToOffscreen: () => ({ width: 64, height: 64 }) };

  // Case 1: default WASM (pixelGrid: false)
  const defaultClient = new RastergeistClient({ workerFactory: () => new FakeWorker(false) });
  await defaultClient.init(canvas, "rg_wasm.wasm");
  assert.equal(defaultClient.supportsPixelGrid, false);
  assert.throws(
    () => defaultClient.render({
      targetGrid: "pixel", bounds: [0, 0, 64, 64], width: 64, height: 64,
      sources: ["https://example.org/img.tif"], formula: "b0", env: { b0: 0 },
    }),
    /pixel-grid/,
  );
  await assert.rejects(() => defaultClient.inspectPixelPoint(1.5, 2.5), /pixel-grid/);
  defaultClient.dispose();

  // Case 2: pixel-grid WASM (pixelGrid: true)
  posted.length = 0;
  const pixelClient = new RastergeistClient({ workerFactory: () => new FakeWorker(true) });
  await pixelClient.init(canvas, "rg_pixel.wasm");
  assert.equal(pixelClient.supportsPixelGrid, true);

  // Conflicting targetGrid vs camera.grid rejected synchronously.
  assert.throws(
    () => pixelClient.render({
      targetGrid: "mercator", camera: { grid: "pixel", bounds: [0, 0, 64, 64] },
      width: 64, height: 64, sources: ["https://example.org/img.tif"], formula: "b0", env: { b0: 0 },
    }),
    /Conflicting targetGrid/,
  );
  // Invalid pixel bounds or dimensions rejected synchronously.
  for (const bad of [
    { bounds: [64, 0, 32, 64], width: 64, height: 64 },
    { bounds: [0, 64, 64, 32], width: 64, height: 64 },
    { bounds: [0, 0, NaN, 64], width: 64, height: 64 },
    { bounds: [0, 0, 64, 64], width: 0, height: 64 },
    { bounds: [0, 0, 64, 64], width: 64.5, height: 64 },
  ]) {
    assert.throws(
      () => pixelClient.render({
        targetGrid: "pixel", ...bad,
        sources: ["https://example.org/img.tif"], formula: "b0", env: { b0: 0 },
      }),
      RangeError,
    );
  }

  // Valid targetGrid: "pixel" render.
  assert.equal(
    pixelClient.render({
      targetGrid: "pixel", bounds: [0, 0, 128, 128], width: 128, height: 128,
      sources: ["https://example.org/img.tif"], formula: "b0", env: { b0: 0 },
    }),
    true,
  );
  const firstRender = posted.find((m) => m.type === "pixelGrid2D");
  assert.ok(firstRender, "expected pixelGrid2D worker message");
  assert.deepEqual(firstRender.bounds, [0, 0, 128, 128]);

  // Valid type: "pixelGrid2D" render + clearCache() must replay as pixelGrid2D, NOT Mercator!
  assert.equal(
    pixelClient.render({
      type: "pixelGrid2D", bounds: [10, 20, 50, 60], width: 40, height: 40,
      sources: ["https://example.org/img.tif"], formula: "b0", env: { b0: 0 },
    }),
    true,
  );
  posted.length = 0;
  assert.equal(pixelClient.clearCache(), true);
  assert.equal(posted.length, 1);
  assert.equal(posted[0].type, "pixelGrid2D", "clearCache() must replay as pixelGrid2D");
  assert.deepEqual(posted[0].bounds, [10, 20, 50, 60]);
  assert.equal(posted[0].coldReload, true);

  // camera: { grid: "pixel", bounds } also works and preserves on clearCache().
  posted.length = 0;
  assert.equal(
    pixelClient.render({
      camera: { grid: "pixel", bounds: [5, 10, 45, 50] }, width: 40, height: 40,
      sources: ["https://example.org/img.tif"], formula: "b0", env: { b0: 0 },
    }),
    true,
  );
  assert.equal(posted[0].type, "pixelGrid2D");
  assert.deepEqual(posted[0].bounds, [5, 10, 45, 50]);

  const inspected = await pixelClient.inspectPixelPoint(12.5, 24.5);
  assert.equal(inspected.exact.value, 42);
  assert.equal(inspected.exact.srcX, 12);
  assert.equal(inspected.exact.srcY, 24);
  pixelClient.dispose();
});

test("worker fallback never downgrades pixelGrid2D to Mercator viewport3857", async () => {
  const src = await readFile(new URL("../host/worker.js", import.meta.url), "utf8");
  const idx = src.indexOf('if (msg.type === "pixelGrid2D")');
  const patchIdx = src.indexOf('const patchQuery = { type: "viewport3857"');
  assert.ok(idx > 0 && idx < patchIdx, "pixelGrid2D fallback guard must run before viewport3857 patch fallback");
  const block = src.slice(idx, patchIdx);
  assert.match(block, /PixelGrid2D unavailable:/);
  assert.match(block, /return;/);
});

test("default WASM reports supportsPixelGrid=false and cleanly rejects pixel-grid commands", async (t) => {
  const wasmPath = resolveWasmPath("RG_DEFAULT_WASM", [
    "../../target/wasm32-unknown-unknown/release/rg_wasm.wasm",
    "../../dist/wasm/rg_wasm.wasm",
  ]);
  if (!wasmPath) return t.skip("default rg_wasm.wasm not built");
  const { abi } = await instantiateAbi(t, wasmPath);
  if (abi.supportsPixelGrid) {
    return t.skip("selected WASM was built with pixel-grid enabled; pass RG_DEFAULT_WASM for default build");
  }
  assert.equal(abi.supportsPixelGrid, false);
  const ir = compileFormula("b0", { b0: 0 });
  assert.throws(
    () => abi.submit("pixelCamera", { bindings: [1, 0], bounds: [0, 0, 64, 64], width: 64, height: 64, ir }),
    (err) => err instanceof AbiError && err.code === -2,
  );
  assert.throws(
    () => abi.inspectPixel(1.5, 2.5),
    (err) => err instanceof AbiError && err.code === -2,
  );
});

test("pixel-grid WASM + PixelRenderer: Manifest v4, 0 CRS transforms, strip visibility, exclusive edge lookup, overview LOD, and inspectPixel", async (t) => {
  const wasmPath = resolveWasmPath("RG_PIXEL_WASM", [
    "../../dist/wasm/rg_full.wasm",
    "../../target/wasm32-unknown-unknown/release/rg_full.wasm",
    "../../target/wasm32-unknown-unknown/release/rg_wasm.wasm",
  ]);
  if (!wasmPath) return t.skip("pixel-grid WASM not built");
  const { wasm, abi, slab } = await instantiateAbi(t, wasmPath);
  if (!abi.supportsPixelGrid) {
    return t.skip("WASM binary does not have pixel-grid feature enabled; set RG_PIXEL_WASM");
  }

  assert.equal(abi.supportsPixelGrid, true);
  assert.equal(wasm.rg_target_capabilities(), 0b11);
  assert.equal(abi.resolveSource("https://example.org/ungeoref_pixel.tif"), 1);

  const fn0 = (x, y) => 1 + ((x + 2 * y) % 200);
  const fn1 = (x, y) => 201 + ((x + y) % 50);
  const tiff = buildUngeoreferencedMultiIfdTiff(fn0, fn1);
  const ir = compileFormula("b0", { b0: 0 });

  // 1. Full-resolution view [0, 0, 128, 128] -> 128x128: selects IFD 0, 0 CRS transforms, exact Manifest v4 quad.
  const full = runPixelQuery(wasm, abi, slab, tiff, {
    bounds: [0, 0, 128, 128],
    width: 128,
    height: 128,
    ir,
    histogram: { min: 0, max: 255, bins: 32 },
  });
  assert.equal(full.done.stats.resolvedIfd, 0);
  assert.ok(full.manifest, "expected Manifest v4");
  assert.equal(full.manifest.scenes.length, 1);
  const scene = full.manifest.scenes[0];
  assert.equal(scene.vertexCount, 4);
  assert.equal(scene.indexCount, 6);
  assert.deepEqual(scene.origin, [0, -128]);
  assert.equal(scene.levels.length, 2);
  // nativeStats[2] is proj_points (CRS transforms); must be strictly 0 for PixelGrid2D.
  assert.equal(full.stats[2], 0, `expected 0 proj_points, got ${full.stats[2]}`);
  assert.equal(full.stats[3], 4, `expected 4 visible tiles, got ${full.stats[3]}`);
  // Analytic histogram total count must equal 128 * 128 = 16384.
  assert.equal(full.done.histogram.reduce((a, b) => a + b, 0), 128 * 128);
  assert.equal(full.sketch[0], 128 * 128);
  assert.equal(full.sketch[2], 1); // min(fn0)
  assert.equal(full.sketch[3], 200); // max(fn0)

  // Install Manifest v4 & strips into a real PixelRenderer (with MockWebGL2) to verify:
  //   - P2 #1: pixelBoundsRegion + stripVisible for a visible 64x64 strip vs [0,0,128,128], [10,20,50,60], offscreen
  //   - P2 #2: half-open lookup rejects exclusive right/bottom edges (128, 10) and (10, 128)
  const gl = new MockWebGL2();
  const renderer = new PixelRenderer(gl, (...args) => createTexture(gl, ...args), { pagedNative: true });
  try {
    renderer.manifest(full.manifestBytes);
    for (const [desc, bytes] of full.strips) {
      renderer.upload(desc, new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4));
    }
    // Top-left 64x64 tile strip (tx=0, ty=0, rows 0..64, w=64, h=64)
    const tlStrip = [full.qid, 0, 0, 0, 0, 0, 64, 64, 64, 0, scene.group];
    assert.equal(renderer.stripVisible(tlStrip, pixelBoundsRegion([0, 0, 128, 128])), true);
    assert.equal(renderer.stripVisible(tlStrip, pixelBoundsRegion([10, 20, 50, 60])), true);
    assert.equal(renderer.stripVisible(tlStrip, pixelBoundsRegion([64, 0, 128, 64])), false);
    assert.equal(renderer.stripVisible(tlStrip, pixelBoundsRegion([200, 200, 300, 300])), false);

    // GPU lookup: inclusive top-left (0, 0) and interior (10.5, 20.5) hit; exclusive right/bottom edges miss.
    const gpuHit0 = renderer.lookup(0, 0);
    assert.ok(gpuHit0?.valid, "expected hit at inclusive top-left (0, 0)");
    assert.equal(gpuHit0.value, fn0(0, 0));
    const gpuHitInterior = renderer.lookup(10.5, 20.5);
    assert.ok(gpuHitInterior?.valid);
    assert.equal(gpuHitInterior.value, fn0(10, 20));
    const gpuHitLast = renderer.lookup(127.5, 127.5);
    assert.ok(gpuHitLast?.valid);
    assert.equal(gpuHitLast.value, fn0(127, 127));
    assert.equal(renderer.lookup(128, 10), null, "exclusive right edge (128, 10) must miss");
    assert.equal(renderer.lookup(10, 128), null, "exclusive bottom edge (10, 128) must miss");
    assert.equal(renderer.lookup(-0.01, 10), null, "negative u must miss");
    assert.equal(renderer.lookup(10, -0.01), null, "negative v must miss");
  } finally {
    renderer.dispose();
  }

  // Resident engine pixel inspection at (10.5, 20.5) -> IFD 0 pixel (10, 20).
  const hit0 = abi.inspectPixel(10.5, 20.5);
  assert.ok(hit0, "expected resident hit at (10.5, 20.5)");
  assert.equal(hit0.rgb, false);
  assert.equal(hit0.values[0], 1); // valid
  assert.equal(hit0.values[1], fn0(10, 20)); // expression value
  assert.equal(hit0.values[2], 10); // srcX
  assert.equal(hit0.values[3], 20); // srcY
  assert.equal(hit0.values[4], 0); // ifd 0

  // Exclusive right/bottom edges and outside bounds -> null.
  assert.equal(abi.inspectPixel(128, 10), null);
  assert.equal(abi.inspectPixel(10, 128), null);
  assert.equal(abi.inspectPixel(200.5, 200.5), null);
  assert.equal(abi.inspectPixel(-1.0, 5.0), null);

  // 2. Zoomed-out overview view [0, 0, 128, 128] -> 64x64: selects overview IFD 1, 0 CRS transforms,
  //    and actually reads fn1 values in [201..250] (disjoint from fn0's [1..200]).
  const overview = runPixelQuery(wasm, abi, slab, tiff, {
    bounds: [0, 0, 128, 128],
    width: 64,
    height: 64,
    ir,
    histogram: { min: 0, max: 255, bins: 32 },
  });
  assert.equal(overview.done.stats.resolvedIfd, 1);
  assert.equal(overview.stats[2], 0);
  assert.equal(overview.done.histogram.reduce((a, b) => a + b, 0), 64 * 64);
  assert.equal(overview.sketch[0], 64 * 64);
  assert.equal(overview.sketch[2], 201, "overview min must come from IFD 1 fn1 (201)");
  assert.equal(overview.sketch[3], 250, "overview max must come from IFD 1 fn1 (250)");
  // Bins 0..24 cover [0, 199.2); all IFD 1 samples >= 201 must land in bins 25..31.
  const lowBins = overview.done.histogram.slice(0, 25).reduce((a, b) => a + b, 0);
  assert.equal(lowBins, 0, "no IFD 1 samples should land in bins < 200");

  // 3. Sub-window view [16, 24, 80, 72] -> 64x48: exact analytic histogram count 3072.
  const sub = runPixelQuery(wasm, abi, slab, tiff, {
    bounds: [16, 24, 80, 72],
    width: 64,
    height: 48,
    ir,
    histogram: { min: 0, max: 255, bins: 32 },
  });
  assert.equal(sub.done.stats.resolvedIfd, 0);
  assert.equal(sub.stats[2], 0);
  assert.equal(sub.done.histogram.reduce((a, b) => a + b, 0), 64 * 48);
  const hitSub = abi.inspectPixel(50.5, 40.5);
  assert.ok(hitSub);
  assert.equal(hitSub.values[1], fn0(50, 40));

  // 4. Invalid bounds/dimensions rejected cleanly.
  assert.throws(
    () => abi.submit("pixelCamera", { bindings: [1, 0], bounds: [64, 0, 32, 64], width: 64, height: 64, ir }),
    (err) => err instanceof AbiError && err.code === -1,
  );
  assert.throws(
    () => abi.submit("pixelCamera", { bindings: [1, 0], bounds: [0, 0, 64, 64], width: 0, height: 64, ir }),
    (err) => err instanceof AbiError && err.code === -1,
  );
});
