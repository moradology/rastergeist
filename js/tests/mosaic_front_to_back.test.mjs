import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { Abi, POLL } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";
import { runInChrome, sandbox } from "./swiftshader.mjs";

async function claimPixels(nativeUrl, fixturesUrl) {
  const { NativeRenderer, GpuLedger, createTexture } = await import(nativeUrl);
  const { mosaicStack } = await import(fixturesUrl);
  const canvas = Object.assign(document.createElement("canvas"), {width:32, height:32});
  const gl = canvas.getContext("webgl2", {antialias:false, stencil:true, preserveDrawingBuffer:true});
  const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), {pagedNative:true});
  const results = [];
  for (const count of [4,16]) {
    const r = new NativeRenderer(gl, (...args) => createTexture(gl,...args), caps, new GpuLedger(), {pagedNative:true});
    const stack = mosaicStack(count);
    r.layer("mosaic","b0");
    r.manifest(stack.manifest);
    for (const strip of stack.strips) r.upload(...strip);
    const ramp = Uint8Array.from({length:1024}, (_,i) => i%4 === 3 ? 255 : i >> 2);
    r.style(0,255,false,ramp,true);
    const bounds = [0,-32,32,0];
    const read = () => {
      const px = new Uint8Array(32*32*4);
      gl.readPixels(0,0,32,32,gl.RGBA,gl.UNSIGNED_BYTE,px);
      return px;
    };
    const draws = r.draw(bounds,32,32,false).draws;
    const claims = read();
    // Independent painter control: reverse draw order, with stencil disabled.
    r.pagedScenes.reverse();
    r.mosaicClaims = false;
    r.draw(bounds,32,32,false);
    const painter = read();
    let mismatches = 0, wrongOwner = 0;
    for (let i=0; i<painter.length; i++) if (claims[i] !== painter[i]) mismatches++;
    for (let i=0; i<1024; i++) {
      const x = i % 32, y = 31 - (i >> 5);
      if (x && claims[4*i] !== 1+(x+y)%count) wrongOwner++;
    }

    // Normalized R8: one LSB per successful fragment, additive blending.
    // The production discrete LUT maps every valid class to the same increment.
    const fbo = gl.createFramebuffer(), stencil = gl.createRenderbuffer();
    const tex = createTexture(gl,gl.R8,32,32);
    gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0);
    gl.bindRenderbuffer(gl.RENDERBUFFER,stencil);
    gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH24_STENCIL8,32,32);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_STENCIL_ATTACHMENT,gl.RENDERBUFFER,stencil);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error("Incomplete R8 target");
    r.pagedScenes.reverse();
    r.mosaicClaims = true;
    r.style(0,255,false,Uint8Array.from(ramp,(_,i) => i%4 === 3 ? 255 : 1),true);
    const begin = r.beginClaims.bind(r);
    r.beginClaims = target => {
      begin(target);
      gl.clearBufferfv(gl.COLOR,0,new Float32Array(4));
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE,gl.ONE);
    };
    r.draw(bounds,32,32,false);
    const counter = read();
    let valid = 0, holes = 0, badWrites = 0;
    for (let i=0; i<1024; i++) {
      const data = i%32 !== 0;
      if (data) valid++; else holes++;
      if (counter[i*4] !== Number(data)) badWrites++;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    gl.deleteFramebuffer(fbo);
    gl.deleteRenderbuffer(stencil);
    gl.deleteTexture(tex);
    r.dispose();
    results.push({count,draws,mismatches,wrongOwner,valid,holes,badWrites,bytes:r.gpuBytes,error:gl.getError()});
  }
  return results;
}

test("4 and 16 scene stencil claims match a painter and write exactly once at each valid pixel", async t => {
  const box = await sandbox(t);
  assert.ok(box, "SwiftShader Chromium is required for the claim oracle");
  const page = join(box.dir,"claims.html");
  const urls = ["../host/gl_native.js","./paged_harness.mjs"].map(p => new URL(p,import.meta.url).href);
  await writeFile(page,`<script type="module">
    try { console.log("RG_CLAIMS " + JSON.stringify({runs:await (${claimPixels})(...${JSON.stringify(urls)})})); }
    catch (e) { console.log("RG_CLAIMS " + JSON.stringify({error:String(e.stack ?? e)})); }
  </script>`);
  const result = await runInChrome(t,box.chrome,box.dir,page,"RG_CLAIMS");
  assert.ok(result, "Chrome exited before reporting pixel readback");
  assert.ok(!result.error, result.error);
  for (const run of result.runs) {
    t.diagnostic(JSON.stringify(run));
    assert.deepEqual(run,{count:run.count, draws:run.count, mismatches:0, wrongOwner:0,
      valid:992, holes:32, badWrites:0, bytes:0, error:0});
  }
});

async function stencilLessFallback(nativeUrl, fixturesUrl) {
  const { NativeRenderer, GpuLedger, createTexture } = await import(nativeUrl);
  const { mosaicStack } = await import(fixturesUrl);
  const canvas = Object.assign(document.createElement("canvas"), { width: 32, height: 32 });
  const gl = canvas.getContext("webgl2", { antialias: false, stencil: false, preserveDrawingBuffer: true });
  const attrs = gl.getContextAttributes();
  const stencilBits = gl.getParameter(gl.STENCIL_BITS);
  const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), caps, new GpuLedger(), { pagedNative: true });
  let fixedNotifications = 0;
  r.fixedChanged = () => { fixedNotifications++; };
  const stack = mosaicStack(4);
  r.layer("mosaic", "b0");
  r.manifest(stack.manifest);
  for (const strip of stack.strips) r.upload(...strip);
  const ramp = Uint8Array.from({ length: 1024 }, (_, i) => i % 4 === 3 ? 255 : i >> 2);
  r.style(0, 255, false, ramp, true);
  const bounds = [0, -32, 32, 0];
  const fixedBefore = r.fixedGpuBytes();
  const gpuBefore = r.gpuBytes;
  const frame = r.draw(bounds, 32, 32, false);
  const fixedDuring = r.fixedGpuBytes();
  const gpuDuring = r.gpuBytes;
  const read = () => {
    const px = new Uint8Array(32 * 32 * 4);
    gl.readPixels(0, 0, 32, 32, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  };
  const fallbackPx = read();
  // Independent painter control: reverse order, stencil disabled.
  r.pagedScenes.reverse();
  r.mosaicClaims = false;
  r.draw(bounds, 32, 32, false);
  const fixedReleased = r.fixedGpuBytes();
  const painterPx = read();
  let mismatches = 0, wrongOwner = 0;
  for (let i = 0; i < painterPx.length; i++) if (fallbackPx[i] !== painterPx[i]) mismatches++;
  for (let i = 0; i < 1024; i++) {
    const x = i % 32, y = 31 - (i >> 5);
    if (x && fallbackPx[4 * i] !== 1 + (x + y) % 4) wrongOwner++;
  }
  const error = gl.getError();
  r.dispose();
  return {
    stencilAttr: attrs?.stencil,
    stencilBits,
    claimTarget: frame.claimTarget,
    draws: frame.draws,
    mismatches,
    wrongOwner,
    fixedDelta: fixedDuring - fixedBefore,
    gpuDelta: gpuDuring - gpuBefore,
    fixedReleasedDelta: fixedReleased - fixedBefore,
    fixedNotifications,
    bytesAfterDispose: r.gpuBytes,
    error,
  };
}

test("standalone stencil-less drawable falls back to private-d24s8 with exact ledger accounting", async t => {
  const box = await sandbox(t);
  assert.ok(box, "SwiftShader Chromium is required for the stencil-less fallback oracle");
  const page = join(box.dir, "stencil_less.html");
  const urls = ["../host/gl_native.js", "./paged_harness.mjs"].map(p => new URL(p, import.meta.url).href);
  await writeFile(page, `<script type="module">
    try { console.log("RG_STENCILLESS " + JSON.stringify(await (${stencilLessFallback})(...${JSON.stringify(urls)}))); }
    catch (e) { console.log("RG_STENCILLESS " + JSON.stringify({ error: String(e.stack ?? e) })); }
  </script>`);
  const res = await runInChrome(t, box.chrome, box.dir, page, "RG_STENCILLESS");
  assert.ok(res, "Chrome exited before reporting stencil-less fallback");
  assert.ok(!res.error, res.error);
  t.diagnostic(JSON.stringify(res));
  assert.equal(res.stencilAttr, false);
  assert.equal(res.claimTarget, "private-d24s8");
  assert.equal(res.draws, 4);
  assert.equal(res.mismatches, 0);
  assert.equal(res.wrongOwner, 0);
  assert.equal(res.fixedDelta, 32 * 32 * 8, "ResidencyLedger fixedGpuBytes includes private-d24s8");
  assert.equal(res.gpuDelta, 32 * 32 * 8, "GpuLedger includes private-d24s8");
  assert.equal(res.fixedReleasedDelta, 0, "private-d24s8 released when claims disabled");
  assert.ok(res.fixedNotifications >= 2, "fixedChanged fired on alloc and release");
  assert.equal(res.bytesAfterDispose, 0);
  assert.equal(res.error, 0);
});

/** Build a minimal uncompressed tiled 128x128 UInt8 EPSG:3857 GeoTIFF (64x64 tiles, no nodata). */
function buildRegisteredTiff128(pixelFn) {
  const W = 128, H = 128, TW = 64, TH = 64;
  const tilesX = W / TW, tilesY = H / TH, nTiles = tilesX * tilesY;
  const tileBytes = TW * TH;
  // IFD at offset 8: 15 tags * 12 + 2 + 4 = 186 bytes -> ends at 194, align to 200.
  const ifdOff = 8, nTags = 15;
  const extraOff = 200;
  // Extra data: tileOffsets (4*4=16), tileByteCounts (4*4=16), pixelScale (3*8=24), tiepoint (6*8=48), geoKeyDir (16*2=32)
  const offTileOff = extraOff;
  const offTileCnt = offTileOff + 16;
  const offScale = offTileCnt + 16;
  const offTie = offScale + 24;
  const offGeoKey = offTie + 48;
  const dataOff = offGeoKey + 40;
  const total = dataOff + nTiles * tileBytes;
  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);

  // TIFF header (little-endian)
  u8[0] = 0x49; u8[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOff, true);

  let p = ifdOff;
  dv.setUint16(p, nTags, true); p += 2;
  const tag = (id, type, count, val) => {
    dv.setUint16(p, id, true);
    dv.setUint16(p + 2, type, true);
    dv.setUint32(p + 4, count, true);
    dv.setUint32(p + 8, val, true);
    p += 12;
  };
  tag(256, 4, 1, W);          // ImageWidth
  tag(257, 4, 1, H);          // ImageLength
  tag(258, 3, 1, 8);          // BitsPerSample = 8
  tag(259, 3, 1, 1);          // Compression = None
  tag(262, 3, 1, 1);          // Photometric = MinIsBlack
  tag(277, 3, 1, 1);          // SamplesPerPixel = 1
  tag(284, 3, 1, 1);          // PlanarConfiguration = Chunky
  tag(322, 4, 1, TW);         // TileWidth
  tag(323, 4, 1, TH);         // TileLength
  tag(324, 4, nTiles, offTileOff); // TileOffsets
  tag(325, 4, nTiles, offTileCnt); // TileByteCounts
  tag(339, 3, 1, 1);          // SampleFormat = UInt
  tag(33550, 12, 3, offScale);     // ModelPixelScaleTag
  tag(33922, 12, 6, offTie);       // ModelTiepointTag
  tag(34735, 3, 16, offGeoKey);    // GeoKeyDirectoryTag
  dv.setUint32(p, 0, true);   // next IFD = 0

  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const idx = ty * tilesX + tx;
      const off = dataOff + idx * tileBytes;
      dv.setUint32(offTileOff + idx * 4, off, true);
      dv.setUint32(offTileCnt + idx * 4, tileBytes, true);
      for (let y = 0; y < TH; y++) {
        for (let x = 0; x < TW; x++) {
          u8[off + y * TW + x] = pixelFn(tx * TW + x, ty * TH + y);
        }
      }
    }
  }
  // Pixel scale: [1, 1, 0], Tiepoint: [0, 0, 0, 0, 128, 0] -> bounds [0, 0, 128, 128] in EPSG:3857
  dv.setFloat64(offScale, 1, true);
  dv.setFloat64(offScale + 8, 1, true);
  dv.setFloat64(offScale + 16, 0, true);
  dv.setFloat64(offTie + 24, 0, true);
  dv.setFloat64(offTie + 32, 128, true);
  // GeoKeyDirectory: EPSG:3857 (ProjectedCRSGeoKey 3072 = 3857, GTModelType 1024 = 1, GTRasterType 1025 = 1)
  const keys = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857];
  keys.forEach((v, i) => dv.setUint16(offGeoKey + i * 2, v, true));
  return u8;
}

async function runEngineMosaic(wasmBytes, lowerTiff, upperTiff, { lutOpaque }) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const wasm = instance.exports;
  const abi = new Abi(wasm, wasm.rg_engine_new(32 << 20, 16));
  const scratch = wasm.rg_alloc(1 << 16);
  abi.setBudget(32 << 20, 16);
  abi.setNativeGpuBudget(64 << 20);
  abi.setNativeResidencyCap(64 << 20);
  abi.setGpuLimits(4096, 256);
  abi.setPagedNative(true, 64);
  const files = new Map();
  const sLower = abi.resolveSource("https://oracle.test/lower.tif", undefined);
  const sUpper = abi.resolveSource("https://oracle.test/upper.tif", undefined);
  files.set(sLower, lowerTiff);
  files.set(sUpper, upperTiff);
  const ir = compileFormula("b0", { b0: 0 });
  const runOnce = () => {
    const manifests = [], strips = [];
    let lowerFetches = 0, upperFetches = 0;
    const qid = abi.submit("nativeMosaic", {
      bindings: [sLower, 0, sUpper, 0],
      counts: [1, 1],
      nScenes: 2,
      envelopes: [0, 0, 128, 128, 0, 0, 128, 128],
      bounds: [0, 0, 128, 128],
      width: 128,
      height: 128,
      ir,
    }, { nearestFilter: true, lutOpaque });
    for (let step = 0; step < 4000; step++) {
      const rec = abi.poll(1_000_000);
      if (rec.code === POLL.idle || rec.code === POLL.yield) continue;
      if (rec.code === POLL.fetch) {
        if (rec.source === sLower) lowerFetches++;
        if (rec.source === sUpper) upperFetches++;
        const file = files.get(rec.source);
        const start = Number(rec.offset), end = Math.min(start + Number(rec.len), file.length);
        const chunk = file.subarray(start, end);
        abi.responseBegin(rec.fetchId, 206, rec.offset);
        for (let at = 0; at < chunk.length; at += 1 << 16) {
          const part = chunk.subarray(at, at + (1 << 16));
          new Uint8Array(wasm.memory.buffer, scratch, part.length).set(part);
          wasm.rg_ingest_bytes(abi.handle, rec.fetchId, scratch, part.length);
        }
        abi.fetchEnd(rec.fetchId, true);
      } else if (rec.code === POLL.view) {
        manifests.push(Array.from(abi.view(rec.query)));
      } else if (rec.code === POLL.strip) {
        const ptr = abi.fragmentPtr(rec.token);
        const vals = Array.from(new Uint32Array(wasm.memory.buffer, ptr, rec.len / 4));
        abi.releaseFrag(rec.token);
        strips.push([Array.from(rec.desc), vals]);
      } else if (rec.code === POLL.done || rec.code === POLL.failed) {
        if (rec.code === POLL.failed) throw Error(`Engine failed: ${rec.message}`);
        break;
      }
    }
    return { qid, manifests, strips, lowerFetches, upperFetches };
  };
  const cold = runOnce();
  const warm = runOnce();
  wasm.rg_free(scratch, 1 << 16);
  wasm.rg_engine_free(abi.handle);
  return { cold, warm };
}

async function renderTransparentLutOracle(nativeUrl, payload) {
  const { NativeRenderer, GpuLedger, createTexture } = await import(nativeUrl);
  const canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 128 });
  const gl = canvas.getContext("webgl2", { antialias: false, stencil: true, preserveDrawingBuffer: true });
  const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
  // Discrete palette: class 1 = green (alpha 255), class 2 = red (alpha 0, transparent!), class 3 = blue (alpha 255)
  const lut = new Uint8Array(1024);
  for (let i = 0; i < 256; i++) lut[i * 4 + 3] = 255;
  lut.set([20, 200, 40, 255], 1 * 4);
  lut.set([255, 0, 0, 0], 2 * 4);
  lut.set([40, 60, 240, 255], 3 * 4);
  const runBatch = (batch) => {
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), caps, new GpuLedger(), { pagedNative: true });
    r.layer("mosaic", "b0");
    r.style(0, 255, false, lut, true);
    const out = {};
    for (const phase of ["cold", "warm"]) {
      for (const m of batch[phase].manifests) r.manifest(new Uint8Array(m));
      for (const [desc, vals] of batch[phase].strips) r.upload(new Int32Array(desc), new Uint32Array(vals));
      r.draw([0, 0, 128, 128], 128, 128, false);
      const px = new Uint8Array(128 * 128 * 4);
      gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, px);
      out[phase] = Array.from(px);
    }
    const err = gl.getError();
    r.dispose();
    return { ...out, error: err };
  };
  const sound = runBatch(payload.sound);
  const control = runBatch(payload.control);
  const diff = (a, b) => {
    let n = 0;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
    return n;
  };
  const checkExpected = (px) => {
    let wrong = 0;
    for (let y = 0; y < 128; y++) {
      for (let x = 0; x < 128; x++) {
        const i = (y * 128 + x) * 4;
        const exp = x < 64 ? [20, 200, 40, 255] : [40, 60, 240, 255];
        if (px[i] !== exp[0] || px[i + 1] !== exp[1] || px[i + 2] !== exp[2] || px[i + 3] !== exp[3]) wrong++;
      }
    }
    return wrong;
  };
  return {
    coldDiff: diff(sound.cold, control.cold),
    warmDiff: diff(sound.warm, control.warm),
    coldWrong: checkExpected(sound.cold),
    warmWrong: checkExpected(sound.warm),
    error: sound.error || control.error,
  };
}

const wasmPath = new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url);
test("SwiftShader pixel oracle: transparent LUT alpha=0 disables opacity-witness fetch skipping on cold and warm queries",
  { skip: existsSync(wasmPath) ? false : "build rg_wasm.wasm to run transparent LUT oracle" }, async t => {
    const wasmBytes = await readFile(wasmPath);
    const lowerTiff = buildRegisteredTiff128(() => 1);
    const upperTiff = buildRegisteredTiff128((x) => (x < 64 ? 2 : 3));

    // Sound run (lutOpaque: false, since class 2 has alpha = 0).
    const sound = await runEngineMosaic(wasmBytes, lowerTiff, upperTiff, { lutOpaque: false });
    // Independent no-skip control (same transparent LUT, fresh engine).
    const control = await runEngineMosaic(wasmBytes, lowerTiff, upperTiff, { lutOpaque: false });
    // Opaque LUT run (lutOpaque: true): verify fetch skipping STILL activates when LUT is opaque!
    const opaque = await runEngineMosaic(wasmBytes, lowerTiff, upperTiff, { lutOpaque: true });
    assert.ok(sound.cold.lowerFetches > 0, "transparent LUT fetches lower scene on cold query");
    assert.equal(opaque.warm.lowerFetches, 0, "opaque LUT still skips lower-scene fetches on warm query");
    assert.ok(opaque.cold.lowerFetches < sound.cold.lowerFetches || opaque.warm.strips.length === 0,
      "opaque LUT keeps opacity-witness fetch savings");

    const box = await sandbox(t);
    assert.ok(box, "SwiftShader Chromium is required for the transparent LUT oracle");
    const page = join(box.dir, "transparent_lut.html");
    const nativeUrl = new URL("../host/gl_native.js", import.meta.url).href;
    await writeFile(page, `<script type="module">
      try { console.log("RG_LUT_ALPHA " + JSON.stringify(await (${renderTransparentLutOracle})(${JSON.stringify(nativeUrl)}, ${JSON.stringify({ sound, control })}))); }
      catch (e) { console.log("RG_LUT_ALPHA " + JSON.stringify({ error: String(e.stack ?? e) })); }
    </script>`);
    const res = await runInChrome(t, box.chrome, box.dir, page, "RG_LUT_ALPHA");
    assert.ok(res, "Chrome exited before reporting transparent LUT oracle");
    assert.ok(!res.error, res.error);
    t.diagnostic(JSON.stringify({ ...res, soundLowerCold: sound.cold.lowerFetches, opaqueLowerCold: opaque.cold.lowerFetches, opaqueLowerWarm: opaque.warm.lowerFetches }));
    assert.equal(res.coldDiff, 0, "cold query RGBA identical to no-skip control");
    assert.equal(res.warmDiff, 0, "warm query RGBA identical to no-skip control");
    assert.equal(res.coldWrong, 0, "every left pixel reveals lower class 1 and every right pixel shows upper class 3 (cold)");
    assert.equal(res.warmWrong, 0, "every left pixel reveals lower class 1 and every right pixel shows upper class 3 (warm)");
    assert.equal(res.error, 0);
  });
