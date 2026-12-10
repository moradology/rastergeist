// Paged native sampling (Manifest v4, issue #68 PR 2): the production shaders and the page-pool
// executor against CPU references, in headless Chromium on SwiftShader.
//
//  * Renderer oracles: a NativeRenderer on a real WebGL2 context executes hand-built Manifest v4
//    streams (js/tests/paged_harness.mjs plays the ledger) and every frame is compared, pixel by
//    pixel, with what the fixture says each fragment must resolve:
//      1. seam        all pages resident, level pinned: x1 and x8, nearest and bilinear, across
//                     every page corner, tile seam, raster edge and a nodata hole
//      2. atlas       bit-identical frames whatever the atlas shape (a = 0, 1, 2)
//      3. frontier    strip by strip: rows below a page's ready rows come from the root level,
//                     and no data pixel ever shows the background
//      4. nodata      a fine nodata hole over a valid overview stays nodata at every step
//      6. one draw    every frame is one data-pass draw, also across three world copies
//  * End to end: the built worker and WASM engine stream seam_3857.tif with `pagedNative`; the
//    frames match the source texels, are bit-identical between MAX_ARRAY_TEXTURE_LAYERS 2048 and
//    4 (a caps override), draw once per frame, and the ledger's bytes equal the GL ledger's.
//  (Oracle 5, MapLibre opacity, lives in maplibre_layer.test.mjs.)
// Run: node --test js/tests/paged_sampling.test.mjs
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { glob, mkdtemp, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import test from "node:test";
import { acquireChromeLock } from "./chrome_lock.mjs";

// ---- In the page: renderer oracles ---------------------------------------------------------

async function rendererOracles(nativeUrl, harnessUrl) {
  const { NativeRenderer, GpuLedger, createTexture } = await import(nativeUrl);
  const { PagedFixture, rampBin } = await import(harnessUrl);
  const ORIGIN = [1200000, 5400000], RES = 10, WORLD = 2 * Math.PI * 6378137;
  const GRAY = Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : i >> 2));
  // A 4 x 4 nodata hole inside one fine page, over a fully valid overview.
  const hole = (x, y) => x >= 36 && x < 40 && y >= 18 && y < 22;
  // Values sit on bin centres (k + .5), so a texel centre can never straddle a ramp bin.
  const fine = (x, y) => (hole(x, y) ? null : 0.5 + 2 * x + y);
  const root = (x, y) => 200.5 + ((3 * x + 5 * y) % 50);
  const pyramid = (tile) => [
    { ifd: 0, dims: [64, 64], tile: [tile, tile], value: fine },
    { ifd: 1, dims: [32, 32], tile: [32, 32], value: root },
  ];
  const fixture = (options = {}) => new PagedFixture({ levels: pyramid(options.tile ?? 32), pageLog2: 4, atlasLog2: 1,
    origin: ORIGIN, res: RES, ...options });

  function open(W, H) {
    const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false, preserveDrawingBuffer: true });
    const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
    const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), caps, undefined, { pagedNative: true });
    r.layer("oracle", "b0", false);
    return { gl, r, caps, W, H };
  }
  // `m` screen pixels per reference texel, texel (x0, y0) at the top-left corner of the view.
  function shoot(ctx, { m, x0, y0, bilinear, fixedLevel = -1, bounds = null }) {
    const { gl, r, W, H } = ctx;
    r.style(0, 255, bilinear, GRAY, false);
    r.fixedLevel = fixedLevel;
    bounds ??= [ORIGIN[0] + x0 * RES, ORIGIN[1] - (y0 + H / m) * RES, ORIGIN[0] + (x0 + W / m) * RES, ORIGIN[1] - y0 * RES];
    const frame = r.draw(bounds, W, H, false, true);
    const px = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return { px, draws: frame.draws, instances: frame.instances, scenesDrawn: frame.scenesDrawn, error: gl.getError() };
  }
  const BG = [11, 15, 23];
  const isBg = (px, o) => px[o] === BG[0] && px[o + 1] === BG[1] && px[o + 2] === BG[2];
  // Compare a frame with the fixture's reference. `exact`: differing pixels allowed to be 0 only.
  function compare(ctx, f, view, shot) {
    const { W, H } = ctx, { m, x0, y0, bilinear, fixedLevel = -1 } = view, px = shot.px;
    const out = { pixels: W * H, data: 0, fineData: 0, rootData: 0, nodata: 0, background: 0, off1: 0, bad: 0, bgFlash: 0,
      holeRoot: 0, first: null, draws: shot.draws, error: shot.error };
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        const q = [x0 + (i + 0.5) / m, y0 + (j + 0.5) / m], o = 4 * ((H - 1 - j) * W + i);
        const inside = q[0] > 0 && q[0] < 64 && q[1] > 0 && q[1] < 64;
        const want = inside ? f.resolve(q, { bilinear, fixedLevel }) : { state: "outside" };
        let diff;
        if (want.state === "value") {
          out.data++;
          if (want.level === 0) out.fineData++; else out.rootData++;
          if (isBg(px, o)) out.bgFlash++;
          const bin = rampBin(want.value, 0, 255);
          diff = px[o + 1] === px[o] && px[o + 2] === px[o] && px[o + 3] === 255 ? Math.abs(px[o] - bin) : 999;
          // A data pixel inside the hole would be the overview showing through fine nodata.
          if (hole(Math.floor(q[0]), Math.floor(q[1])) && want.level !== 0 && f.texel(0, Math.floor(q[0]), Math.floor(q[1])) !== "absent") out.holeRoot++;
        } else {
          if (want.state === "nodata") out.nodata++; else out.background++;
          diff = isBg(px, o) && px[o + 3] === 255 ? 0 : 999;
        }
        if (diff === 1) out.off1++;
        else if (diff > 1) {
          out.bad++;
          out.first ??= { i, j, q, got: Array.from(px.subarray(o, o + 4)), want };
        }
      }
    }
    return out;
  }
  const install = (ctx, f, options) => ctx.r.manifest(f.manifest(options));
  const streamAll = (ctx, f, l, rows = Infinity) => {
    for (const [tx, ty] of f.tiles(l)) {
      const h = f.tileRect(l, tx, ty)[3] - f.tileRect(l, tx, ty)[1];
      for (let start = 0; start < h; start += Math.min(rows, h)) ctx.r.upload(...f.strip(l, tx, ty, start, rows));
    }
  };
  const result = {};

  // ---- 1. Seam oracle: every page corner, tile seam and raster edge, level pinned ----------
  {
    const small = open(96, 96), large = open(544, 544), views = {};
    for (const [name, ctx, view] of [["x1", small, { m: 1, x0: -16, y0: -16 }], ["x8", large, { m: 8, x0: -2, y0: -2 }]]) {
      const f = fixture();
      install(ctx, f);
      streamAll(ctx, f, 1);
      streamAll(ctx, f, 0);
      for (const [mode, options] of [["nearest", { bilinear: false, fixedLevel: 0 }], ["bilinear", { bilinear: true, fixedLevel: 0 }],
        ["rootBilinear", { bilinear: true, fixedLevel: 1 }], ["walk", { bilinear: true }]]) {
        const v = { ...view, ...options };
        views[name + "." + mode] = compare(ctx, f, v, shoot(ctx, v));
      }
      views[name + ".divergences"] = ctx.r.pagedStats.divergences;
      views[name + ".pool"] = ctx.r.pagedStats.pool;
    }
    result.seam = views;
    result.caps = { pagedNative: small.caps.pagedNative, pagedReason: small.caps.pagedReason,
      maxArrayTextureLayers: small.caps.maxArrayTextureLayers, max3dTextureSize: small.caps.max3dTextureSize };
    small.r.dispose();
    large.r.dispose();
    result.disposed = [small.r.gpuBytes - small.r.drawableBytes, large.r.gpuBytes - large.r.drawableBytes];
  }

  // ---- 2. Atlas oracle: the same frames whatever the atlas shape ---------------------------
  {
    const ctx = open(288, 288), shapes = [0, 1, 2], frames = [], pools = [];
    const views = [{ m: 4, x0: -4, y0: -4, bilinear: true }, { m: 1, x0: -100, y0: -90, bilinear: true },
      { m: 0.37, x0: -300, y0: -280, bilinear: true }, { m: 2.6, x0: 7.3, y0: 3.1, bilinear: false }];
    for (const atlasLog2 of shapes) {
      const f = fixture({ atlasLog2, tile: 24 }), shots = [];
      install(ctx, f);
      pools.push(ctx.r.pagedStats.pool);
      const take = () => { for (const v of views) shots.push(shoot(ctx, v).px); };
      streamAll(ctx, f, 1);
      take();
      // Half of every fine tile, then the rest: frontier states are atlas independent too.
      for (const [tx, ty] of f.tiles(0)) ctx.r.upload(...f.strip(0, tx, ty, 0, 9));
      take();
      streamAll(ctx, f, 0);
      take();
      frames.push(shots);
    }
    let differing = 0, compared = 0, nonBackground = 0;
    for (let s = 1; s < frames.length; s++) {
      frames[s].forEach((px, k) => {
        for (let o = 0; o < px.length; o++) if (px[o] !== frames[0][k][o]) differing++;
        compared += px.length;
      });
    }
    for (const px of frames[0]) for (let o = 0; o < px.length; o += 4) if (!isBg(px, o)) nonBackground++;
    result.atlas = { shapes: pools, frames: frames[0].length, compared, differing, nonBackground, error: ctx.gl.getError() };
    ctx.r.dispose();
  }

  // ---- 3 + 4. Row frontier, absent vs nodata: strip by strip -------------------------------
  {
    // 24-texel tiles over 16-texel pages: pages are shared by up to four tiles, so a page's
    // ready rows wait for every tile above the frontier.
    const ctx = open(288, 288), f = fixture({ tile: 24 }), steps = [];
    const view = { m: 4, x0: -4, y0: -4 };
    install(ctx, f);
    const step = (label) => {
      const nearest = compare(ctx, f, { ...view, bilinear: false }, shoot(ctx, { ...view, bilinear: false }));
      const bilinear = compare(ctx, f, { ...view, bilinear: true }, shoot(ctx, { ...view, bilinear: true }));
      steps.push({ label, fine: nearest.fineData, root: nearest.rootData, nodata: nearest.nodata, bad: nearest.bad + bilinear.bad,
        off1: nearest.off1, bilinearOff1: bilinear.off1, bgFlash: nearest.bgFlash + bilinear.bgFlash,
        holeRoot: nearest.holeRoot + bilinear.holeRoot, draws: [nearest.draws, bilinear.draws],
        first: nearest.first ?? bilinear.first, error: nearest.error || bilinear.error });
    };
    step("empty");
    streamAll(ctx, f, 1);
    step("root");
    const tiles = f.tiles(0);
    for (let start = 0; start < 24; start += 5) {
      for (const [tx, ty] of tiles) {
        const h = f.tileRect(0, tx, ty)[3] - f.tileRect(0, tx, ty)[1];
        if (start >= h) continue;
        ctx.r.upload(...f.strip(0, tx, ty, start, 5));
        step(`tile ${tx},${ty} rows ${start}..`);
      }
    }
    result.frontier = { steps, divergences: ctx.r.pagedStats.divergences, segments: ctx.r.pagedStats.stripSegments,
      skipped: ctx.r.pagedStats.segmentsSkipped, flushes: ctx.r.pagedStats.ptFlushes };
    ctx.r.dispose();
  }

  // ---- 6. One draw, three world copies -----------------------------------------------------
  {
    // The raster spans a quarter of the world; the view spans three worlds at 256 px each.
    const W = 768, H = 256, ctx = open(W, H), res = WORLD / 256;
    const f = new PagedFixture({ levels: pyramid(32), pageLog2: 4, atlasLog2: 1, origin: [-32 * res, 32 * res], res });
    install(ctx, f);
    streamAll(ctx, f, 1);
    streamAll(ctx, f, 0);
    const shot = shoot(ctx, { bilinear: false, bounds: [-1.5 * WORLD, -0.5 * WORLD, 1.5 * WORLD, 0.5 * WORLD] });
    let mismatched = 0, data = 0;
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < 256; i++) {
        const a = 4 * (j * W + i);
        if (!isBg(shot.px, a)) data++;
        for (const copy of [1, 2]) for (let c = 0; c < 4; c++) if (shot.px[a + c] !== shot.px[a + 4 * 256 * copy + c]) mismatched++;
      }
    }
    result.copies = { draws: shot.draws, instances: shot.instances, scenesDrawn: shot.scenesDrawn, data, mismatched, error: shot.error };
    ctx.r.dispose();
  }
  return result;
}

// ---- In the page: the built worker and WASM engine, end to end -------------------------------

// seam_3857.tif: 64 x 64 uint16, 32 x 32 tiles, a 2x overview. Sample (x, y) = 1 + x + 2y, nodata
// at (31, 31); its top-left corner is (1000, 2000) at one metre per texel.
async function endToEnd(makeWorker, compileFormula, fixtureUrl) {
  async function session(pagedNative) {
    const canvas = document.body.appendChild(document.createElement("canvas"));
    const worker = makeWorker(), waiters = new Map();
    let failure;
    worker.onmessage = ({ data }) => {
      if (data.type === "error") {
        failure = Error(data.message);
        for (const { reject } of waiters.values()) reject(failure);
      }
      waiters.get(data.type)?.resolve(data);
    };
    worker.onerror = (e) => { failure = Error(e.message); for (const { reject } of waiters.values()) reject(failure); };
    const receive = (type, action) => new Promise((resolve, reject) => {
      if (failure) return reject(failure);
      const timer = setTimeout(() => reject(Error("Timed out waiting for " + type)), 30000);
      waiters.set(type, { resolve: (v) => { clearTimeout(timer); waiters.delete(type); resolve(v); }, reject });
      action();
    });
    const send = (type, payload = {}) => worker.postMessage({ type, ...payload });
    const offscreen = canvas.transferControlToOffscreen();
    const init = { type: "init", canvas: offscreen, testHooks: true };
    if (pagedNative) init.pagedNative = pagedNative;
    const ready = await receive("ready", () => worker.postMessage(init, [offscreen]));
    const query = { sources: [fixtureUrl], irBytes: compileFormula("b0", { b0: 0 }), vmin: 0, vmax: 255, rampKind: 0,
      arenaBytes: 1 << 24, mesh: false, slowMo: "off" };
    return {
      ready,
      async render(view) {
        const done = await receive("done", () => send("nativeTiles3857", { ...query, ...view }));
        for (let i = 0; ; i++) {
          const frame = await receive("pixels", () => send("readPixels"));
          if (frame.glError) throw Error("GL error " + frame.glError);
          const taps = frame.counters?.maxTaps;
          if ((taps === undefined || taps === 24) && frame.width === view.width) return { done, frame };
          if (i > 100) throw Error("The renderer did not return to full quality");
          await new Promise((resolve) => setTimeout(resolve, 50));
        }
      },
      close() { worker.terminate(); canvas.remove(); },
    };
  }
  // The source texel under a point, and the renormalised bilinear over valid texels.
  const sample = (x, y) => (x < 0 || y < 0 || x > 63 || y > 63 || (x === 31 && y === 31) ? null : 1 + x + 2 * y);
  const reference = (u, v, bilinear) => {
    if (!(u > 0 && u < 64 && v > 0 && v < 64)) return null;
    const own = sample(Math.floor(u), Math.floor(v));
    if (own === null || !bilinear) return own;
    const x0 = Math.floor(u - 0.5), y0 = Math.floor(v - 0.5);
    let sum = 0, weight = 0;
    for (const x of [x0, x0 + 1]) for (const y of [y0, y0 + 1]) {
      const s = sample(x, y);
      if (s === null) continue;
      const w = (1 - Math.abs(x + 0.5 - u)) * (1 - Math.abs(y + 0.5 - v));
      sum += w * s;
      weight += w;
    }
    return sum / weight;
  };
  const VIEWS = {
    x1: { bounds: [992, 1928, 1072, 2008], width: 80, height: 80, texel: 1 },
    x8: { bounds: [1016, 1952, 1048, 1984], width: 256, height: 256, texel: 8 },
  };
  // Pixels whose colour differs from the source by more than `tolerance` ramp bins.
  function check(frame, view, bilinear, tolerance) {
    const { width: W, height: H, texel } = view, px = frame.pixels;
    let bad = 0, off1 = 0, data = 0, nodata = 0, first = null;
    for (let py = 0; py < H; py++) {
      for (let x = 0; x < W; x++) {
        const u = frame.bounds[0] - 1000 + (x + 0.5) / texel, v = 2000 - frame.bounds[3] + (H - py - 0.5) / texel;
        const value = reference(u, v, bilinear), o = 4 * (py * W + x);
        const want = value === null ? [11, 15, 23] : Array(3).fill(Math.trunc(Math.max(0, Math.min(255, value))));
        if (value === null) { if (u > 0 && u < 64 && v > 0 && v < 64) nodata++; } else data++;
        const diff = Math.max(...want.map((c, i) => Math.abs(px[o + i] - c)));
        if (diff > (value === null ? 0 : tolerance) || px[o + 3] !== 255) { bad++; first ??= { x, py, got: Array.from(px.subarray(o, o + 4)), want }; }
        else if (diff === 1) off1++;
      }
    }
    return { bad, off1, data, nodata, first };
  }
  const CONFIGS = { v3: false, a0: { pageSize: 16 }, a1: { pageSize: 16, maxArrayTextureLayers: 4 }, auto: true };
  const out = { configs: {}, atlasDiffs: 0, atlasCompared: 0, v3Diffs: 0 }, frames = {};
  for (const [name, pagedNative] of Object.entries(CONFIGS)) {
    const s = await session(pagedNative), record = { capabilities: { pagedNative: s.ready.capabilities.pagedNative,
      maxArrayTextureLayers: s.ready.capabilities.maxArrayTextureLayers }, views: {} };
    frames[name] = {};
    for (const [viewName, view] of Object.entries(VIEWS)) {
      for (const resample of [0, 1]) {
        const { done, frame } = await s.render({ bounds: view.bounds, width: view.width, height: view.height, resample });
        const c = frame.counters, key = viewName + (resample ? ".bilinear" : ".nearest");
        frames[name][key] = frame.pixels;
        record.views[key] = { ...check(frame, view, Boolean(resample), resample && view.texel > 1 ? 1 : 0),
          draws: c.draws, instances: c.instances, scenesDrawn: c.scenesDrawn, resident: c.resident, gpuBytes: c.gpuBytes,
          ledgerGpuBytes: c.pagedLedger?.gpuBytes ?? null, ledger: c.pagedLedger, paged: c.paged, strips: done.proof?.strips };
      }
    }
    // A warm pan by a quarter texel: nothing is fetched or uploaded again.
    const pan = await s.render({ bounds: [1016.25, 1952, 1048.25, 1984], width: 256, height: 256, resample: 1 });
    record.pan = { httpGets: pan.done.httpGets, rows: pan.done.proof?.rows, frags: pan.done.fragsEmitted, draws: pan.frame.counters.draws,
      gpuBytes: pan.frame.counters.gpuBytes, ledgerGpuBytes: pan.frame.counters.pagedLedger?.gpuBytes ?? null,
      divergences: pan.frame.counters.paged?.divergences ?? null, ...check(pan.frame, VIEWS.x8, true, 1) };
    out.configs[name] = record;
    s.close();
  }
  for (const key of Object.keys(frames.a0)) {
    const a = frames.a0[key], b = frames.a1[key], c = frames.v3[key];
    for (let o = 0; o < a.length; o++) {
      if (a[o] !== b[o]) out.atlasDiffs++;
      if (Math.abs(a[o] - c[o]) > 1) out.v3Diffs++;
    }
    out.atlasCompared += a.length;
  }
  return out;
}

// ---- Node side -------------------------------------------------------------------------------

async function findChrome() {
  const shells = process.platform === "darwin" ? await Array.fromAsync(glob(join(homedir(),
    "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))) : [];
  return process.env.CHROME_BIN ?? [...shells.sort().reverse(), "/usr/bin/google-chrome", "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
}

// Run `page` (a file) in headless Chrome on SwiftShader and return the JSON it logs after `tag`.
async function runInChrome(t, chrome, dir, page, tag) {
  const processFlags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
  const browser = spawn(chrome, ["--headless", "--no-sandbox", ...processFlags, "--disable-gpu-compositing", "--use-gl=angle",
    "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files", "--enable-logging=stderr",
    "--disable-background-networking", "--disable-dev-shm-usage", "--user-data-dir=" + join(dir, "profile"),
    pathToFileURL(page).href], { stdio: ["ignore", "ignore", "pipe"] });
  const closed = new Promise((resolve) => browser.once("close", resolve));
  t.after(async () => { browser.kill(); await closed; });
  const pattern = new RegExp(tag + " (\\{.*\\})\", source:");
  for await (const line of createInterface({ input: browser.stderr })) {
    const match = line.match(pattern);
    if (match) return JSON.parse(match[1]);
  }
  return null;
}

async function sandbox(t) {
  const chrome = await findChrome();
  if (!chrome) return null;
  const release = await acquireChromeLock();
  const dir = await mkdtemp(join(tmpdir(), "rg-paged-"));
  t.after(async () => {
    await rm(dir, { recursive: true, force: true, maxRetries: 4 });
    await release();
  });
  return { chrome, dir };
}

test("SwiftShader paged oracles: seams, atlas shapes, row frontier, absent vs nodata, one draw", { timeout: 180000 }, async (t) => {
  const box = await sandbox(t);
  if (!box) return t.skip("Set CHROME_BIN to run the WebGL2 paged sampling oracles");
  const nativeUrl = new URL("../host/gl_native.js", import.meta.url).href;
  const harnessUrl = new URL("./paged_harness.mjs", import.meta.url).href;
  const page = join(box.dir, "oracles.html");
  await writeFile(page, `<script type="module">
    try {
      const result = await (${rendererOracles.toString()})(${JSON.stringify(nativeUrl)}, ${JSON.stringify(harnessUrl)});
      console.log("RG_PAGED_ORACLES " + JSON.stringify(result));
    } catch (err) {
      console.log("RG_PAGED_ORACLES " + JSON.stringify({ error: String(err.stack ?? err) }));
    }
  </script>`);
  const result = await runInChrome(t, box.chrome, box.dir, page, "RG_PAGED_ORACLES");
  assert.ok(result, "Chrome exited before reporting the paged oracles");
  assert.ok(!result.error, result.error);
  assert.equal(result.caps.pagedNative, true, "the page pool probe passed on real WebGL2: " + result.caps.pagedReason);
  assert.ok(result.caps.maxArrayTextureLayers >= 256);

  await t.test("1. seam oracle: x1 and x8 across every page corner, 0 differences at texel centres", () => {
    const s = result.seam;
    t.diagnostic("seam " + JSON.stringify(Object.fromEntries(Object.entries(s).filter(([k]) => k.includes(".") && !k.endsWith("pool"))
      .map(([k, v]) => [k, typeof v === "object" ? { data: v.data, nodata: v.nodata, off1: v.off1, bad: v.bad, draws: v.draws } : v]))));
    for (const name of ["x1", "x8"]) {
      for (const mode of ["nearest", "bilinear", "rootBilinear", "walk"]) {
        const v = s[`${name}.${mode}`];
        assert.equal(v.error, 0, `${name}.${mode}: no GL error`);
        assert.equal(v.bad, 0, `${name}.${mode}: every pixel within one ramp bin of the CPU reference: ${JSON.stringify(v.first)}`);
        assert.equal(v.bgFlash, 0, `${name}.${mode}: no data pixel shows the background`);
        assert.equal(v.draws, 1, `${name}.${mode}: one draw`);
        assert.ok(v.data > 0 && v.background > 0, `${name}.${mode}: the view shows data and its surroundings`);
      }
      // Nearest sampling is exact at any magnification; x1 puts every pixel on a texel centre.
      assert.equal(s[`${name}.nearest`].off1, 0, `${name}: nearest sampling is exact`);
      assert.equal(s[`${name}.divergences`], 0);
      assert.deepEqual(s[`${name}.pool`], { pageSize: 16, atlas: 2, layers: 5, slots: 20, used: 20, parked: 0, rgba: false });
    }
    assert.equal(s["x1.bilinear"].off1 + s["x1.rootBilinear"].off1 + s["x1.walk"].off1, 0, "0 differences at texel centres");
    assert.equal(s["x1.nearest"].data, 64 * 64 - 16);
    assert.equal(s["x1.nearest"].nodata, 16, "the nodata hole stays nodata");
    assert.equal(s["x8.nearest"].nodata, 16 * 64);
    assert.deepEqual(result.disposed, [0, 0], "dispose releases every GPU byte the renderer accounted");
  });

  await t.test("2. atlas oracle: frames are bit-identical for one, four and sixteen pages per layer", () => {
    const a = result.atlas;
    t.diagnostic("atlas " + JSON.stringify(a));
    assert.equal(a.error, 0);
    assert.deepEqual(a.shapes.map((p) => [p.atlas, p.layers]), [[1, 20], [2, 5], [4, 2]]);
    assert.equal(a.frames, 12, "four views at three streaming states");
    assert.ok(a.nonBackground > 100000, "the compared frames show data");
    assert.equal(a.differing, 0, `${a.differing} of ${a.compared} bytes differ between atlas shapes`);
  });

  await t.test("3. row-frontier oracle: rows below a page's ready rows render from the root, never the background", () => {
    const steps = result.frontier.steps;
    t.diagnostic(`frontier: ${steps.length} steps, fine pixels ${steps.map((s) => s.fine).join(" ")}`);
    assert.equal(steps[0].fine + steps[0].root, 0, "nothing resident: only the background");
    assert.equal(steps[1].root, 256 * 256, "the root level alone covers the raster");
    let fine = 0;
    for (const s of steps) {
      assert.equal(s.error, 0, s.label);
      assert.equal(s.bad, 0, `${s.label}: ${JSON.stringify(s.first)}`);
      assert.equal(s.off1, 0, `${s.label}: nearest sampling is exact`);
      assert.equal(s.bgFlash, 0, `${s.label}: a data pixel showed the background`);
      assert.deepEqual(s.draws, [1, 1], `${s.label}: one draw per frame`);
      assert.ok(s.fine >= fine, `${s.label}: the fine frontier only advances`);
      fine = s.fine;
    }
    const mixed = steps.filter((s) => s.fine > 0 && s.root > 0);
    assert.ok(mixed.length >= 10, "many frames show arrived fine rows above root fallback");
    const last = steps.at(-1);
    assert.equal(last.root, 0, "the finished view shows no root texel");
    assert.equal(last.fine, 16 * (64 * 64 - 16));
    assert.equal(result.frontier.divergences, 0);
  });

  await t.test("4. absent vs nodata: a fine nodata hole over a valid overview stays nodata at every step", () => {
    const steps = result.frontier.steps;
    for (const s of steps) assert.equal(s.holeRoot, 0, `${s.label}: the overview showed through fine nodata`);
    // Before the hole's rows arrive its pixels are absent (root colour); afterwards they are nodata.
    assert.equal(steps[1].nodata, 0, "with only the root resident the hole's pixels show the overview");
    assert.ok(steps.some((s) => s.nodata > 0 && s.nodata < 16 * 16), "the hole appears row by row with the frontier");
    assert.equal(steps.at(-1).nodata, 16 * 16, "the arrived hole is nodata: background, not overview");
  });

  await t.test("6. one data-pass draw per frame, whatever the world copies", () => {
    const c = result.copies;
    t.diagnostic("copies " + JSON.stringify(c));
    assert.equal(c.error, 0);
    assert.deepEqual([c.draws, c.instances, c.scenesDrawn], [1, 3, 1], "three world copies are three instances of one draw");
    assert.ok(c.data > 3000, "each copy shows the raster");
    assert.equal(c.mismatched, 0, "the copies are pixel-identical");
  });
});

const worker = new URL("../../dist/host/worker.js", import.meta.url);
test("SwiftShader end to end: the worker and WASM engine stream seam_3857.tif through the page pool",
  { timeout: 180000, skip: existsSync(worker) ? false : "run scripts/build-pages.sh to build dist/" }, async (t) => {
    const box = await sandbox(t);
    if (!box) return t.skip("Set CHROME_BIN to run the WebGL2 paged sampling oracles");
    // File URLs keep the test offline: give the built worker HTTP range and MIME semantics.
    await writeFile(join(box.dir, "worker.js"), `
      const localFetch = self.fetch.bind(self);
      self.fetch = async (url, opts) => {
        const file = await localFetch(url, { signal: opts?.signal });
        if (!opts?.headers?.Range) return new Response(await file.arrayBuffer(), { headers: { "Content-Type": "application/wasm" } });
        const bytes = new Uint8Array(await file.arrayBuffer());
        const [, first, last] = opts.headers.Range.match(/bytes=(\\d+)-(\\d+)/);
        const end = Math.min(Number(last) + 1, bytes.length);
        return new Response(bytes.subarray(Number(first), end), { status: 206,
          headers: { "Content-Range": "bytes " + first + "-" + (end - 1) + "/" + bytes.length } });
      };
      import ${JSON.stringify(worker.href)};
    `);
    const page = join(box.dir, "e2e.html");
    await writeFile(page, `<script type="module">
      try {
        const { compileFormula } = await import(${JSON.stringify(new URL("./expr.js", worker).href)});
        const result = await (${endToEnd.toString()})(() => new Worker("./worker.js", { type: "module" }), compileFormula,
          ${JSON.stringify(new URL("../demo/fixtures/seam_3857.tif", import.meta.url).href)});
        console.log("RG_PAGED_E2E " + JSON.stringify(result));
      } catch (err) {
        console.log("RG_PAGED_E2E " + JSON.stringify({ error: String(err.stack ?? err) }));
      }
    </script>`);
    const result = await runInChrome(t, box.chrome, box.dir, page, "RG_PAGED_E2E");
    assert.ok(result, "Chrome exited before reporting the end-to-end run");
    assert.ok(!result.error, result.error);
    const { v3, a0, a1, auto } = result.configs;
    const brief = (c) => Object.fromEntries(Object.entries(c.views).map(([k, v]) => [k,
      { draws: v.draws, bad: v.bad, off1: v.off1, gpuBytes: v.gpuBytes, ledger: v.ledgerGpuBytes, pool: v.paged?.pool ?? null }]));
    t.diagnostic("v3 " + JSON.stringify(brief(v3)));
    t.diagnostic("v4 L_max=2048 " + JSON.stringify(brief(a0)));
    t.diagnostic("v4 L_max=4 " + JSON.stringify(brief(a1)));
    t.diagnostic("v4 default page size " + JSON.stringify(brief(auto)));
    for (const [name, config] of Object.entries({ a0, a1, auto })) {
      assert.equal(config.capabilities.pagedNative, true, name + ": the probe verified the pool");
      for (const [key, v] of Object.entries(config.views)) {
        const where = `${name} ${key}`;
        assert.equal(v.bad, 0, `${where}: pixels differ from the source texels: ${JSON.stringify(v.first)}`);
        // One draw, or none when the unchanged camera re-presents the pan cache ring.
        assert.ok(v.draws <= 1 && v.scenesDrawn === v.draws, `${where}: at most one data-pass draw per frame (${v.draws})`);
        assert.equal(v.resident, 0, `${where}: no per-tile texture`);
        assert.equal(v.paged.divergences, 0, `${where}: host and ledger never diverged`);
        assert.equal(v.gpuBytes, v.ledgerGpuBytes, `${where}: the ledger's bytes equal the GL ledger's, to the byte`);
        assert.equal(v.ledger.streaming, 0, `${where}: a finished view leaves nothing streaming`);
        assert.equal(v.ledger.overflows, 0, where);
        assert.equal(v.paged.pool.used, v.ledger.resident, `${where}: both sides count the same resident pages`);
        if (key.startsWith("x1")) assert.equal(v.off1, 0, `${where}: 0 differences at texel centres`);
        if (key.endsWith("nearest")) assert.equal(v.off1, 0, `${where}: nearest sampling is exact`);
      }
      assert.equal(Math.max(...Object.values(config.views).map((v) => v.draws)), 1, name + ": a shaded frame is exactly one draw");
      assert.deepEqual([config.pan.httpGets, config.pan.frags, config.pan.rows], [0, 0, 0], name + ": a warm pan streams nothing");
      assert.deepEqual([config.pan.bad, config.pan.divergences], [0, 0], name + ": the panned frame");
      assert.ok(config.pan.draws <= 1, name + ": the panned frame draws at most once");
      assert.equal(config.pan.gpuBytes, config.pan.ledgerGpuBytes, name + ": bytes agree after the pan");
    }
    // The forced page size and the caps override reach the ledger: different atlas, same pixels.
    assert.equal(a0.views["x8.bilinear"].paged.pool.pageSize, 16);
    assert.equal(a0.views["x8.bilinear"].paged.pool.atlas, 1, "L_max = 2048: one page per layer");
    assert.ok(a1.views["x8.bilinear"].paged.pool.atlas > 1 && a1.views["x8.bilinear"].paged.pool.layers <= 4, "L_max = 4: an atlas per layer");
    assert.equal(result.atlasDiffs, 0, `${result.atlasDiffs} of ${result.atlasCompared} bytes differ between L_max = 2048 and L_max = 4`);
    assert.ok(result.atlasCompared > 500000);
    // The per-tile path still renders the same source: it stays the default, and a client
    // that did not ask for the pool does not even probe it.
    assert.equal(v3.capabilities.pagedNative, false);
    for (const [key, v] of Object.entries(v3.views)) {
      assert.equal(v.bad, 0, `v3 ${key}: ${JSON.stringify(v.first)}`);
      assert.equal(v.paged, null, "v3: no paged executor");
      assert.ok(v.resident >= 1);
    }
    assert.equal(result.v3Diffs, 0, "v3 and v4 frames agree within one ramp bin everywhere");
    const v3Draws = Math.max(...Object.values(v3.views).map((v) => v.draws));
    t.diagnostic(`data-pass draws of a shaded frame: v3 ${v3Draws} (four fine tiles and the underlay), v4 1`);
    assert.ok(v3Draws > 1, "the per-tile path draws once per tile; the paged view collapses them into one draw");
  });
