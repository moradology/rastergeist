// Scalar mosaics whose scenes carry their own scale and offset, drawn by the shipped worker and
// WASM, standalone and in a MapLibre layer. Pixels, readouts and statistics are compared with
// values computed here from the scene geometry alone.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import http from "node:http";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createDemoServer } from "../demo/server.mjs";
import { runInChrome, sandbox } from "./swiftshader.mjs";

const SIZE = 256, TILE = 64, LEVELS = 3, COLLAR = 64;
// The upper scenes hide a collar of COLLAR texels: with an alpha band, or ("N") with nodata,
// which keeps the bands eligible for GPU expressions. "fine" lies on another grid than "lower".
const FILES = {
  lower: { left: 0, top: 256, pixel: 1, base: 10 },
  upper: { left: 0, top: 256, pixel: 1, base: 400, collar: COLLAR },
  fine: { left: 20.25, top: 250.5, pixel: .75, base: 400, collar: COLLAR },
};
for (const name of ["lower", "fine"]) FILES[name + "N"] = { ...FILES[name], nodata: true };

/** A tiled Float32 EPSG:3857 pyramid of `base + x + 2 * depth` metres: a plane averages to itself in every overview. */
function pyramid({ left, top, pixel, base, collar = 0, nodata }) {
  const bands = nodata ? 1 : 2, tileBytes = TILE * TILE * 4 * bands;
  const counts = Array.from({ length: LEVELS }, (_, l) => (SIZE / TILE >> l) ** 2);
  const ifdBytes = 2 + 16 * 12 + 4 + 72 + 32;
  const heads = counts.map((n) => ifdBytes + (n > 1 ? 8 * n : 0));
  let data = Math.ceil((8 + heads.reduce((a, b) => a + b)) / 8) * 8, at = 8;
  const file = new Uint8Array(data + counts.reduce((a, b) => a + b) * tileBytes), view = new DataView(file.buffer);
  view.setUint32(0, 0x002a4949, true);
  view.setUint32(4, 8, true);
  for (let l = 0; l < LEVELS; l++) {
    const n = counts[l], size = SIZE >> l, step = pixel * (1 << l), extra = at + 2 + 16 * 12 + 4, tiles = extra + 104;
    let p = at + 2;
    const tag = (id, type, count, value) => {
      view.setUint16(p, id, true);
      view.setUint16(p + 2, type, true);
      view.setUint32(p + 4, count, true);
      view.setUint32(p + 8, value, true);
      p += 12;
    };
    const each = (value) => bands === 1 ? value : value | value << 16;
    view.setUint16(at, 16, true);
    tag(254, 4, 1, l ? 1 : 0);
    for (const [id, count, value] of [[256, 1, size], [257, 1, size], [258, bands, each(32)], [259, 1, 1], [262, 1, 1],
      [277, 1, bands], [322, 1, TILE], [323, 1, TILE]]) tag(id, 3, count, value);
    tag(324, 4, n, n > 1 ? tiles : data);
    tag(325, 4, n, n > 1 ? tiles + 4 * n : tileBytes);
    if (!nodata) tag(338, 3, 1, 2);
    tag(339, 3, bands, each(3));
    tag(33550, 12, 3, extra);
    tag(33922, 12, 6, extra + 24);
    tag(34735, 3, 16, extra + 72);
    if (nodata) tag(42113, 2, 3, 0x312d); // "-1"
    at += heads[l];
    view.setUint32(p, l + 1 < LEVELS ? at : 0, true);
    [step, step, 0, 0, 0, 0, left, top, 0].forEach((v, i) => view.setFloat64(extra + 8 * i, v, true));
    [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857].forEach((v, i) => view.setUint16(extra + 72 + 2 * i, v, true));
    for (let t = 0; t < n; t++) {
      if (n > 1) {
        view.setUint32(tiles + 4 * t, data, true);
        view.setUint32(tiles + 4 * (n + t), tileBytes, true);
      }
      const across = size / TILE, x0 = (t % across) * TILE, y0 = Math.floor(t / across) * TILE;
      for (let y = y0; y < y0 + TILE; y++)
        for (let x = x0; x < x0 + TILE; x++, data += 4 * bands) {
          const hidden = Math.min(x, y, size - 1 - x, size - 1 - y) < collar >> l;
          view.setFloat32(data, hidden && nodata ? -1 : base + (x + .5) * step + 2 * (y + .5) * step, true);
          if (!nodata) view.setFloat32(data + 4, hidden ? 0 : 1, true);
        }
    }
  }
  return file;
}

// ---- in the page ----------------------------------------------------------------------------

const levelOf = (f, scale) => Math.min(LEVELS - 1, Math.max(0, Math.floor(Math.log2(scale / f.pixel))));

/** The scene that shows at (x, y) and its calibrated value in the overview `level(file)`. */
function reference({ stack, resample, gain, below }, x, y, level) {
  for (let i = stack.length - 1; i >= 0; i--) {
    const s = stack[i], f = FILES[s.file], u = x - f.left, v = f.top - y;
    if (Math.min(u, v, SIZE * f.pixel - u, SIZE * f.pixel - v) < (f.collar ?? 0) * f.pixel) continue;
    const cell = f.pixel * 2 ** level(f);
    const at = resample ? [u, v] : [u, v].map((c) => (Math.floor(c / cell) + .5) * cell);
    const value = gain * (f.base + at[0] + 2 * at[1] + s.addOffset) * s.scale;
    if (value < below) return { scene: i, value };
  }
  return null;
}

/** Pixels, bottom row first, that show another scene, no scene, or another grey level. */
function wrongPixels(c, pixels, size) {
  let wrong = 0;
  // A mosaic samples the nearer of two overviews.
  const levels = [0, 1].map((coarser) => (f) => Math.min(LEVELS - 1, levelOf(f, c.scale) + coarser));
  const shows = (hit, grey) => hit ? grey >= 0 && Math.abs(grey - Math.min(255, Math.max(0, 255 * (hit.value - c.vmin) / (c.vmax - c.vmin)))) <= 1.25 : grey < 0;
  for (let i = 0; i < size * size; i++) {
    const [r, g, b, a] = pixels.subarray(4 * i, 4 * i + 4), grey = a && r === g && g === b ? r : -1; // the background is not grey
    const x = c.bounds[0] + (i % size + .5) * c.scale, y = c.bounds[1] + (Math.floor(i / size) + .5) * c.scale;
    // WebGL2 guarantees only 1/16 px of vertex precision.
    const snap = [-c.scale / 16, 0, c.scale / 16];
    wrong += !snap.some((dx) => snap.some((dy) => levels.some((level) => shows(reference(c, x + dx, y + dy, level), grey))));
  }
  return wrong;
}

/** Texel centres in view, counted for the topmost footprint that covers them. */
function statistics({ stack, scale, bounds, gain, below }) {
  let valid = 0, invalid = 0, sum = 0, min = Infinity, max = -Infinity;
  stack.forEach((s, i) => {
    const f = FILES[s.file], level = levelOf(f, scale), cell = f.pixel * 2 ** level, n = SIZE >> level;
    for (let r = 0; r < n; r++)
      for (let c = 0; c < n; c++) {
        const x = f.left + (c + .5) * cell, y = f.top - (r + .5) * cell;
        if (x < bounds[0] || x > bounds[2] || y < bounds[1] || y > bounds[3]) continue;
        if (stack.slice(i + 1).map((above) => FILES[above.file]).some((g) =>
          x >= g.left && x < g.left + SIZE * g.pixel && y <= g.top && y > g.top - SIZE * g.pixel)) continue;
        const v = gain * (f.base + (c + .5) * cell + 2 * (r + .5) * cell + s.addOffset) * s.scale;
        if (v >= below || Math.min(c, r, n - 1 - c, n - 1 - r) < (f.collar ?? 0) >> level) { invalid++; continue; }
        valid++;
        sum += v;
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
  });
  return { valid, invalid, min, max, mean: sum / valid };
}

async function draw(cases) {
  const { compileFormula } = await import("/host/expr.js");
  const { RastergeistLayer } = await import("/maplibre/rastergeist-layer.js");
  const { FakeMap, maplibreMatrix } = await import("/tests/maplibre_harness.mjs");
  const { mercator3857ToLonLat: lonLat } = await import("/geo/mercator.js");
  const size = 96, center = [70.3, 190.7], results = [];
  const canvas = () => Object.assign(document.createElement("canvas"), { width: size, height: size });
  const scenesOf = (c) => c.stack.map(({ file, ...calibration }) => ({ inputs: [{ url: location.origin + "/" + file, ...calibration }] }));
  // Points inside and outside the collar. A readout samples one texel of the level that it names.
  const probes = (c) => c.resample || c.scale >= 1.4 ? [] : [[-.2, .2], [.3, -.3], [-.3, -.3], [.3, .3]].map(([u, v]) =>
    [center[0] + u * size * c.scale, center[1] + v * size * c.scale]);
  const matches = (c, hit, x, y) => {
    if (!hit?.valid) return false;
    const { scene, value } = reference(c, x, y, () => hit.ifd);
    return hit.scene === scene && Math.abs(hit.value - value) < 1e-3;
  };
  const near = (a, b) => Object.keys(b).every((k) => Math.abs(a?.[k] - b[k]) < 1e-3);
  for (const c of cases) {
    const half = size * c.scale / 2;
    c.bounds = [center[0] - half, center[1] - half, center[0] + half, center[1] + half];
  }

  const surface = canvas().transferControlToOffscreen();
  const worker = new Worker("/host/worker.js", { type: "module" });
  const wait = (types, message, transfer = []) => new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (types.includes(data.type)) resolve(data);
      else if (["error", "statsError"].includes(data.type)) reject(Error(data.message));
    };
    worker.onerror = (e) => reject(Error(e.message));
    if (message) worker.postMessage(message, transfer);
  });
  await wait(["ready"], { type: "init", canvas: surface, pagedNative: true, testHooks: true, settledFramesOnly: true }, [surface]);
  const readPixels = async () => {
    for (;;) {
      const frame = await wait(["pixels", "pixelsUnavailable"], { type: "readPixels" });
      if (frame.type === "pixels") return frame.pixels;
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
  };
  let seq = 0;
  for (const c of cases) {
    const scenes = scenesOf(c), irBytes = compileFormula(c.formula, { b0: 0 }), out = { name: c.name };
    results.push(out);
    try {
      const done = await wait(["done"], {
        type: "nativeMosaic3857", scenes, ...(c.rgb ? { rgbIrBytes: [irBytes, irBytes, irBytes], gamma: 1 } : { irBytes }), bounds: c.bounds, width: size, height: size, resample: c.resample,
        vmin: c.vmin, vmax: c.vmax, rampKind: 0, arenaBytes: 1 << 24, mesh: false, slowMo: "off", ...c.options,
      });
      const sample = c.options ? await wait(["viewportSample"]) : null;
      out.gets = done.httpGets;
      out.wrong = wrongPixels(c, await readPixels(), size);
      if (c.rgb) { // equal channels draw the grey level of the scalar mosaic
        Object.assign(out, { statistics: done.sketch == null, readouts: [] });
        continue;
      }
      const want = statistics(c), { sketch } = sample ?? done;
      // The sampled grid is coarser than the raster: its statistics can only stay inside the exact range.
      out.statistics = sample ? sketch.valid > 0 && sketch.invalid > 0 && sketch.min >= want.min && sketch.max <= want.max : near(sketch, want);
      out.readouts = [];
      for (const [x, y] of c.options?.overview === true ? [] : probes(c)) {
        const hit = await wait(["inspected"], { type: "inspect", x, y, seq: ++seq });
        const { result } = await wait(["inspectedSeries"], { type: "inspectSeries", x, y, seq: ++seq, fetch: false, level: 0xffffffff, scenes, irBytes });
        out.readouts.push([hit.gpu, hit.exact, result.samples.findLast((s) => s.valid)].every((r) => matches(c, r, x, y)));
      }
      Object.assign(c, { vmin: c.vmin + 50, vmax: c.vmax - 100 });
      await wait(["nativeStyled"], { type: "nativeStyle", seq: ++seq, style: { vmin: c.vmin, vmax: c.vmax } });
      out.restyled = wrongPixels(c, await readPixels(), size);
    } catch (e) { out.failure = e.message; }
  }
  worker.terminate();

  const gl = canvas().getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
  const relayed = cases.filter((c) => c.layer), [lng, lat] = lonLat(...center), zoom = Math.log2(40075016.68557849 / 512);
  const { matrix } = maplibreMatrix({ lng, lat, width: size, height: size, zoom });
  const source = (c) => ({ scenes: scenesOf(c), formula: c.formula, env: { b0: 0 }, range: [c.vmin, c.vmax] });
  const map = new FakeMap({ zoom }), layer = new RastergeistLayer({ ...source(relayed[0]), filter: "nearest", colormap: "grayscale",
    workerUrl: "/host/worker.js", uploadBudget: { bytes: Infinity, ms: Infinity } });
  let done, failure;
  layer.on("done", (m) => { done = m; });
  layer.on("error", (e) => { failure = e.message; });
  layer.onAdd(map, gl);
  for (const [i, c] of relayed.entries()) {
    const out = { name: "layer " + c.name };
    results.push(out);
    done = failure = null;
    if (i) layer.setSource(source(c));
    const deadline = performance.now() + 15000;
    while (!done && !failure) {
      layer.render(gl, matrix);
      if (performance.now() > deadline) failure = "timeout";
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    if (failure) { out.failure = failure; continue; }
    await layer.inspect([lng, lat]); // follows the last relay batch
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    layer.render(gl, matrix);
    const pixels = new Uint8Array(4 * size * size);
    gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    out.wrong = wrongPixels(c, pixels, size);
    out.statistics = near(done.sketch, statistics(c));
    out.raw = Boolean(layer._renderer.gpuLayer);
    out.readouts = [];
    for (const [x, y] of probes(c)) {
      const hit = await layer.inspect(lonLat(x, y));
      out.readouts.push([hit?.gpu, hit?.exact].every((r) => matches(c, r, x, y)));
    }
  }
  layer.onRemove(map, gl);
  return { results };
}

test("scenes keep their own calibration and transparent collars reveal the scene below", { timeout: 180000 }, async (t) => {
  const box = await sandbox(t);
  if (!box) return t.skip("Chromium is unavailable");
  const stack = (upper, [a, b, c, d] = [2, 5, .5, -30]) => [
    { file: upper.endsWith("N") ? "lowerN" : "lower", scale: a, addOffset: b }, { file: upper, scale: c, addOffset: d }];
  const add = (name, stack, rest) => ({ name, stack, scale: 1.2, resample: 0, formula: "b0", gain: 1, below: 1e9, vmin: 0, vmax: 1700, ...rest });
  const cases = [
    // Every part of an octave, on one grid and on two, with both filters.
    ...["upper", "fine", "fineN"].flatMap((upper, u) => [.7, 1.05, 1.28, 1.45, 1.77, 2.1, 2.7, 3.6].map((scale, i) =>
      add(`${upper} at ${scale}`, stack(upper), { scale, resample: (u + i) % 2 }))),
    add("mixed grids", stack("fine")),
    add("formula", stack("fine"), { formula: "b0*2", gain: 2, vmax: 3400 }),
    add("other calibration", stack("fine", [1, 0, 3, 1])),
    add("one calibration", stack("fine", [2, 1, 2, 1])),
    // The upper calibration of one file is invalid where the lower one still has a value.
    ...[false, true].map((rgb) => add("one file twice" + (rgb ? ", rgb" : ""),
      [{ file: "lower", scale: 1, addOffset: 0 }, { file: "lower", scale: 1, addOffset: 300 }],
      { formula: "where(b0<500,b0,sqrt(-1))", below: 500, vmax: 600, rgb })),
    ...["fine", "fineN"].flatMap((upper) => [
      ...[true, false].map((overview) => add(`sampled ${upper}, overview ${overview}`, stack(upper), { options: { viewportStats: "sampled", overview } })),
      add("one metre " + upper, stack(upper), { scale: 1, layer: true }),
      add("one metre, formula " + upper, stack(upper, [1, 0, 3, 1]), { scale: 1, formula: "b0*2", gain: 2, vmax: 4600, layer: true }),
    ]),
  ];
  const page = `<!doctype html><script type="module">
const SIZE = ${SIZE}, LEVELS = ${LEVELS}, FILES = ${JSON.stringify(FILES)}, levelOf = ${levelOf};
${reference}
${wrongPixels}
${statistics}
(${draw})(${JSON.stringify(cases)}).catch((e) => ({ error: String(e.stack) })).then((r) => console.log("CALIBRATION " + JSON.stringify(r)));
</script>`;
  const bodies = new Map(Object.entries(FILES).map(([name, f]) => ["/" + name, pyramid(f)]));
  const harness = await readFile(new URL("maplibre_harness.mjs", import.meta.url));
  const bundle = createDemoServer({ dist: fileURLToPath(new URL("../../dist/", import.meta.url)) });
  const server = http.createServer((req, res) => {
    const file = bodies.get(req.url);
    if (req.url === "/calibration") return res.writeHead(200, { "Content-Type": "text/html" }).end(page);
    if (req.url === "/tests/maplibre_harness.mjs") return res.writeHead(200, { "Content-Type": "text/javascript" }).end(harness);
    if (!file) return bundle.emit("request", req, res);
    const [, from, to] = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range) ?? [0, 0, ""];
    const end = Math.min(to === "" ? Infinity : +to, file.length - 1);
    res.writeHead(206, { "Content-Range": `bytes ${from}-${end}/${file.length}`, "Content-Length": end - from + 1, ETag: `"${req.url}"` });
    res.end(file.subarray(+from, end + 1));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => { server.close(); server.closeAllConnections(); });
  const entry = join(box.dir, "calibration.html");
  await writeFile(entry, `<script>location = "http://127.0.0.1:${server.address().port}/calibration"</script>`);
  const run = await runInChrome(t, box.chrome, box.dir, entry, "CALIBRATION");
  assert.equal(run?.error, undefined, run?.error);
  assert.equal(run.results.length, cases.length + 4);
  assert.deepEqual(run.results.filter((r) => r.failure || r.wrong || r.restyled || !r.statistics || r.readouts.includes(false)), []);
  // The formula and calibration edits after "mixed grids" reuse the decoded blocks.
  for (const name of ["formula", "other calibration", "one calibration"])
    assert.equal(run.results.find((r) => r.name === name).gets, 0, name);
  // Nodata keeps raw GPU bands; alpha needs the evaluated pages.
  assert.deepEqual(run.results.filter((r) => "raw" in r).map((r) => r.raw), [false, false, true, true]);
});
