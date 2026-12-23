// Composites of a registered stack at every scale between two overviews, drawn by the shipped
// worker and WASM. The stack is reduced and streamed at one overview level, so the shader must
// sample that level even where it would take a coarser one of an ordinary raster.
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import http from "node:http";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createDemoServer } from "../demo/server.mjs";
import { runInChrome, sandbox } from "./swiftshader.mjs";

const SIZE = 512, TILE = 64, LEVELS = 4;

/** A tiled Float32 EPSG:3857 pyramid over [0, 0, 512, 512] m. A plane averages to itself in every overview. */
function planePyramid(offset) {
  const counts = Array.from({ length: LEVELS }, (_, l) => (SIZE / TILE >> l) ** 2);
  const ifdBytes = 2 + 15 * 12 + 4 + 72 + 32;
  const heads = counts.map((n) => ifdBytes + (n > 1 ? 8 * n : 0));
  let data = Math.ceil((8 + heads.reduce((a, b) => a + b)) / 8) * 8, at = 8;
  const file = new Uint8Array(data + counts.reduce((a, b) => a + b) * TILE * TILE * 4), view = new DataView(file.buffer);
  view.setUint32(0, 0x002a4949, true);
  view.setUint32(4, 8, true);
  for (let l = 0; l < LEVELS; l++) {
    const n = counts[l], size = SIZE >> l, step = 1 << l, extra = at + 2 + 15 * 12 + 4, tiles = extra + 104;
    let p = at + 2;
    const tag = (id, type, count, value) => {
      view.setUint16(p, id, true);
      view.setUint16(p + 2, type, true);
      view.setUint32(p + 4, count, true);
      view.setUint32(p + 8, value, true);
      p += 12;
    };
    view.setUint16(at, 15, true);
    tag(254, 4, 1, l ? 1 : 0);
    for (const [id, value] of [[256, size], [257, size], [258, 32], [259, 1], [262, 1], [277, 1], [322, TILE], [323, TILE]])
      tag(id, 3, 1, value);
    tag(324, 4, n, n > 1 ? tiles : data);
    tag(325, 4, n, n > 1 ? tiles + 4 * n : TILE * TILE * 4);
    tag(339, 3, 1, 3);
    tag(33550, 12, 3, extra);
    tag(33922, 12, 6, extra + 24);
    tag(34735, 3, 16, extra + 72);
    at += heads[l];
    view.setUint32(p, l + 1 < LEVELS ? at : 0, true);
    [step, step, 0, 0, 0, 0, 0, SIZE, 0].forEach((v, i) => view.setFloat64(extra + 8 * i, v, true));
    [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857].forEach((v, i) => view.setUint16(extra + 72 + 2 * i, v, true));
    for (let t = 0; t < n; t++) {
      if (n > 1) {
        view.setUint32(tiles + 4 * t, data, true);
        view.setUint32(tiles + 4 * (n + t), TILE * TILE * 4, true);
      }
      const across = size / TILE, x0 = (t % across) * TILE, y0 = Math.floor(t / across) * TILE;
      for (let y = 0; y < TILE; y++)
        for (let x = 0; x < TILE; x++, data += 4)
          view.setFloat32(data, offset + (x0 + x + .5) * step + 2 * (y0 + y + .5) * step, true);
    }
  }
  return file;
}

// Runs in the page. Reports, per view, the painted share and the largest error in grey levels.
async function sweep(cases, formula) {
  const { compileFormula } = await import("/host/expr.js");
  const { compositeOptions } = await import("/rastergeist.js");
  const size = 64, center = [250.3, 260.7];
  const canvas = Object.assign(document.createElement("canvas"), { width: size, height: size }).transferControlToOffscreen();
  const worker = new Worker("/host/worker.js", { type: "module" });
  const wait = (types, message, transfer = []) => new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (types.includes(data.type)) resolve(data);
      else if (data.type === "error") reject(Error(data.message));
    };
    worker.onerror = (e) => reject(Error(e.message));
    worker.postMessage(message, transfer);
  });
  await wait(["ready"], { type: "init", canvas, pagedNative: true, testHooks: true, settledFramesOnly: true }, [canvas]);
  const results = [];
  for (const [op, resample, scale] of cases) {
    const half = size * scale / 2, bounds = [center[0] - half, center[1] - half, center[0] + half, center[1] + half];
    // Source 1 lies 40 above source 0.
    const level = 1 << Math.floor(Math.log2(scale)), lift = { min: 0, mean: 20, median: 20, max: 40 }[op];
    const value = (x, y) => {
      if (!resample) [x, y] = [x, y].map((v) => (Math.floor(v / level) + .5) * level);
      return lift + x + 2 * y;
    };
    const vmin = value(bounds[0], 512 - bounds[3]) - 10, vmax = value(bounds[2], 512 - bounds[1]) + 10;
    await wait(["done"], {
      type: "nativeMosaic3857", scenes: [{ url: location.origin + "/plane0.tif" }, { url: location.origin + "/plane1.tif" }],
      composite: compositeOptions(op), irBytes: compileFormula("b0", { b0: 0 }), bounds, width: size, height: size, resample,
      vmin, vmax, rampKind: 0, arenaBytes: 1 << 24, mesh: false, slowMo: "off",
    });
    let frame;
    do {
      frame = await wait(["pixels", "pixelsUnavailable"], { type: "readPixels" });
      if (frame.type !== "pixels") await new Promise((resolve) => setTimeout(resolve, 20));
    } while (frame.type !== "pixels" || frame.width !== size);
    let painted = 0, error = 0;
    for (let i = 0; i < size * size; i++) {
      const [r, g, b] = frame.pixels.subarray(4 * i, 4 * i + 3);
      if (r !== g || g !== b) continue; // the background is not grey
      painted++;
      const x = bounds[0] + (i % size + .5) * scale, y = 512 - bounds[1] - (Math.floor(i / size) + .5) * scale;
      // WebGL2 guarantees only 1/16 px of vertex precision: a sample that close to a texel edge may take either side.
      const snap = resample ? [0] : [-scale / 16, 0, scale / 16];
      error = Math.max(error, Math.min(...snap.flatMap((dx) => snap.map((dy) =>
        Math.abs(r - 255 * (value(x + dx, y + dy) - vmin) / (vmax - vmin))))));
    }
    results.push({ op, resample, scale, painted: painted / size ** 2, error });
  }
  worker.terminate();
  return { results };
}

test("registered composites paint exact values at every scale between two overviews", async (t) => {
  const box = await sandbox(t);
  if (!box) return t.skip("Chromium is unavailable");
  // Texels per pixel, across the octaves of the full image and of its first overview.
  const scales = [1.05, 1.2, 1.28, 1.45, 1.6, 1.77, 1.9, 2.1, 2.7, 3.6];
  const cases = [0, 1].flatMap((resample) => [
    ...scales.map((scale) => ["mean", resample, scale]), ...["min", "median", "max"].map((op) => [op, resample, 1.9]),
  ]);
  const files = new Map([0, 1].map((i) => [`/plane${i}.tif`, planePyramid(40 * i)]));
  const page = `<!doctype html><script type="module">
(${sweep})(${JSON.stringify(cases)}).catch((e) => ({ error: String(e.stack) })).then((r) => console.log("COMPOSITE " + JSON.stringify(r)));
</script>`;
  const bundle = createDemoServer({ dist: fileURLToPath(new URL("../../dist/", import.meta.url)) });
  const server = http.createServer((req, res) => {
    const file = files.get(req.url);
    if (req.url === "/composite") return res.writeHead(200, { "Content-Type": "text/html" }).end(page);
    if (!file) return bundle.emit("request", req, res);
    const [, from, to] = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range) ?? [0, 0, ""];
    const end = Math.min(to === "" ? Infinity : +to, file.length - 1);
    res.writeHead(206, { "Content-Range": `bytes ${from}-${end}/${file.length}`, "Content-Length": end - from + 1, ETag: `"${req.url}"` });
    res.end(file.subarray(+from, end + 1));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => { server.close(); server.closeAllConnections(); });
  const entry = join(box.dir, "composite.html");
  await writeFile(entry, `<script>location = "http://127.0.0.1:${server.address().port}/composite"</script>`);
  const run = await runInChrome(t, box.chrome, box.dir, entry, "COMPOSITE");
  assert.equal(run?.error, undefined, run?.error);
  assert.equal(run.results.length, cases.length);
  assert.deepEqual(run.results.filter((r) => r.painted !== 1 || r.error > 1.25), []);
});
