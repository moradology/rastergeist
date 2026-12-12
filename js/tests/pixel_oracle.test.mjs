import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { runInChrome, sandbox } from "./swiftshader.mjs";

// One-metre texels. A has red/NIR 2/6, B has 6/10. From left to right
// neither, only A, then both scenes have data. Zero is GDAL nodata.
function fixtures(build, wasm) {
  const files = [2, 6, 6, 10].map((value, i) =>
    build(x => x < (i < 2 ? 32 : 64) ? 0 : value, "u16", 0));
  const fetch = self.fetch.bind(self);
  self.fetch = (url, opts) => {
    if (!String(url).startsWith("https://pixel.test/")) {
      return fetch(String(url).endsWith("/wasm/rg_wasm.wasm") ? wasm : url, opts);
    }
    const file = files[Number(new URL(url).pathname.slice(1))];
    const [, start, last] = opts.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const end = Math.min(Number(last) + 1, file.length);
    return Promise.resolve(new Response(file.subarray(Number(start), end), { status: 206,
      headers: { "Content-Range": `bytes ${start}-${end - 1}/${file.length}` } }));
  };
}

async function sample(root, workerUrl, cases) {
  const mod = path => import(new URL(path, root));
  const { RastergeistLayer } = await mod("../maplibre/rastergeist-layer.js");
  const { FakeMap, maplibreMatrix } = await mod("./maplibre_harness.mjs");
  const { mercator3857ToLonLat: ll } = await mod("../geo/mercator.js");
  const zoom = Math.log2(40075016.68557849 / 512);
  const [lng, lat] = ll(64, 64);
  const width = 128, height = 128;
  const { matrix } = maplibreMatrix({ lng, lat, width, height, zoom });
  const map = new FakeMap({ zoom });
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
  const layer = new RastergeistLayer({ ...cases[0], workerUrl, filter: "nearest", colormap: "grayscale",
    uploadBudget: { bytes: Infinity, ms: Infinity } });
  let done, failure;
  layer.on("done", m => { done = m; });
  layer.on("error", e => { failure = e.message; });
  layer.onAdd(map, gl);
  const views = [];
  try {
    for (const source of cases) {
      done = null;
      if (views.length) layer.setSource(source);
      const deadline = performance.now() + 20000;
      while (!done) {
        layer.render(gl, matrix);
        if (failure || performance.now() > deadline) throw Error(source.name + ": " + (failure || "timeout"));
        await new Promise(resolve => setTimeout(resolve, 5));
      }
      // Fence the final relay batch before sampling the settled framebuffer.
      await layer.inspect([lng, lat]);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      layer.render(gl, matrix);
      const hits = [];
      for (const x of [16, 48, 96]) {
        const pixel = new Uint8Array(4);
        gl.readPixels(x, 64, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        const point = ll(x + .5, 64.5);
        const hit = await layer.inspect(point);
        const { samples } = await layer.inspectSeries(point, source.scenes, { level: "finest" });
        hits.push({ x, pixel: [...pixel], hit, samples });
      }
      views.push({ hits, gets: done.httpGets, resyncs: layer.getTelemetry().resyncs });
    }
    return { views, error: failure || gl.getError() };
  } finally {
    layer.onRemove(map, gl);
  }
}

test("calibrated pixel oracle across SwiftShader, CPU, cursor and series", { timeout: 120000 }, async t => {
  const box = await sandbox(t);
  assert.ok(box, "Chromium required for the pixel oracle");
  const root = new URL("./", import.meta.url);
  const worker = join(box.dir, "worker.mjs"), page = join(box.dir, "pixel.html");
  await writeFile(worker, `import {buildRegisteredTiff128} from "${new URL("registered_tiff.mjs", root)}";
    import "${new URL("../host/worker.js", root)}";
    (${fixtures})(buildRegisteredTiff128, "${new URL("../../dist/wasm/rg_wasm.wasm", root)}");`);
  const band = i => ({ url: "https://pixel.test/" + i });
  const a = { inputs: [band(0), band(1)] }, b = { inputs: [band(2), band(3)] };
  const calibrated = [a, b].map(({ inputs: [red, nir] }, i) => ({
    inputs: [{ ...red, addOffset: 1, scale: i ? 3 : 2 }, nir],
  }));
  const cases = [
    { name: "cold" }, { name: "warm" }, { name: "formula", formula: "b0+1" },
    { name: "NDVI", formula: "(b1-b0)/(b1+b0)", range: [0, 255 / 128] },
    { name: "mask", formula: "where(b0<5,b0,sqrt(-1))" },
    { name: "reordered", scenes: [b, a] },
    { name: "calibrated", scenes: calibrated },
    { name: "RGB", scenes: calibrated, rgb: ["b0", "b1", "b0+1"] },
    { name: "best", scenes: calibrated, composite: { op: "best", key: "b1", maximize: false } },
    { name: "after eviction" },
  ].map(c => ({ scenes: [a, b], formula: "b0", composite: "first-valid", range: [0, 255], ...c }));
  await writeFile(page, `<script type="module">try {
    console.log("PIXEL " + JSON.stringify(await (${sample})("${root}", "${pathToFileURL(worker)}", ${JSON.stringify(cases)})));
  } catch(e) { console.log("PIXEL " + JSON.stringify({error:e.stack})); }</script>`);
  const out = await runInChrome(t, box.chrome, box.dir, page, "PIXEL");
  assert.equal(out?.error, 0, out?.error);

  // Each row describes the A-only and overlapping texels. Series preserve
  // acquisition order even when the painter or minimum NIR key selects A.
  // NDVI uses 128 gray levels per unit. RGB series use unstyled red.
  const raw = [[2, 2, [2, null], 0], [6, 6, [2, 6], 1]];
  const expected = {
    cold: raw, warm: raw, "after eviction": raw,
    formula: [[3, 3, [3, null], 0], [7, 7, [3, 7], 1]],
    NDVI: [[.5, 64, [.5, null], 0], [.25, 32, [.5, .25], 1]],
    mask: [[2, 2, [2, null], 0], [2, 2, [2, null], 0]],
    reordered: [[2, 2, [null, 2], 1], [2, 2, [6, 2], 1]],
    calibrated: [[6, 6, [6, null], 0], [21, 21, [6, 21], 1]],
    RGB: [[[6, 6, 7], [6, 6, 7], [6, null], 0], [[21, 10, 22], [21, 10, 22], [6, 21], 1]],
    best: [[6, 6, [6, null], 0], [6, 6, [6, 21], 0]],
  };
  assert.equal(out.views.length, cases.length);
  for (const [i, { hits, gets, resyncs }] of out.views.entries()) {
    const { name, rgb } = cases[i];
    if (name === "cold") assert.ok(gets > 0);
    if (name === "warm" || name === "formula") {
      assert.equal(gets, 0, name);
      assert.equal(resyncs, 0, name);
    }
    if (name === "after eviction") assert.ok(resyncs > out.views[i - 1].resyncs);
    assert.deepEqual(hits.map(h => h.x), [16, 48, 96]);
    for (const [j, { x, pixel, hit, samples }] of hits.entries()) {
      const check = (path, actual, want) => assert.deepEqual(actual, want,
        `${name} (${x + .5},64.5) ${path} expected ${JSON.stringify(want)}, got ${JSON.stringify(actual)}`);
      const [value, color, series, winner] = j ? expected[name][j - 1] : [null, null, [null, null]];
      const rgba = color === null ? [0, 0, 0, 0] : rgb ? [...color, 255] : [color, color, color, 255];
      check("SwiftShader RGBA", pixel, rgba);
      if (name !== "best") check("cursor source", hit?.source, "gpu");
      check("CPU texel", [hit?.exact?.srcX, hit?.exact?.srcY], [x, 63]);
      for (const [path, p] of [["CPU", hit?.exact], ["inspect", hit]]) {
        check(path + " validity", p?.valid, value !== null);
        if (value !== null) check(path, rgb ? p.rgb : p.value, value);
      }
      if (value !== null) check("CPU winner", hit.exact.scene, winner);
      check("series", samples.map(s => s.value), series);
      check("series status", samples.map(s => s.status), series.map(v => v === null ? "nodata" : "ok"));
    }
  }
});
