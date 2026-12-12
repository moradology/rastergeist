import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { runInChrome, sandbox } from "./swiftshader.mjs";

// Serve real byte ranges to the production worker without an HTTP fixture server.
function installTiffs(buildTiff, wasmUrl) {
  const files = Array.from({length: 6}, (_, i) =>
    buildTiff((x, y) => i === 5 && (x + y) % 2 ? 0 : i + 1, "u16", 0));
  files.push(buildTiff(() => 0.5, "f32"), buildTiff(() => 3e38, "f32"));
  files.push(buildTiff(x => x < 64 ? 0 : 4, "u16", 0));
  const fetch = self.fetch.bind(self);
  self.fetch = (url, options) => {
    if (String(url).endsWith("/wasm/rg_wasm.wasm")) return fetch(wasmUrl, options);
    if (!String(url).startsWith("https://rgb.test/")) return fetch(url, options);
    const file = files[Number(new URL(url).pathname.slice(1))];
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const end = Math.min(Number(last) + 1, file.length);
    return Promise.resolve(new Response(file.subarray(Number(start), end), {status: 206,
      headers: {"Content-Range": `bytes ${start}-${end - 1}/${file.length}`}}));
  };
}

async function inspectViews(root, workerUrl) {
  const mod = path => import(new URL(path, root));
  const { RastergeistClient } = await mod("../rastergeist.js");
  const client = new RastergeistClient({workerUrl});
  const { RastergeistLayer } = await mod("../maplibre/rastergeist-layer.js");
  const { FakeMap, maplibreMatrix } = await mod("./maplibre_harness.mjs");
  const { mercator3857ToLonLat } = await mod("../geo/mercator.js");
  const width = 128, height = 128, zoom = 20;
  const canvas = Object.assign(document.createElement("canvas"), {width, height});
  const gl = canvas.getContext("webgl2", {antialias: false, preserveDrawingBuffer: true});
  const map = new FakeMap({zoom});
  const url = i => "https://rgb.test/" + i;
  const scenes = [0, 3].map(start => ({inputs: [0, 1, 2].map(i => ({url: url(start + i)}))}));
  const layer = new RastergeistLayer({scenes, rgb: true, range: [0, 255], filter: "nearest",
    workerUrl, uploadBudget: {bytes: Infinity, ms: Infinity}, verifyState: "always"});
  const at = x => mercator3857ToLonLat(x, 64.5);
  let lastDone, failure;
  layer.on("done", m => { lastDone = m; });
  layer.on("error", e => { failure = e.message; });
  layer.onAdd(map, gl);
  async function settle(x, source) {
    const [lng, lat] = at(x);
    const matrix = maplibreMatrix({lng, lat, width, height, zoom}).matrix;
    lastDone = null;
    if (source) layer.setSource(source);
    const deadline = performance.now() + 15000;
    while (!lastDone) {
      layer.render(gl, matrix);
      if (failure) throw Error(failure);
      if (performance.now() > deadline) throw Error("Timed out waiting for RGB relay");
      await new Promise(resolve => setTimeout(resolve, 5));
    }
    // The worker flushes its last relay batch in a microtask after posting done.
    // Its inspect reply follows that batch on the same port.
    await layer.inspect(at(x));
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    layer.render(gl, matrix);
    if (failure) throw Error(failure);
    return lastDone.proof.pagedLedger.gpuBytes;
  }
  try {
    const views = [], packing = [];
    for (const x of [10000, 64.5, 10000]) {
      const rust = await settle(x);
      const r = layer._renderer, t = layer.getTelemetry();
      views.push({rust, host: t.gpuBytes, scenes: t.scenesDrawn, claim: r.claim?.bytes ?? 0,
        installed: r.pagedScenes.length});
    }
    await settle(64.5);
    for (const [i, range] of [[6, [0, 255]], [7, [-3e38, 3e38]]]) {
      await settle(64.5, {url: url(i), rgb: ["b0", "b0", "b0"], range, gamma: 1});
      const pixel = new Uint8Array(4);
      gl.readPixels(64, 64, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      const hit = await layer.inspect(at(64.5));
      packing.push({display: [...pixel], cursor: hit.gpu.rgba, cpu: hit.exact.rgba});
    }
    await client.init(new OffscreenCanvas(width, height));
    const calibrated = [];
    const lower = {url: url(0), scale: 3, addOffset: 1};
    const upper = {url: url(8), scale: 2, addOffset: 3};
    // Eight bindings exceed the raw GPU expression limit of seven.
    const wide = scene => ({ inputs: Array.from({length: 8}, () => ({...scene})) });
    for (const stack of [[lower, upper], [lower, {...upper, scale: 4}], [upper, lower],
                         [wide(lower), wide(upper)], [wide(lower), wide({...lower, scale: 5})],
                         [wide(lower), wide({...lower, scale: 6})]]) {
      const rgb = ["b0", "b0+1", "b0+2"];
      await settle(64.5, { scenes: stack, rgb, range: [0, 255] });
      await new Promise((resolve, reject) => {
        const off = client.on("done", () => { off(); fail(); resolve(); });
        const fail = client.on("error", e => reject(new Error(e.message)));
        client.render({ mosaic: stack, rgb, env: { b0: 0 }, bounds: [0, 0, 128, 128],
          width, height, vmin: 0, vmax: 255, resample: 0 });
      });
      const hits = [];
      for (const [px, x] of [[40, 62.7], [64, 64.5]]) {
        const pixel = new Uint8Array(4);
        gl.readPixels(px, 64, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        const hit = await layer.inspect(at(x));
        const standalone = await client.inspect(x, 64.5);
        hits.push({ rgb: hit.exact?.rgb, standalone: standalone?.rgb, styled: standalone?.rgba, display: [...pixel], gpu: hit.gpu?.rgba, cpu: hit.exact?.rgba });
      }
      calibrated.push({ hits, raw: Boolean(layer._renderer.gpuLayer), gets: lastDone.httpGets });
    }
    return {views, packing, calibrated, leaks: layer.getTelemetry().stateHygiene.leaks, error: gl.getError()};
  } finally {
    client.dispose();
    layer.onRemove(map, gl);
  }
}

test("RGB relay matches Rust residency across pans and WASM packing at half-byte and overflowing stretches", async t => {
  const box = await sandbox(t);
  assert.ok(box, "Chromium required for the RGB relay oracle");
  const root = new URL("./", import.meta.url);
  const worker = join(box.dir, "rgb-worker.mjs"), page = join(box.dir, "rgb.html");
  await writeFile(worker, `import {buildRegisteredTiff128} from "${new URL("registered_tiff.mjs", root)}";
    import "${new URL("../host/worker.js", root)}";
    (${installTiffs})(buildRegisteredTiff128, "${new URL("../../dist/wasm/rg_wasm.wasm", root)}");`);
  await writeFile(page, `<script type="module">try {
    console.log("RGB_RELAY " + JSON.stringify(await (${inspectViews})("${root}", "${pathToFileURL(worker)}")));
  } catch(e) { console.log("RGB_RELAY " + JSON.stringify({error:e.stack})); }</script>`);
  const out = await runInChrome(t, box.chrome, box.dir, page, "RGB_RELAY");
  assert.equal(out?.error, 0, out?.error);
  t.diagnostic(JSON.stringify(out));
  assert.equal(out.leaks, 0);
  const expectedViews = [[6, 14], [6, 28], [6, 6], [6, 14], [10, 10], [12, 12]];
  for (const [i, { hits, raw, gets }] of out.calibrated.entries()) {
    assert.equal(raw, i < 3);
    if (i > 0) assert.equal(gets, 0);
    for (const [j, hit] of hits.entries()) {
      const v = expectedViews[i][j], expected = [v, v + 1, v + 2, 255];
      assert.deepEqual(hit.rgb, expected.slice(0, 3));
      assert.deepEqual(hit.standalone, expected.slice(0, 3));
      assert.deepEqual(hit.styled, expected);
      assert.deepEqual(hit.display, expected);
      assert.deepEqual(hit.cpu, expected);
      if (raw) assert.deepEqual(hit.gpu, expected);
    }
  }
  assert.deepEqual(out.views.map(v => [v.installed, v.scenes, v.claim]), [[0,0,0], [2,2,128*128*8], [0,0,0]]);
  for (const {rust, host} of out.views) assert.equal(host, rust);
  for (const [i, expected] of [[0,[1,1,1,255]], [1,[0,0,0,255]]]) {
    const {display, cursor, cpu} = out.packing[i];
    assert.deepEqual(cpu, expected);
    assert.deepEqual(display, cpu);
    assert.deepEqual(cursor, cpu);
  }
});
