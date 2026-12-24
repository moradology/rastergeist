// Rasters whose chunks dwarf the view, or whose projection bends hard, planned by the shipped WASM in
// bounded steps and drawn by the shipped worker, against projections written from their formulas.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import http from "node:http";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createDemoServer } from "../demo/server.mjs";
import { NativeSession } from "./raw_expr_harness.mjs";
import { runInChrome, sandbox } from "./swiftshader.mjs";

// EPSG code, [left, bottom, right, top], [columns, rows] and rows per strip.
const RASTERS = {
  era5: [4326, [-180.125, -90.125, 179.875, 90.125], [1440, 721], 721],
  canada: [3979, [-2600010, -885060, 3099990, 3914940], [594, 500], 500],
  arctic: [3413, [-3850000, -5350000, 3750000, 5850000], [304, 448], 448],
  australia: [3577, [-5e6, -9e6, 6e6, 1e6], [2048, 1862], 256],
  utm: [32633, [3e5, 4e6, 5.3e5, 4.23e6], [2300, 2300], 1],
};
const texel = (x, y) => 20 + (x * 37 + y * 91) % 47 * 5;

function tiff([epsg, [left, bottom, right, top], [width, height], strip]) {
  const strips = Math.ceil(height / strip), data = 1024 + 8 * strips;
  const key = epsg === 4326 ? [2, 2048] : [1, 3072];
  const tags = [
    [256, 4, [width]], [257, 4, [height]], [258, 3, [8]], [259, 3, [1]], [262, 3, [1]],
    [273, 4, Array.from({ length: strips }, (_, i) => data + i * strip * width)], [277, 3, [1]], [278, 4, [strip]],
    [279, 4, Array.from({ length: strips }, (_, i) => width * Math.min(strip, height - i * strip))],
    [284, 3, [1]], [339, 3, [1]], [33550, 12, [(right - left) / width, (top - bottom) / height, 0]],
    [33922, 12, [0, 0, 0, left, top, 0]], [34735, 3, [1, 1, 0, 3, 1024, 0, 1, key[0], 1025, 0, 1, 1, key[1], 0, 1, epsg]],
  ];
  const view = new DataView(new ArrayBuffer(data + width * height));
  [0x002a4949, 8].forEach((v, i) => view.setUint32(4 * i, v, true));
  view.setUint16(8, tags.length, true);
  let spill = 512;
  tags.forEach(([id, kind, values], i) => {
    const at = 10 + 12 * i, [size, set] = { 3: [2, "setUint16"], 4: [4, "setUint32"], 12: [8, "setFloat64"] }[kind];
    view.setUint16(at, id, true);
    view.setUint16(at + 2, kind, true);
    view.setUint32(at + 4, values.length, true);
    let to = at + 8;
    if (values.length * size > 4) {
      view.setUint32(at + 8, to = spill, true);
      spill += Math.ceil(values.length * size / 8) * 8;
    }
    values.forEach((v, j) => view[set](to + j * size, v, true));
  });
  const file = new Uint8Array(view.buffer);
  for (let y = 0, at = data; y < height; y++) for (let x = 0; x < width; x++) file[at++] = texel(x, y);
  return file;
}

const RES = 78271.516964; // metres per pixel at zoom 0
const mercator = (lon, lat) => [lon * 111319.49079327358, Math.asinh(Math.tan(lat * Math.PI / 180)) * 6378137];

test("hard scenes plan at every zoom in bounded steps", async () => {
  const { instance } = await WebAssembly.instantiate(await readFile(new URL("../../dist/wasm/rg_analysis.wasm", import.meta.url)), {});
  const failures = [];
  for (const [name, lon, lat, zooms] of [
    ["era5", 10.1, 45.2, [3, 6, 8, 14]], ["canada", -95.3, 61.2, [3, 7, 12]], ["arctic", -45.2, 80.3, [4, 6, 9]],
    ["australia", 133.1, -31.3, [0, 1, 3]], ["utm", 13.2, 37.1, [8, 11]],
  ]) {
    const file = tiff(RASTERS[name]);
    for (const histogram of [undefined, { min: 0, max: 255, bins: 32 }])
      for (const zoom of zooms) {
        const session = new NativeSession(instance.exports, [file], false), { abi } = session;
        const [x, y] = mercator(lon, lat), half = [720, 450].map(n => n * RES / 2 ** zoom);
        const submit = abi.submit.bind(abi), poll = abi.poll.bind(abi);
        let query, planning = 0, view;
        abi.setPagedNative(true, 256);
        abi.submit = (_, args, options) => query = submit("nativeCamera",
          { ...args, bounds: [x - half[0], y - half[1], x + half[0], y + half[1]], width: 1440, height: 900 }, options);
        abi.poll = budget => { const r = poll(budget); planning = r.code === 0 || r.code === 1 ? 0 : planning + 1; return r; };
        abi.view = () => {
          view = abi.nativeStats(query)[2];
          throw Error("planned");
        };
        const error = await session.run("x", [0], null, { histogram }).catch(e => e.message);
        session.dispose();
        // A step makes 2^18 projections at most, give or take one uniform grid.
        const work = view / planning;
        if (error !== "planned" || !(work < 300_000)) failures.push({ name, zoom, histogram: !!histogram, error, work });
      }
  }
  assert.deepEqual(failures, []);
});

// Column and row edges of a Web Mercator position.
function locate([epsg, [left, bottom, right, top], [width, height]], x, y) {
  const rad = Math.PI / 180, R = 6378137, f = 1 / (epsg === 3413 ? 298.257223563 : 298.257222101), e2 = f * (2 - f), e = Math.sqrt(e2);
  const lat = 2 * Math.atan(Math.exp(y / R)) - Math.PI / 2, turn = a => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
  const m = p => Math.cos(p) / Math.sqrt(1 - e2 * Math.sin(p) ** 2);
  const t = p => Math.tan(Math.PI / 4 - p / 2) * ((1 + e * Math.sin(p)) / (1 - e * Math.sin(p))) ** (e / 2);
  const q = p => (1 - e2) * (Math.sin(p) / (1 - e2 * Math.sin(p) ** 2) + Math.atanh(e * Math.sin(p)) / e);
  let at;
  if (epsg === 4326) {
    at = [left + ((x / R / rad - left) % 360 + 360) % 360, lat / rad];
  } else if (epsg === 3413) {
    const r = R * m(70 * rad) * t(lat) / t(70 * rad), a = turn(x / R + 45 * rad);
    at = [r * Math.sin(a), -r * Math.cos(a)];
  } else if (epsg === 3979) {
    const [p1, p2] = [49 * rad, 77 * rad], n = Math.log(m(p1) / m(p2)) / Math.log(t(p1) / t(p2));
    const r = p => R * m(p1) / n * (t(p) / t(p1)) ** n, a = n * turn(x / R + 95 * rad);
    at = [r(lat) * Math.sin(a), r(p1) - r(lat) * Math.cos(a)];
  } else {
    const [p1, p2] = [-18 * rad, -36 * rad], n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1));
    const r = p => R * Math.sqrt(m(p1) ** 2 + n * (q(p1) - q(p))) / n, a = n * turn(x / R - 132 * rad);
    at = [r(lat) * Math.sin(a), r(0) - r(lat) * Math.cos(a)];
  }
  return [(at[0] - left) / (right - left) * width, (top - at[1]) / (top - bottom) * height];
}

// Runs in the page. Counts the pixels which show their texel, and those which show none within a quarter pixel.
async function draw(cases) {
  const { compileFormula } = await import("/host/expr.js");
  const width = 384, height = 256;
  const canvas = Object.assign(document.createElement("canvas"), { width, height }).transferControlToOffscreen();
  const worker = new Worker("/host/worker.js", { type: "module" });
  const wait = (types, message, transfer = []) => new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (types.includes(data.type)) resolve(data);
      else if (data.type === "error") reject(Error(data.message));
    };
    worker.onerror = e => reject(Error(e.message));
    worker.postMessage(message, transfer);
  });
  await wait(["ready"], { type: "init", canvas, pagedNative: true, testHooks: true, settledFramesOnly: true }, [canvas]);
  const results = [];
  for (const { name, raster, center, res } of cases) {
    const bounds = [center[0] - width / 2 * res, center[1] - height / 2 * res, center[0] + width / 2 * res, center[1] + height / 2 * res];
    const result = { name, res, inside: 0, wrong: 0 };
    results.push(result);
    try {
      await wait(["done"], {
        type: "nativeMosaic3857", scenes: [{ url: location.origin + `/${name}.tif` }], irBytes: compileFormula("b0", { b0: 0 }),
        bounds, width, height, resample: 0, vmin: 0, vmax: 255, rampKind: 0, arenaBytes: 1 << 24, mesh: false, slowMo: "off",
      });
    } catch (e) {
      result.error = e.message;
      continue;
    }
    let frame;
    do {
      frame = await wait(["pixels", "pixelsUnavailable"], { type: "readPixels" });
      if (frame.type !== "pixels") await new Promise(resolve => setTimeout(resolve, 20));
    } while (frame.type !== "pixels" || frame.width !== width);
    const at = (x, y) => locate(raster, bounds[0] + x * res, bounds[1] + y * res).map(Math.floor);
    const holds = ([u, v]) => u >= 0 && v >= 0 && u < raster[2][0] && v < raster[2][1];
    // The mesh contract, and the 1/16 px of vertex precision which WebGL2 guarantees.
    const near = Array.from({ length: 9 }, (_, i) => (i - 4) / 4 * .3125);
    for (let i = 0; i < width * height; i++) {
      const [r, g, b] = frame.pixels.subarray(4 * i, 4 * i + 3), grey = r === g && g === b;
      const x = i % width + .5, y = Math.floor(i / width) + .5;
      if ([y - 1, y + 1].some(y => Math.abs(bounds[1] + y * res) > 20037508)) continue;
      const shows = p => grey && holds(p) && Math.abs(r - texel(...p)) <= 1;
      if (shows(at(x, y))) {
        result.inside++;
        continue;
      }
      const texels = near.flatMap(dy => near.map(dx => at(x + dx, y + dy)));
      if (!texels.some(p => grey ? shows(p) : !holds(p))) result.wrong++;
    }
  }
  worker.terminate();
  return { results };
}

test("hard scenes paint the right texel in every pixel", async t => {
  const box = await sandbox(t);
  if (!box) return t.skip("Chromium is unavailable");
  const cases = [
    ["era5", 10.1, 45.2, 8], ["era5", 179.9, -60.3, 7], ["era5", -20, 84.6, 7.4], ["canada", -95.3, 61.2, 8.3], ["canada", -125.1, 68.3, 6],
    ["arctic", -45.2, 80.3, 7], ["arctic", 134.8, 84.7, 6.2], ["australia", 170.3, -44.1, 4], ["australia", 100.2, -80.4, 4.5],
  ].map(([name, lon, lat, zoom]) => ({ name, raster: RASTERS[name], center: mercator(lon, lat), res: RES / 2 ** zoom }));
  const files = new Map(Object.entries(RASTERS).map(([name, raster]) => [`/${name}.tif`, tiff(raster)]));
  const page = `<!doctype html><script type="module">
const texel = ${texel};
${locate}
(${draw})(${JSON.stringify(cases)}).catch(e => ({ error: String(e.stack) })).then(r => console.log("SCENES " + JSON.stringify(r)));
</script>`;
  const bundle = createDemoServer({ dist: fileURLToPath(new URL("../../dist/", import.meta.url)) });
  const server = http.createServer((req, res) => {
    const file = files.get(req.url);
    if (req.url === "/scenes") return res.writeHead(200, { "Content-Type": "text/html" }).end(page);
    if (!file) return bundle.emit("request", req, res);
    const [, from, to] = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range) ?? [0, 0, ""];
    const end = Math.min(to === "" ? Infinity : +to, file.length - 1);
    res.writeHead(206, { "Content-Range": `bytes ${from}-${end}/${file.length}`, "Content-Length": end - from + 1, ETag: `"${req.url}"` });
    res.end(file.subarray(+from, end + 1));
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  t.after(() => { server.close(); server.closeAllConnections(); });
  const entry = join(box.dir, "scenes.html");
  await writeFile(entry, `<script>location = "http://127.0.0.1:${server.address().port}/scenes"</script>`);
  const run = await runInChrome(t, box.chrome, box.dir, entry, "SCENES");
  assert.equal(run?.error, undefined, run?.error);
  assert.equal(run.results.length, cases.length);
  assert.deepEqual(run.results.filter(r => r.error || r.wrong || r.inside < 10_000), []);
});
