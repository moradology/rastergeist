// GeoTIFF nodata and alpha tags through the shipped client, worker and WASM.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { setImmediate as flush } from "node:timers/promises";
import { RastergeistClient } from "../../dist/rastergeist.js";
import { gpu } from "./gl_mock.mjs";
import { NativeSession } from "./raw_expr_harness.mjs";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const wasm = await readFile(new URL("../wasm/rg_analysis.wasm", workerUrl));
const SIDE = 128;
const TAG_TYPES = { 2: [1, "setUint8"], 3: [2, "setUint16"], 4: [4, "setUint32"], 12: [8, "setFloat64"] };

/** One uncompressed 128x128 tile covering [0, 0, 128, 128] in EPSG:3857, bands interleaved. */
function tiff({ type = "Float32", nodata, extra = [], photometric = 1 }, pixel) {
  const bands = (photometric === 2 ? 3 : 1) + extra.length;
  const bytes = globalThis[type + "Array"].BYTES_PER_ELEMENT;
  const each = value => Array(bands).fill(value);
  const size = SIDE * SIDE * bands * bytes;
  const tags = [
    [256, 4, [SIDE]], [257, 4, [SIDE]], [258, 3, each(8 * bytes)], [259, 3, [1]], [262, 3, [photometric]],
    [277, 3, [bands]], [284, 3, [1]], [322, 4, [SIDE]], [323, 4, [SIDE]], [324, 4, [1024]], [325, 4, [size]],
    ...(extra.length ? [[338, 3, extra]] : []),
    [339, 3, each(type === "Float32" ? 3 : 1)],
    [33550, 12, [1, 1, 0]], [33922, 12, [0, 0, 0, 0, SIDE, 0]],
    [34735, 3, [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857]],
    ...(nodata === undefined ? [] : [[42113, 2, [...new TextEncoder().encode(nodata + "\0")]]]),
  ];
  const view = new DataView(new ArrayBuffer(1024 + size));
  view.setUint32(0, 0x002a4949, true);
  view.setUint32(4, 8, true);
  view.setUint16(8, tags.length, true);
  let spill = 512;
  tags.forEach(([id, kind, values], i) => {
    const at = 10 + 12 * i, [width, write] = TAG_TYPES[kind];
    view.setUint16(at, id, true);
    view.setUint16(at + 2, kind, true);
    view.setUint32(at + 4, values.length, true);
    let to = at + 8;
    if (values.length * width > 4) {
      view.setUint32(at + 8, to = spill, true);
      spill += Math.ceil(values.length * width / 8) * 8;
    }
    values.forEach((v, j) => view[write](to + j * width, v, true));
  });
  for (let i = 0; i < SIDE * SIDE; i++)
    pixel(i % SIDE, i / SIDE | 0).forEach((v, b) =>
      view["set" + type](1024 + (i * bands + b) * bytes, v, true));
  return new Uint8Array(view.buffer);
}

async function setup(t, files) {
  const driver = gpu();
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm"))
      return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    const file = files[new URL(url).pathname.slice(1)];
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/).map(Number);
    const end = Math.min(last + 1, file.length);
    return new Response(file.subarray(start, end), {
      status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${file.length}` },
    });
  });
  const worker = { postMessage(data) { void self.onmessage({ data }); }, terminate() {} };
  globalThis.self = { location: workerUrl, postMessage(data) { worker.onmessage?.({ data }); } };
  globalThis.requestAnimationFrame = () => 1;
  await import(`${workerUrl}?validity=${encodeURIComponent(t.name)}`);
  const client = new RastergeistClient({ workerFactory: () => worker });
  t.after(async () => {
    client.cancel();
    client.dispose();
    await flush();
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  await client.init({ getContext: () => driver.gl, addEventListener() {} }, { analysis: true });
  return client;
}

/** Whole-image statistics and a drill in the hidden left half and the shown right half. */
async function read(client, name, band = 0) {
  const inputs = [{ url: "https://example.org/" + name, band }];
  const ring = [[0, 0], [SIDE, 0], [SIDE, SIDE], [0, SIDE], [0, 0]];
  const { mean, validPixels, maskedPixels } = await client.zonalStats({
    inputs, geometryCrs: "source", geometry: { type: "Polygon", coordinates: [ring] },
  });
  const drill = [];
  for (const x of [32.5, 96.5]) {
    const { samples: [s] } = await client.inspectSeries(x, 64.5, { scenes: [{ inputs }], level: "finest" });
    drill.push(s.valid);
  }
  return { mean, validPixels, maskedPixels, drill };
}
const half = SIDE * SIDE / 2;

test("Float32 nodata text that is not exactly an f32 masks the stored sentinel", async t => {
  const tags = ["-9999", "-9999.8999999999996", "1e+20", "-3.4e+38", "-3.4028235e+38"];
  const client = await setup(t, tags.map(nodata =>
    tiff({ nodata }, x => [x < SIDE / 2 ? Math.fround(Math.max(nodata, -3.4028234663852886e38)) : 7])));
  for (const [i, tag] of tags.entries())
    assert.deepEqual(await read(client, i),
      { mean: 7, validPixels: half, maskedPixels: half, drill: [false, true] }, tag);
});

// Straight alpha over the same samples. A grayscale-tagged file declares bands 1 and 2 as
// unspecified extra samples; an RGB-tagged one declares them as color.
const stack = x => [10, 20, 30, x < SIDE / 2 ? 0 : 255];
const tagged = [{ photometric: 1, extra: [0, 0, 2] }, { photometric: 2, extra: [2] }]
  .map(tags => tiff({ type: "Uint8", ...tags }, stack));

test("alpha hides every band of a grayscale-tagged stack in statistics and drills", async t => {
  const client = await setup(t, tagged);
  for (const file of tagged.keys())
    for (const band of [0, 1, 2])
      assert.deepEqual(await read(client, file, band),
        { mean: 10 * (band + 1), validPixels: half, maskedPixels: half, drill: [false, true] });
});

test("RGB from extra bands keeps alpha with raw GPU bands enabled", async () => {
  const { instance } = await WebAssembly.instantiate(wasm, {});
  for (const file of tagged) {
    const session = new NativeSession(instance.exports, [file], true);
    let hidden = 0, shown = 0;
    const upload = (desc, pixels) => {
      const [, , , , , , count, width] = desc;
      assert.equal(pixels.length, 4 * count * width, "evaluated RGBA8 strips, not raw bands");
      for (let i = 0; i < count * width; i++) {
        const rgba = [...pixels.subarray(4 * i, 4 * i + 4)];
        if (i % width < SIDE / 2) hidden += rgba.every(v => v === 0);
        else shown += rgba.join() === "20,30,20,255";
      }
    };
    try {
      await session.run(["x", "y", "z"], [0, 0, 0],
        { layer() {}, setScenes() {}, manifest() {}, upload }, { bands: [1, 2, 1] });
    } finally {
      session.dispose();
    }
    assert.deepEqual([hidden, shown], [half, half]);
  }
});

test("scalar words are nodata under transparent alpha, also through coalesce", async () => {
  const { instance } = await WebAssembly.instantiate(wasm, {});
  const [shown] = new Uint32Array(Float32Array.of(20).buffer);
  for (const file of tagged) {
    const session = new NativeSession(instance.exports, [file], true);
    try {
      for (const formula of ["x", "coalesce(x, 1)"]) {
        const words = await session.run(formula, [0], null, { bands: [1] });
        // R32UI words hold f32 bits ^ 0x7f800000, and zero is nodata.
        assert.ok(words.every((w, i) => w === (i % SIDE < SIDE / 2 ? 0 : (shown ^ 0x7f800000) >>> 0)), formula);
      }
    } finally {
      session.dispose();
    }
  }
});
