// Screen Patches colour a continuous ramp exactly as the native shader does: [vmin, vmax] over
// the 256 LUT entries. Only categorical palettes index the LUT by the raw value.
// Shipped worker and WASM; only fetch and the canvas are mocked.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { gpu } from "./gl_mock.mjs";
import { buildRegisteredTiff128 } from "./registered_tiff.mjs";

const N = 128;
const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const source = await readFile(workerUrl, "utf8");
const { Abi } = await import(new URL(source.match(/import \{[^}]*Abi[^}]*\} from "([^"]+)"/)[1], workerUrl));
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", workerUrl));
const { instance: { exports } } = await WebAssembly.instantiate(wasm, {});
const abi = new Abi(exports, exports.rg_engine_new(1 << 20, 16));

/** The worker drawing N x N patches into `image()`, without WebGL2 unless `webgl`. */
async function setup(t, files, { webgl = false } = {}) {
  const events = [];
  let pixels = new Uint8Array(N * N * 4);
  const paint = (x, y, w, h, data) => {
    for (let row = 0; row < h; row++) pixels.set(data.subarray(row * w * 4, (row + 1) * w * 4), ((y + row) * N + x) * 4);
  };
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "http/1.1" }]);
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    }
    const tiff = files[new URL(url).pathname.slice(1)];
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/).map(Number);
    const end = Math.min(last + 1, tiff.length);
    return new Response(tiff.slice(start, end), {
      status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` },
    });
  });
  const { gl } = gpu(), upload = gl.texSubImage2D;
  gl.texSubImage2D = function (...args) {
    const [, , x, y, w, h, format, , data] = args;
    if (format === gl.RGBA && h > 1) paint(x, y, w, h, data);
    return upload.apply(this, args);
  };
  const flat = { fillRect() {}, putImageData: (image, x, y) => paint(x, y, image.width, image.height, image.data) };
  globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };
  const scope = { location: workerUrl, postMessage: (msg) => events.push(msg) };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = () => 1;
  await import(`${workerUrl}?test=${encodeURIComponent(t.name)}`);
  const send = (msg) => scope.onmessage({ data: msg });
  t.after(async () => {
    await send({ type: "cancel" });
    scope.postMessage = () => {};
    delete globalThis.ImageData;
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  await send({ type: "init", decodeWorkers: 0,
    canvas: { getContext: (kind) => (kind === "2d" ? flat : webgl ? gl : null), addEventListener() {} } });
  let viewportId = 0;
  async function render(style, { type = "viewport3857", formula = "b0", bounds = [0, 0, N, N] } = {}) {
    pixels = new Uint8Array(N * N * 4);
    const id = ++viewportId, names = Object.keys(files);
    await send({
      type, viewportId: id, bounds, width: N, height: N, sources: names.map((n) => `https://tiles.s3.amazonaws.com/${n}`),
      irBytes: compileFormula(formula, Object.fromEntries(names.map((_, i) => [`b${i}`, i]))),
      arenaBytes: 1 << 24, bandRows: 16, resample: 0, slowMo: "off", ...style,
    });
    for (let i = 0; i < 400 && !events.some((e) => e.type === "done" && e.viewportId === id); i++) await sleep(5);
    assert.deepEqual(events.filter((e) => e.type === "error").map((e) => e.message), []);
    assert.ok(events.some((e) => e.type === "done" && e.viewportId === id), "the render finishes");
    return pixels;
  }
  return { render, events };
}

// The native shader's index: binary32 stretch, clamp, truncate. A value at `vmax` is not special.
const f = Math.fround;
function continuous(vmin, vmax) {
  const lo = f(vmin), hi = f(vmax), scale = hi > lo ? f(255 / f(hi - lo)) : 0;
  return (v) => Math.trunc(Math.min(255, Math.max(0, f(f(f(v) - lo) * scale))));
}
const categorical = (v) => {
  const i = Math.floor(f(f(v) + 0.5));
  return i >= 0 && i <= 255 ? i : null;
};
function expected(value, lut, index) {
  const out = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = index(value(x, y));
    if (i !== null) out.set(lut.subarray(4 * i, 4 * i + 4), 4 * (y * N + x));
  }
  return out;
}
function same(actual, want, label) {
  const at = actual.findIndex((v, i) => v !== want[i]) >> 2;
  assert.ok(at < 0, `${label}: pixel ${at % N},${at / N | 0} is ${actual.slice(4 * at, 4 * at + 4)}, not ${want.slice(4 * at, 4 * at + 4)}`);
}
/** Values from an eighth of the stretch below `lo` to an eighth above `hi`. */
const sweep = (lo, hi) => (x, y) => lo + (hi - lo) * ((y * N + x) / (N * N - 1) * 1.25 - 0.125);
// Every entry distinct, with a transparent one.
const custom = Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : (i >> 2) ^ (i % 4 * 85)));
custom.set([0, 0, 0, 0], 4 * 77);

test("continuous ramps stretch over [vmin, vmax]", async (t) => {
  const cases = [["terrain", 0, 3000], ["turbo", 0, 7], ["rdylgn", -1, 1], ["viridis_r", 5, 5], [custom, 0, 3000]];
  for (const [ramp, vmin, vmax] of cases) {
    const name = typeof ramp === "string" ? ramp : "paletteBytes";
    await t.test(`${name} over ${vmin}..${vmax}`, async (t) => {
      const value = vmin === vmax ? (x, y) => x - y : sweep(vmin, vmax);
      const { render } = await setup(t, { "a.tif": buildRegisteredTiff128(value, "f32") });
      const style = name === ramp ? { rampKind: ramp } : { paletteBytes: ramp, discrete: false };
      const lut = name === ramp ? abi.rampLutByName(ramp) : ramp;
      same(await render({ ...style, vmin, vmax }), expected(value, lut, continuous(vmin, vmax)), name);
    });
  }
});

test("categorical palettes index by the raw value whatever the stretch", async (t) => {
  const value = (x, y) => 2.25 * x - 8 + y / N;
  const { render } = await setup(t, { "a.tif": buildRegisteredTiff128(value, "f32") });
  const range = { vmin: 0, vmax: 3000, resample: 1 };
  for (const [name, style, lut] of [
    ["paletteBytes", { paletteBytes: custom }, custom],
    ["discrete paletteBytes", { paletteBytes: custom, discrete: true }, custom],
    ["NLCD", { rampKind: 4 }, abi.rampLut(4)],
    ["named worldcover", { rampKind: "worldcover" }, abi.rampLut(5)],
    ["a ramp declared discrete", { rampKind: 2, discrete: true }, abi.rampLut(2)],
  ]) same(await render({ ...style, ...range }), expected(value, lut, categorical), name);
});

test("a named ramp matches its built-in twin for either filter", async (t) => {
  const { render } = await setup(t, { "a.tif": buildRegisteredTiff128((x, y) => (x * 37 + y * 91) % 3000, "f32") });
  const view = { bounds: [10, 10, 42, 42] }, range = { vmin: 0, vmax: 3000 };
  const nearest = await render({ rampKind: "viridis", ...range }, view);
  const bilinear = await render({ rampKind: "viridis", ...range, resample: 1 }, view);
  same(nearest, await render({ rampKind: 2, ...range }, view), "nearest");
  same(bilinear, await render({ rampKind: 2, ...range, resample: 1 }, view), "bilinear");
  assert.notDeepEqual(bilinear, nearest, "a continuous named ramp honours bilinear");
});

test("a native render that falls back to patches keeps its named ramp", async (t) => {
  const value = sweep(0, 3000), lut = abi.rampLutByName("terrain");
  const style = { rampKind: "terrain", vmin: 0, vmax: 3000, discrete: false };
  await t.test("without WebGL2", async (t) => {
    const { render, events } = await setup(t, { "a.tif": buildRegisteredTiff128(value, "f32") });
    const image = await render(style, { type: "nativeTiles3857" });
    assert.ok(events.some((e) => e.type === "fallback"));
    same(image, expected(value, lut, continuous(0, 3000)), "terrain");
  });
  await t.test("bands of different resolution", async (t) => {
    const { render, events } = await setup(t, {
      "fine.tif": buildRegisteredTiff128(value, "f32"),
      "coarse.tif": buildRegisteredTiff128(() => 0, "f32", null, { top: 2 * N, dx: 2, dy: 2 }),
    }, { webgl: true });
    const image = await render(style, { type: "nativeTiles3857", formula: "b0 + b1" });
    assert.match(events.find((e) => e.type === "fallback")?.reason ?? "", /grid mismatch/i);
    same(image, expected(value, lut, continuous(0, 3000)), "terrain");
  });
});
