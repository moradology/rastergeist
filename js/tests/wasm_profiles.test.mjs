// Feature-based WASM profile selection (#262): the runtime table mirrors
// scripts/wasm-profiles.json, every feature subset selects the smallest covering profile,
// invalid requests reject before the canvas is transferred, and the worker verifies the
// module's ABI version and capability masks before allocating an engine or reporting ready.
// Run: node --test js/tests/wasm_profiles.test.mjs (worker cases need scripts/build-pages.sh)

import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { setImmediate as flush } from "node:timers/promises";
import { ABI_VERSION } from "../host/abi.js";
import {
  ANALYSIS_FEATURES, WASM_ABI_VERSION, WASM_FEATURES, WASM_PROFILES,
  capabilityFlags, moduleMasks, requestedFeatures, selectProfile, verifyModule,
} from "../host/wasm_profiles.js";
import { RastergeistClient } from "../rastergeist.js";
import { gpu } from "./gl_mock.mjs";

const table = JSON.parse(readFileSync(new URL("../../scripts/wasm-profiles.json", import.meta.url), "utf8"));
const byName = Object.fromEntries(WASM_PROFILES.map((p) => [p.name, p]));

test("runtime lookup mirrors scripts/wasm-profiles.json in selection order", () => {
  assert.equal(WASM_ABI_VERSION, ABI_VERSION);
  assert.deepEqual(WASM_FEATURES, Object.keys(table.features));
  assert.deepEqual(
    WASM_PROFILES.map((p) => [p.name, p.basename, [...p.features], { ...p.masks }]),
    Object.entries(table.profiles).map(([name, p]) => [name, p.basename, p.features, p.masks]),
  );
  assert.deepEqual(WASM_PROFILES.map((p) => p.name), ["display", "analysis", "full"]);
  assert.deepEqual([...byName.analysis.features], [...ANALYSIS_FEATURES]);
  assert.ok(Object.isFrozen(WASM_PROFILES) && Object.isFrozen(byName.full.features) && Object.isFrozen(byName.full.masks));
});

test("worker.js imports gl/pixel_view.js statically and uses literal WASM URLs", () => {
  const src = readFileSync(new URL("../host/worker.js", import.meta.url), "utf8");
  assert.match(src, /^\s*import\b[^;]*from\s*"\.\/gl\/pixel_view\.js"/m);
  assert.doesNotMatch(src, /import\("\.\/gl\/pixel_view\.js"\)/);
  for (const b of ["rg_wasm.wasm", "rg_analysis.wasm", "rg_full.wasm"]) {
    assert.ok(src.includes(`new URL("../wasm/${b}", import.meta.url)`), `static URL literal for ${b}`);
  }
  assert.doesNotMatch(src, /WASM_QUERY|\$\{profile\.basename\}/);
});

// Expected profile for a feature set, computed independently of selectProfile.
const expectedProfile = (set) =>
  set.length === 0 ? "display" : set.every((f) => ANALYSIS_FEATURES.includes(f)) ? "analysis" : "full";

test("all 32 feature subsets select the first covering profile, any order, with duplicates", () => {
  const seen = new Map();
  for (let mask = 0; mask < 32; mask++) {
    const subset = WASM_FEATURES.filter((_, i) => mask & (1 << i));
    const want = expectedProfile(subset);
    for (const features of [subset, [...subset].reverse(), [...subset, ...subset], [...subset].reverse().concat(subset)]) {
      assert.deepEqual(requestedFeatures({ features }), subset, `canonical ${features}`);
      const p = selectProfile({ features });
      assert.equal(p.name, want, `features ${JSON.stringify(features)}`);
      assert.ok(subset.every((f) => p.features.includes(f)));
    }
    seen.set(want, (seen.get(want) ?? 0) + 1);
  }
  assert.deepEqual(Object.fromEntries(seen), { display: 1, analysis: 7, full: 24 });
});

test("analysis: true is an alias unioned with features", () => {
  assert.equal(selectProfile({}).name, "display");
  assert.equal(selectProfile(undefined).name, "display");
  assert.equal(selectProfile("rg_wasm.wasm").name, "display", "non-object options are ignored, as before");
  assert.equal(selectProfile({ analysis: false, features: [] }).name, "display");
  assert.deepEqual(requestedFeatures({ analysis: true }), [...ANALYSIS_FEATURES]);
  assert.equal(selectProfile({ analysis: true }).name, "analysis");
  assert.equal(selectProfile({ analysis: true, features: ["contours", "stencils"] }).name, "analysis");
  assert.equal(selectProfile({ analysis: true, features: ["pixel-grid"] }).name, "full");
  assert.deepEqual(requestedFeatures({ analysis: true, features: ["pixel-grid", "zonal-stats"] }),
    ["zonal-stats", "contours", "stencils", "pixel-grid"]);
  assert.equal(selectProfile({ analysis: true, features: ["format-virtual-zarr"] }).name, "full");
});

test("unknown, malformed and unsatisfiable feature requests throw", () => {
  assert.throws(() => selectProfile({ features: ["zonal_stats"] }), (e) => e instanceof RangeError && /Unknown WASM feature "zonal_stats"/.test(e.message));
  assert.throws(() => selectProfile({ features: ["contours", "default"] }), RangeError);
  assert.throws(() => selectProfile({ features: [7] }), RangeError);
  assert.throws(() => selectProfile({ features: "contours" }), TypeError);
  assert.throws(() => selectProfile({ features: null }), TypeError);
  // A table without a covering profile cannot satisfy the request.
  assert.throws(() => selectProfile({ features: ["pixel-grid"] }, WASM_PROFILES.slice(0, 2)), /No WASM profile provides features \[pixel-grid\]/);
  assert.equal(selectProfile({ analysis: true }, WASM_PROFILES.slice(0, 2)).name, "analysis");
});

/** Fake module exports reporting the given masks (absent export when undefined; `abi: null` drops the version). */
function fakeExports({ abi = 6, analysis, source = 1, target } = {}) {
  const ex = {};
  if (abi !== null) ex.rg_abi_version = () => abi;
  if (analysis !== undefined) ex.rg_analysis_features = () => analysis;
  if (source !== undefined) ex.rg_source_capabilities = () => source;
  if (target !== undefined) ex.rg_target_capabilities = () => target;
  return ex;
}
const MODULES = {
  display: fakeExports(),
  analysis: fakeExports({ analysis: 7 }),
  full: fakeExports({ analysis: 7, source: 15, target: 3 }),
};

test("capability masks: each profile's module verifies only as itself", () => {
  assert.deepEqual(moduleMasks(MODULES.display), { abi: 6, analysis: 0, source: 1, target: 1 });
  for (const p of WASM_PROFILES) {
    for (const [name, ex] of Object.entries(MODULES)) {
      if (name === p.name) assert.deepEqual(verifyModule(ex, p), { abi: 6, ...p.masks });
      else assert.throws(() => verifyModule(ex, p), new RegExp(`is not the "${p.name}" WASM profile`), `${name} as ${p.name}`);
    }
  }
  assert.deepEqual(capabilityFlags(byName.display.masks),
    { zonalStats: false, contours: false, stencils: false, kerchunk: false, icechunk: false, pixelGrid: false });
  assert.deepEqual(capabilityFlags(byName.analysis.masks),
    { zonalStats: true, contours: true, stencils: true, kerchunk: false, icechunk: false, pixelGrid: false });
  assert.deepEqual(capabilityFlags(byName.full.masks),
    { zonalStats: true, contours: true, stencils: true, kerchunk: true, icechunk: true, pixelGrid: true });
  // Kerchunk needs bits 0|1; Icechunk needs bits 0|2|3.
  assert.deepEqual([3, 13, 15, 7, 11].map((source) => [capabilityFlags({ analysis: 0, source, target: 1 }).kerchunk, capabilityFlags({ analysis: 0, source, target: 1 }).icechunk]),
    [[true, false], [false, true], [true, true], [true, false], [true, false]]);
});

test("ABI version mismatches and partial masks fail verification", () => {
  assert.throws(() => verifyModule(fakeExports({ abi: 5 }), byName.display), /ABI mismatch for rg_wasm\.wasm: expected 6, got 5/);
  assert.throws(() => verifyModule(fakeExports({ abi: null }), byName.display), /got none/);
  // A Kerchunk-only or pixel-grid-only build is not the full profile.
  assert.throws(() => verifyModule(fakeExports({ analysis: 7, source: 3, target: 3 }), byName.full), /source mask 3, expected 15/);
  assert.throws(() => verifyModule(fakeExports({ analysis: 7, source: 15, target: 1 }), byName.full), /target mask 1, expected 3/);
  assert.throws(() => verifyModule(fakeExports({ analysis: 3 }), byName.analysis), /analysis mask 3, expected 7/);
});

// ---- client --------------------------------------------------------------------------------

class FakeWorker {
  constructor(reply) { this.posted = []; this.transfers = []; this.reply = reply; }
  postMessage(msg, transfer) {
    this.posted.push(msg);
    this.transfers.push(transfer);
    if (msg.type === "init" && this.reply) queueMicrotask(() => this.onmessage?.({ data: this.reply(msg) }));
  }
  terminate() { this.terminated = true; }
}
class Canvas {
  constructor() { this.transfers = 0; this.offscreen = {}; }
  transferControlToOffscreen() { this.transfers++; return this.offscreen; }
}
const readyFor = (msg) => {
  const p = selectProfile(msg);
  return { type: "ready", renderer: "webgl2", profile: p.name, features: [...p.features],
    capabilities: { tested: true, reason: null, ...capabilityFlags(p.masks) } };
};

test("client: invalid features reject before the canvas is transferred or a worker is created", async () => {
  let factories = 0;
  const client = new RastergeistClient({ workerFactory: () => { factories++; return new FakeWorker(readyFor); } });
  const canvas = new Canvas();
  for (const features of [["nope"], "contours", [null]]) {
    await assert.rejects(client.init(canvas, { features }), features === "contours" ? TypeError : RangeError);
  }
  assert.equal(canvas.transfers, 0);
  assert.equal(factories, 0);
  assert.equal(client.failed, false, "a rejected request leaves the client initializable");
  await client.init(canvas, { features: ["stencils"] });
  assert.equal(canvas.transfers, 1);
  assert.equal(client.profile, "analysis");
  client.dispose();
});

test("client: rejects a ready from a worker that ignored the requested features", async () => {
  const stale = () => ({ type: "ready", renderer: "webgl2", profile: null, features: [],
    capabilities: { tested: true, reason: null, pixelGrid: false } });
  const client = new RastergeistClient({ workerFactory: () => new FakeWorker(stale) });
  await assert.rejects(client.init(new Canvas(), { features: ["pixel-grid"] }), /requested WASM profile/);
  assert.equal(client.failed, true);
  // A wrong-profile ready is also rejected; the display request accepts only display.
  const wrong = (msg) => readyFor({ features: ["pixel-grid"] });
  const c2 = new RastergeistClient({ workerFactory: () => new FakeWorker(wrong) });
  await assert.rejects(c2.init(new Canvas(), {}), /expected "display"/);
});

test("client: init posts canonical features and exposes the verified profile and capabilities", async () => {
  const cases = [
    [{}, undefined, undefined, "display"],
    [{ analysis: true }, true, ["zonal-stats", "contours", "stencils"], "analysis"],
    [{ features: ["pixel-grid", "pixel-grid"] }, undefined, ["pixel-grid"], "full"],
    [{ analysis: true, features: ["format-virtual-zarr"] }, true, ["zonal-stats", "contours", "stencils", "format-virtual-zarr"], "full"],
  ];
  for (const [opts, analysis, features, profile] of cases) {
    const worker = new FakeWorker(readyFor);
    const client = new RastergeistClient({ workerFactory: () => worker });
    assert.equal(client.profile, null);
    assert.deepEqual(client.features, []);
    const restored = [];
    client.on("restored", (m) => restored.push(m));
    await client.init(new Canvas(), opts);
    const init = worker.posted[0];
    assert.equal(init.analysis, analysis);
    assert.deepEqual(init.features, features);
    const flags = capabilityFlags(byName[profile].masks);
    assert.equal(client.profile, profile);
    assert.deepEqual(client.features, [...byName[profile].features]);
    assert.ok(Object.isFrozen(client.features));
    assert.deepEqual(
      [client.supportsZonalStats, client.supportsContours, client.supportsStencils, client.supportsKerchunk, client.supportsIcechunk, client.supportsPixelGrid],
      [flags.zonalStats, flags.contours, flags.stencils, flags.kerchunk, flags.icechunk, flags.pixelGrid]);
    worker.onmessage({ data: { ...readyFor(init), type: "restored" } });
    assert.equal(restored[0].profile, profile);
    client.dispose();
  }
});

// ---- real worker + real WASM ---------------------------------------------------------------

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const distWasm = (name) => new URL(`../wasm/${name}`, workerUrl);
const built = ["rg_wasm.wasm", "rg_full.wasm"].every((n) => existsSync(distWasm(n)));

/** A client driving a fresh dist worker whose `.wasm` fetches are answered by `serve(basename)`. */
async function workerClient(t, serve) {
  const fetched = [], events = [], driver = gpu();
  let allocations = 0;
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(globalThis, "fetch", async (url) => {
    assert.ok(url instanceof URL && url.pathname.endsWith(".wasm"), String(url));
    const name = url.pathname.split("/").pop();
    fetched.push(name);
    return new Response(readFileSync(distWasm(serve(name))), { headers: { "Content-Type": "application/wasm" } });
  });
  const instantiate = WebAssembly.instantiateStreaming;
  t.mock.method(WebAssembly, "instantiateStreaming", async (...args) => {
    const { module, instance } = await instantiate(...args);
    const exports = { ...instance.exports };
    const engineNew = exports.rg_engine_new;
    exports.rg_engine_new = (...a) => { allocations++; return engineNew(...a); };
    return { module, instance: { exports } };
  });
  const worker = { postMessage(data) { void self.onmessage({ data }); }, terminate() {} };
  globalThis.self = { location: workerUrl, postMessage(data) { events.push(data); worker.onmessage?.({ data }); } };
  globalThis.requestAnimationFrame = () => 1;
  await import(`${workerUrl}?profiles=${encodeURIComponent(t.name)}`);
  const client = new RastergeistClient({ workerFactory: () => worker });
  t.after(async () => {
    client.dispose();
    await flush();
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  const canvas = { getContext: () => driver.gl, addEventListener() {} };
  return { client, canvas, fetched, events, allocations: () => allocations };
}

test("worker: the full profile verifies and reports Kerchunk, Icechunk, stencils and PixelGrid2D",
  { skip: !built && "run scripts/build-pages.sh first" }, async (t) => {
  const { client, canvas, fetched, events, allocations } = await workerClient(t, (name) => name);
  await client.init(canvas, { features: ["format-virtual-zarr", "pixel-grid"] });
  assert.deepEqual(fetched, ["rg_full.wasm"]);
  assert.equal(allocations(), 1);
  const ready = events.find((e) => e.type === "ready");
  assert.equal(ready.profile, "full");
  assert.deepEqual(ready.features, [...WASM_FEATURES]);
  assert.deepEqual(
    [ready.capabilities.zonalStats, ready.capabilities.contours, ready.capabilities.stencils,
      ready.capabilities.kerchunk, ready.capabilities.icechunk, ready.capabilities.pixelGrid],
    [true, true, true, true, true, true]);
  assert.equal(client.profile, "full");
  assert.ok(client.supportsKerchunk && client.supportsIcechunk && client.supportsStencils && client.supportsPixelGrid);
});

test("worker: a swapped module fails init loudly, before engine allocation, with no display retry",
  { skip: !built && "run scripts/build-pages.sh first" }, async (t) => {
  // rg_full.wasm actually holds the display build.
  const { client, canvas, fetched, events, allocations } = await workerClient(t, () => "rg_wasm.wasm");
  await assert.rejects(client.init(canvas, { features: ["pixel-grid"] }),
    /WASM init failed: rg_full\.wasm is not the "full" WASM profile: analysis mask 0, expected 7/);
  assert.equal(client.failed, true);
  assert.deepEqual(fetched, ["rg_full.wasm"], "no silent retry with rg_wasm.wasm");
  assert.equal(allocations(), 0);
  assert.equal(events.some((e) => e.type === "ready"), false);
  assert.equal(client.profile, null);
});

test("worker: the display profile rejects a richer module too",
  { skip: !built && "run scripts/build-pages.sh first" }, async (t) => {
  const { client, canvas, fetched, allocations } = await workerClient(t, () => "rg_full.wasm");
  await assert.rejects(client.init(canvas), /rg_wasm\.wasm is not the "display" WASM profile/);
  assert.deepEqual(fetched, ["rg_wasm.wasm"]);
  assert.equal(allocations(), 0);
});

test("serving the wrong profile fails startup with a classified WASM_ABI_MISMATCH", async () => {
  const { loadWasmModule, StartupError, STARTUP_ERROR } = await import("../host/wasm_startup.js");
  const { profileMismatch } = await import("../host/wasm_profiles.js");
  const W = { instantiate: async () => ({ instance: { exports: MODULES.display }, module: {} }) };
  const fetch = async () => ({ ok: true, arrayBuffer: async () => new ArrayBuffer(0), headers: { get: () => "application/wasm" } });
  await assert.rejects(
    loadWasmModule("x://rg_full.wasm", { fetch, W, checkExports: (ex) => profileMismatch(ex, byName.full) }),
    (err) => err instanceof StartupError && err.code === STARTUP_ERROR.ABI_MISMATCH && /"full" WASM profile/.test(err.message));
});
