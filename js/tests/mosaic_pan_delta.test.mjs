// 25% eastward pan, through the real catalog, controller, worker, release WASM
// and NativeRenderer. Only the network and WebGL driver are simulated.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { compileFormula } from "../host/expr.js";
import { LazyStacCatalog, bounds3857ToBbox4326 } from "../stac/mosaic.js";
import { StacViewportController } from "../stac/viewport-controller.js";
import { VirtualCog } from "./bench_mosaic_first_paint.mjs";
import { gpu } from "./gl_mock.mjs";

const tile = 512, span = 65536, header = 65536;
// The original four-tile control ends at the prime meridian, a boundary at every grid level.
const boundsAt = (left, bottom, right, top) => [left - 4 * span, bottom, right - 4 * span, top];
const workerUrl = new URL("../host/worker.js", import.meta.url);
const wasmPath = new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url);

test("a cleaner newcomer entering on the east costs one COG block and one STAC cell", async t => {
  const scenes = ["west", "east"].map((id, i) => {
    const bounds = boundsAt(i * span, 0, (4 + i) * span, span);
    const url = `https://test.invalid/${id}.tif`;
    const cog = new VirtualCog(i + 1, 0, bounds[0], span, 4 * tile, {
      height: tile, epsg: 3857, resolution: span / tile, headerAlignment: header,
    });
    const asset = { href: url, type: "image/tiff" };
    return { url, cog, item: {
      id, bbox: bounds3857ToBbox4326(bounds), properties: { "eo:cloud_cover": 5 - 0.1 * i },
      assets: { red: asset, alias: asset },
    } };
  });
  // A capped STAC response can discover an overlapping scene for the first time
  // when a search includes the east margin. The COG footprints overlap by 3 tiles.
  const queries = [];
  const catalog = new LazyStacCatalog({ padFraction: 0, limit: 1, fetchImpl: async (_, init) => {
    const { bbox } = JSON.parse(init.body);
    queries.push(bbox);
    const scene = bbox[2] > scenes[0].item.bbox[2] + 1e-8 ? scenes[1] : scenes[0];
    return Response.json({ features: [scene.item], numberMatched: 1 });
  } });

  const gl = gpu(), events = [], ranges = [];
  let pendingDonor = null;
  const scope = { location: workerUrl, postMessage: event => events.push(event) };
  globalThis.self = scope;
  const frames = new Set();
  globalThis.requestAnimationFrame = fn => {
    const timer = setTimeout(() => { frames.delete(timer); fn(performance.now()); }, 1);
    frames.add(timer);
    return timer;
  };
  t.after(() => {
    for (const timer of frames) clearTimeout(timer);
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  const wasm = await readFile(wasmPath);
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return new Response(wasm, { headers: { "Content-Type": "application/wasm" } });
    }
    const { cog, item } = scenes.find(s => s.url === String(url));
    const match = /^bytes=(\d+)-(\d+)$/.exec(options.headers.Range);
    assert.ok(match, "worker issued a bounded HTTP Range");
    const start = Number(match[1]), last = Number(match[2]);
    const end = Math.min(last + 1, cog.length);
    ranges.push({ source: item.id, start, end });
    if (pendingDonor) await pendingDonor;
    return new Response(cog.read(start, end - start), { status: 206, headers: {
      "Content-Range": `bytes ${start}-${end - 1}/${cog.length}`,
    } });
  });

  await import(workerUrl);
  const send = msg => scope.onmessage({ data: msg });
  await send({ type: "init", testHooks: true, canvas: { getContext: () => gl.gl, addEventListener() {} } });
  let irBytes = compileFormula("red + 1", { red: 0 });
  let view = boundsAt(0, 0, 4 * span, span), renderId = 0, order;
  const controller = new StacViewportController({
    catalog, getBounds: () => view, getFilter: () => ({}), assets: ["red"],
    render: ({ mosaic, scenes: stack }) => {
      order = stack.map(s => s.id);
      void send({ type: "nativeMosaic3857", viewportId: ++renderId,
        scenes: mosaic, irBytes, bounds: view, width: 4 * tile, height: tile,
        arenaBytes: 32 << 20, gpuBytes: 64 << 20, resample: 0, vmin: 0, vmax: 8192, rampKind: 0 });
    },
  });
  async function settle() {
    await controller.refresh();
    const deadline = performance.now() + 10000;
    while (!events.some(e => e.type === "done" && e.viewportId === renderId)) {
      const error = events.find(e => e.type === "error");
      if (error) throw Error(error.message);
      assert.ok(performance.now() < deadline, "timed out waiting for worker Done");
      await delay(1);
    }
    return events.findLast(e => e.type === "done");
  }

  await settle();
  assert.deepEqual(order, ["west"]);
  const firstQuery = queries[0];
  const cold = ranges.splice(0);
  assert.equal(cold.reduce((n, r) => n + Math.max(0, r.end - Math.max(header, r.start)), 0),
    4 * scenes[0].cog.tileBytes, "control fetched the four west tiles");
  view = boundsAt(span, 0, 5 * span, span);
  const pan = await settle();
  const payload = ranges.filter(r => r.end > header);
  const bytes = payload.reduce((n, r) => n + r.end - Math.max(header, r.start), 0);
  t.diagnostic(JSON.stringify({ order, searches: queries, payload, bytes,
    residentTilesSkipped: pan.proof.residentCoveredTilesSkipped, hidden: pan.proof.residentHiddenTiles }));
  assert.deepEqual(order, ["east", "west"], "west stays above the cleaner newcomer");
  assert.equal(queries.length, 2);
  assert.equal(queries[1][0], firstQuery[2], "adjacent STAC queries have disjoint interiors");
  const tileBytes = scenes[1].cog.tileBytes;
  assert.equal(bytes, tileBytes);
  assert.ok(payload.every(r => r.source === "east" && r.start >= header + 3 * tileBytes),
    "every payload range belongs to the easternmost tile");
  assert.ok(pan.proof.residentCoveredTilesSkipped >= 3);
  assert.ok(pan.proof.residentHiddenTiles >= 3, "the cleaner scene's three western tiles were hidden");
  assert.equal(pan.stats.residentHiddenTiles, pan.proof.residentHiddenTiles);
  assert.equal(pan.stats.residentCoveredTilesSkipped, pan.proof.residentCoveredTilesSkipped);

  // Move within the covered cells: neither layer needs network traffic.
  const hits = queries.length;
  ranges.length = 0;
  view = boundsAt(span + 100, 100, 5 * span - 100, span - 100);
  await settle();
  assert.equal(queries.length, hits);
  assert.deepEqual(ranges, []);

  // A discrete palette still samples nearest. Ordinary style edits use the
  // existing textures. A continuous bilinear restyle needs precisely one new
  // donor on the hidden side of the seam between the two scenes.
  const style = patch => send({ type: "nativeStyle", style: patch });
  let sampledBilinear;
  const uniform = gl.gl.uniform1i;
  gl.gl.uniform1i = (name, value) => {
    if (name === "u_bilinear") sampledBilinear = value;
    uniform(name, value);
  };
  const drawFilter = async () => {
    sampledBilinear = undefined;
    await send({ type: "readPixels" });
    return sampledBilinear;
  };
  events.length = 0;
  await style({ rampKind: 4, resample: 1 });
  await style({ vmin: 1 });
  assert.equal(await drawFilter(), 0);
  assert.deepEqual(ranges, []);
  assert.ok(events.every(e => e.type !== "nativeView" && e.type !== "done"));
  const waitEvent = async (type, label) => {
    const deadline = performance.now() + 10000;
    while (!events.some(e => e.type === type)) {
      const error = events.find(e => e.type === "error");
      if (error) throw Error(error.message);
      assert.ok(performance.now() < deadline, `timed out waiting for ${label}`);
      await delay(1);
    }
  };
  let releaseDonor;
  pendingDonor = new Promise(resolve => { releaseDonor = resolve; });
  // The filter refresh replays the submitted view; it must not rewind a
  // camera the host moved since that submit.
  const moved = [view[0] + 7, view[1] + 3, view[2] + 7, view[3] + 3];
  await send({ type: "camera", bounds: moved });
  await style({ rampKind: 0, resample: 1 });
  // Wait for the repair manifest to finish installing across frame slices
  // before readback (worker rejects readPixels with pixelsUnavailable mid-install).
  await waitEvent("nativeView", "filter-repair manifest");
  assert.equal(await drawFilter(), 0, "the seamless nearest frame stays drawable during repair");
  await style({ resample: 0 }); // Reverse before the donor arrives.
  releaseDonor();
  pendingDonor = null;
  await waitEvent("done", "bilinear seam donor");
  assert.deepEqual(ranges, [
    { source: "east", start: header + 2 * tileBytes, end: header + 3 * tileBytes },
  ], "only the neighbour of the eastern margin is needed for bilinear taps");
  assert.equal(await drawFilter(), 0, "completion respects the most recent sampling selection");
  assert.deepEqual(events.findLast(e => e.type === "pixels").bounds, moved,
    "the filter refresh kept the moved camera");
  ranges.length = 0;
  events.length = 0;
  await style({ resample: 1 });
  assert.equal(await drawFilter(), 1);
  await style({ resample: 0 });
  assert.equal(await drawFilter(), 0);
  await style({ resample: 1 });
  await style({ rampKind: 1 });
  assert.deepEqual(ranges, []);
  assert.ok(events.every(e => e.type !== "nativeView" && e.type !== "done"),
    "once installed, gutters survive further nearest/bilinear toggles");

  // Two STAC asset keys can alias one physical band. Both expression slots
  // must exist even if the engine has only a single distinct binding.
  controller.assets = ["red", "alias"];
  irBytes = compileFormula("alias + (red - red) + 1", { red: 0, alias: 1 });
  // Limit the viewport to a single scene so just one physical binding survives.
  view = boundsAt(100, 100, span - 100, span - 100);
  const aliased = await settle();
  assert.ok(aliased.sketch.valid > 0 && aliased.sketch.invalid === 0);
});
