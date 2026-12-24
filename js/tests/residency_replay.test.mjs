// Resizing the drawable can make the engine drop the plan of the render that is loading. The view
// must still end in `done`: the worker submits it again.
// Shipped worker and WASM; only fetch, GL and the frame clock are mocked.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as turn, setTimeout as sleep } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { gpu } from "./gl_mock.mjs";
import { buildRegisteredTiff128 } from "./registered_tiff.mjs";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
// Tile data past the header probe, so tiles need their own GET.
const BODY = 1 << 18;
const tiff = (() => {
  const seed = buildRegisteredTiff128((x, y) => x + y, "f32"), out = new Uint8Array(BODY + seed.length);
  out.set(seed);
  out.set(seed, BODY);
  const view = new DataView(out.buffer);
  for (let tile = 0; tile < 4; tile++) view.setUint32(200 + 4 * tile, view.getUint32(200 + 4 * tile, true) + BODY, true);
  return out;
})();
const ir = (formula) => compileFormula(formula, { b0: 0 });

async function setup(t, init = {}) {
  const g = gpu(), events = [], frames = new Map();
  let serial = 0, open = false;
  t.mock.method(performance, "now", () => g.now);
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "http/1.1" }]);
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return new Response(await readFile(url), { headers: { "Content-Type": "application/wasm" } });
    }
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/).map(Number);
    const end = Math.min(last + 1, tiff.length);
    // Another file's response waits for `finish()`.
    while (String(url).includes("/b.tif") && !open) await turn();
    let at = start;
    // Bodies stop half-way until `finish()`.
    const half = start < BODY ? Infinity : (start + end) >> 1;
    return new Response(new ReadableStream({
      async pull(controller) {
        while (at >= half && !open) await turn();
        if (at === end) return controller.close();
        const next = Math.min(at + 4096, end);
        controller.enqueue(tiff.slice(at, next));
        at = next;
      },
    }), { status: 206, headers: { "Content-Range": `bytes ${start}-${end - 1}/${tiff.length}` } });
  });
  const scope = { location: workerUrl, postMessage: (msg) => events.push(msg) };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = (fn) => { frames.set(++serial, fn); return serial; };
  globalThis.cancelAnimationFrame = (id) => frames.delete(id);
  await import(`${workerUrl}?test=${encodeURIComponent(t.name)}`);
  const send = (msg) => scope.onmessage({ data: msg });
  t.after(async () => {
    await send({ type: "cancel" });
    open = true;
    await turn();
    scope.postMessage = () => {};
    delete globalThis.self;
    globalThis.requestAnimationFrame = () => 0;
  });
  await send({ type: "init", canvas: { getContext: () => g.gl, addEventListener() {} }, deviceProfile: {}, testHooks: true, decodeWorkers: 0, ...init });
  const frame = () => {
    const due = [...frames.values()];
    frames.clear();
    g.now += 16;
    for (const fn of due) fn(g.now);
  };
  const until = async (ready) => {
    for (let i = 0; i < 400 && !ready(); i++) {
      await turn();
      if (ready()) break; // before the frame that would reset the upload budget
      frame();
    }
    return ready();
  };
  const of = (type) => events.filter((e) => e.type === type);
  const view = (viewportId, extra) => send({ type: "nativeTiles3857", viewportId, bounds: [0, 0, 128, 128],
    width: 256, height: 256, sources: ["https://tiles.s3.amazonaws.com/a.tif"], irBytes: ir("b0"),
    rgbIrBytes: ["b0", "b0 * 0.5", "b0 + 1"].map(ir), arenaBytes: 1 << 24, bandRows: 16,
    vmin: 0, vmax: 255, rampKind: 0, slowMo: "off", ...extra });
  return { g, events, of, view, send, frame, until, finish: () => { open = true; }, hold: () => { open = false; } };
}

/** View 1 has spent this frame's upload budget, and half of a shared GET is still to come. */
async function loading(t, init) {
  const h = await setup(t, init);
  h.g.uploadCost = 6;
  await h.view(1);
  assert.ok(await h.until(() => h.of("progress").length), "view 1 streams");
  // The engine plans the next view inside its submit, but the pump hands out no manifest before
  // the next frame, and that frame applies the new drawable size first.
  const drop = async () => {
    h.frame();
    await h.send({ type: "runLog" });
    assert.equal(h.of("runLog").at(-1).current.state, "cancelled", "the engine dropped the plan");
  };
  return { ...h, drop };
}

for (const restyled of [false, true]) {
  test(`shrinking the canvas while a render loads does not lose it${restyled ? ", nor a restyle that follows" : ""}`, async (t) => {
    const h = await loading(t);
    await h.view(2, { width: 200, height: 200 });
    await h.drop();
    if (restyled) await h.send({ type: "nativeStyle", seq: 1, style: { vmin: 10 } });
    h.finish();
    const done = await h.until(() => h.of("done").some((e) => e.viewportId === 2));
    assert.deepEqual([...h.of("error"), ...h.of("renderError")], []);
    assert.ok(done, "the view the host asked for finishes");
    assert.deepEqual(h.of("replayStarted").map((e) => e.viewportId), [2], "planned again once");
  });
}

// A job that starts before the dropped render is planned again is the newer request: it runs to
// its end, and the render comes back after it.
const other = [{ url: "https://tiles.s3.amazonaws.com/b.tif" }];
for (const [job, msg, answer] of [
  ["a probe", { type: "probe", sources: [other[0].url] }, "probed"],
  ["a drill", { type: "inspectSeries", fetch: true, x: 10, y: 10, scenes: [{ inputs: other }], irBytes: ir("b0") }, "inspectedSeries"],
  ["an analysis", { type: "analysis", operation: "contours", inputs: other, irBytes: ir("b0"), width: 16, height: 16,
    bounds: [0, 0, 128, 128], levels: [100], output: "geojson", tileBounds: [0, 0, 128, 128], layer: "contours",
    extent: 4096, buffer: 64, resample: 0 }, "analysisResult"],
]) {
  test(`${job} sent right after the engine dropped a render finishes, then the render does`, async (t) => {
    const h = await loading(t, { analysis: true });
    await h.view(2, { width: 200, height: 200 });
    await h.drop();
    await h.send({ ...msg, seq: 7 });
    await h.send({ type: "nativeStyle", seq: 1, style: { vmin: 10 } }); // needs no plan of its own
    await sleep(5); // past the re-plan's timer
    h.finish();
    const done = await h.until(() => h.of("done").some((e) => e.viewportId === 2));
    assert.deepEqual(h.events.filter((e) => /error/i.test(e.type)), []);
    assert.equal(h.of(answer).length, 1, `${job} is answered once`);
    assert.ok(done, "the view the host asked for finishes");
    const order = h.events.map((e) => e.type).filter((type) => type === answer || type === "replayStarted");
    assert.deepEqual(order, [answer, "replayStarted"]);
  });
}

test("a rejected analysis leaves the render dropped before it to be planned again", async (t) => {
  const h = await loading(t); // this module has no contours
  await h.view(2, { width: 200, height: 200 });
  await h.drop();
  await h.send({ type: "analysis", operation: "contours", inputs: other, irBytes: ir("b0"), seq: 7 });
  h.finish();
  assert.ok(await h.until(() => h.of("done").some((e) => e.viewportId === 2)), "the view finishes");
  assert.deepEqual([h.of("analysisError").length, h.of("replayStarted").length], [1, 1]);
});

test("an analysis the engine rejects does not end the render it interrupts", async (t) => {
  const h = await loading(t, { analysis: true });
  await h.send({ type: "analysis", operation: "contours", inputs: other, irBytes: new Uint8Array([9]), width: 16, height: 16,
    bounds: [0, 0, 128, 128], levels: [100], output: "geojson", tileBounds: [0, 0, 128, 128], layer: "contours",
    extent: 4096, buffer: 64, resample: 0, seq: 7 });
  h.finish();
  assert.ok(await h.until(() => h.of("done").some((e) => e.viewportId === 1)), "the view finishes");
  assert.deepEqual([h.of("analysisError").length, h.of("error"), h.of("replayStarted").length], [1, [], 1]);
});

test("a planner fallback waits for a probe sent after the render failed", async (t) => {
  const h = await setup(t);
  h.finish();
  await h.view(1);
  assert.ok(await h.until(() => h.of("done").length));
  h.hold();
  await h.view(2, { gpuBytes: 65536 });
  await h.send({ type: "runLog" });
  assert.equal(h.of("runLog").at(-1).log.at(-1).state, "failed", "the view does not fit its GPU budget");
  assert.deepEqual(h.of("fallback"), [], "the fallback is only scheduled");
  await h.send({ type: "probe", sources: [other[0].url], seq: 7 });
  await sleep(5);
  h.finish();
  assert.ok(await h.until(() => h.of("done").some((e) => e.viewportId === 2)), "Screen Patches finish the view");
  const order = h.events.map((e) => e.type).filter((type) => /^probe|fallback/.test(type));
  assert.deepEqual(order, ["probed", "fallback"]);
});

for (const probed of [false, true]) {
  test(`a view planned again before its fallback ran${probed ? ", behind a probe," : ""} falls back once`, async (t) => {
    const h = await setup(t);
    h.finish();
    await h.view(1);
    assert.ok(await h.until(() => h.of("done").length));
    h.hold();
    await h.view(2, { gpuBytes: 65536 });
    if (probed) {
      await h.send({ type: "probe", sources: [other[0].url], seq: 7 });
      await sleep(5); // the fallback waits for the probe now
    }
    for (const hidden of [true, false]) await h.send({ type: "visibility", hidden });
    h.finish();
    await sleep(5);
    await h.until(() => false);
    const order = h.events.filter((e) => e.viewportId === 2).map((e) => e.type).filter((type) => /^(replayStarted|fallback|done|error)$/.test(type));
    assert.deepEqual(order, ["replayStarted", "fallback", "done"]);
  });
}

test("a cancel ends a render that waits for a probe", async (t) => {
  const h = await loading(t);
  await h.view(2, { width: 200, height: 200 });
  await h.drop();
  await h.send({ type: "probe", sources: [other[0].url], seq: 7 });
  await h.send({ type: "cancel" });
  h.finish();
  await h.until(() => false);
  assert.deepEqual([h.of("probeError").length, h.of("replayStarted"), h.of("done")], [1, [], []]);
});

test("a cancel right after the engine dropped a render is final", async (t) => {
  const h = await loading(t);
  await h.view(2, { width: 200, height: 200 });
  await h.drop();
  await h.send({ type: "cancel" });
  h.finish();
  await h.until(() => false);
  assert.deepEqual([h.of("replayStarted"), h.of("done")], [[], []]);
});

// The engine cancels these runs too, but they failed: planning them again would fail forever.
for (const [what, fail] of [
  ["page allocation", (g) => { g.failPool = true; }],
  ["strip upload", (g) => { g.gl.texSubImage3D = () => { throw Error("upload refused"); }; }],
]) {
  test(`a failed ${what} is reported once and not planned again`, async (t) => {
    const h = await setup(t);
    fail(h.g);
    h.finish();
    await h.view(1);
    await h.until(() => false);
    assert.deepEqual([h.of("error").length, h.of("replayStarted").length, h.of("done").length], [1, 0, 0]);
  });
}
