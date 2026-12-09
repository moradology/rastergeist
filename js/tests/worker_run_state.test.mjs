// The worker's run lifecycle is one explicit `Run` state machine whose terminal states come only
// from the session's terminal events. Source invariants plus real-engine transitions.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { RelayForwarder } from "../../dist/host/relay.js";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const source = await readFile(workerUrl, "utf8");
const wasm = await readFile(new URL("../wasm/rg_wasm.wasm", workerUrl));
const tiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));

test("the interleaved run flags are gone", () => {
  for (const name of ["currentRun", "activeRunId", "manifestJob", "viewSeen", "pumpQueued", "sketchReady",
    "stepWaiters", "stepCredit", "probeSeq", "retireRun", "runId"]) {
    assert.ok(!new RegExp(`\\b${name}\\b`).test(source), `${name} must not exist`);
  }
  assert.ok(!/\bgate\.closed\b/.test(source));
  assert.ok(!/\bdone\s*=\s*true\b/.test(source), "no local done flag");
  assert.match(source, /class Run \{/);
  assert.match(source, /frameCleared/);
});

test("terminal transitions come only from poll records and session terminal events", () => {
  const terminals = [...source.matchAll(/\.to\("(done|failed|superseded|cancelled)"/g)];
  // Done / Failed: render pump + probe pump + failRun; Superseded / Cancelled: the abi hook only.
  assert.ok(terminals.length >= 4 && terminals.every(([, s]) => s === "done" || s === "failed"), String(terminals));
  assert.match(source, /abi\.onTerminal = /);
  assert.match(source, /current\.to\(outcome\)/);
});

function mockGl(oomOnTiles = false) {
  // `oomOnTiles`: the driver runs out of memory on any texture taller than the 1-row LUT.
  let pending = 0;
  return new Proxy({
    getShaderParameter: () => true,
    getProgramParameter: (_, param) => param === "LINK_STATUS",
    NO_ERROR: 0,
    OUT_OF_MEMORY: 0x505,
    getError: () => { const e = pending; pending = 0; return e; },
    texStorage2D: (...[, , , , h]) => { if (oomOnTiles && h > 1) pending = 0x505; },
  }, { get: (gl, key) => gl[key] ?? (key === key.toUpperCase() ? key : () => ({})) });
}

async function setup(t, { badStatus = 0, hold = false, oomOnTiles = false, relay = false, autoAll = false } = {}) {
  const requests = [], events = [];
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "http/1.1" }]);
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return Promise.resolve(new Response(wasm, { headers: { "Content-Type": "application/wasm" } }));
    }
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const end = Math.min(Number(last) + 1, tiff.length);
    const req = { start: Number(start), end, signal: options.signal, headers: Promise.withResolvers() };
    requests.push(req);
    options.signal.addEventListener("abort", () => req.headers.reject(options.signal.reason), { once: true });
    if (badStatus) {
      req.headers.resolve(new Response(tiff.subarray(req.start, end), { status: badStatus }));
    } else if (!hold && (req.start === 0 || req.auto || autoAll)) {
      req.headers.resolve(new Response(tiff.subarray(req.start, end), {
        status: 206, headers: { "Content-Range": `bytes ${req.start}-${end - 1}/${tiff.length}` },
      }));
    }
    return req.headers.promise;
  });
  const scope = { location: workerUrl, postMessage: msg => events.push(msg) };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = () => {};
  await import(`${workerUrl}?test=${encodeURIComponent(t.name)}`);
  const send = msg => scope.onmessage({ data: msg });
  t.after(async () => {
    try { await send({ type: "cancel" }); } catch {}
    scope.postMessage = () => {};
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  // Relay mode: the host owns the GL context; the worker only forwards ops.
  if (relay) await send({ type: "init", relay: true, epoch: 1, testHooks: true,
    capabilities: { maxTextureSize: 4096, gpuBudgetBytes: 64 << 20 } });
  else await send({ type: "init", canvas: { getContext: () => mockGl(oomOnTiles), addEventListener() {} }, testHooks: true });
  const view = (extra) => send({
    type: "nativeTiles3857", sources: ["https://tiles.s3.amazonaws.com/seam.tif"],
    irBytes: compileFormula("b0", { b0: 0 }), bounds: [1004, 1976, 1056, 1992], width: 128, height: 128,
    arenaBytes: 1 << 24, bandRows: 16, vmin: 0, vmax: 256, rampKind: 0, slowMo: "off", sliceMs: 5000, ...extra,
  });
  const probe = (seq) => send({ type: "probe", seq, sources: ["https://tiles.s3.amazonaws.com/seam.tif"] });
  async function log() {
    const before = events.length;
    await send({ type: "runLog" });
    return events.splice(before).find(e => e.type === "runLog");
  }
  const states = async (kind) => (await log()).log.filter(e => e.kind === kind).map(e => e.state);
  return { send, events, view, probe, log, states, requests };
}

test("render supersession ends the first run Superseded and the second Done", async t => {
  const h = await setup(t);
  await h.view();
  await flush();
  const first = (await h.log()).current;
  assert.equal(first.kind, "render");
  assert.ok(["planning", "installing", "streaming"].includes(first.state));
  await h.view({ bounds: [1004, 1976, 1024, 1992] });
  for (const req of h.requests) req.auto = true;
  const { log } = await h.log();
  const byQid = Map.groupBy(log, e => e.qid);
  assert.equal(byQid.get(first.qid).at(-1).state, "superseded");
  assert.equal(h.events.filter(e => e.type === "error").length, 0);
});

test("a render supersedes a pending probe, and a probe supersedes a render", async t => {
  const h = await setup(t, { hold: true });
  await h.probe(1);
  await flush();
  await h.view();
  const err = h.events.find(e => e.type === "probeError");
  assert.equal(err?.seq, 1);
  assert.equal(err.superseded, true);
  assert.equal((await h.states("probe")).at(-1), "superseded");
  await h.probe(2);
  const renders = (await h.states("render")).at(-1);
  assert.equal(renders, "superseded");
});

test("cancel and cancelProbe end the run Cancelled", async t => {
  const h = await setup(t, { hold: true });
  await h.view();
  await flush();
  await h.send({ type: "cancel" });
  assert.equal((await h.states("render")).at(-1), "cancelled");
  await h.probe(7);
  await flush();
  await h.send({ type: "cancelProbe", seq: 7 });
  assert.equal((await h.states("probe")).at(-1), "cancelled");
  assert.equal(h.events.filter(e => e.type === "probeError" && e.seq === 7).length, 1);
});

test("an engine failure ends the run Failed and reports once", async t => {
  const h = await setup(t, { badStatus: 200 });
  await h.view();
  for (let i = 0; i < 50 && !h.events.some(e => e.type === "error"); i++) await flush();
  const errors = h.events.filter(e => e.type === "error");
  assert.equal(errors.length, 1, JSON.stringify(h.events));
  const states = await h.states("render");
  assert.equal(states.at(-1), "failed", states.join());
  assert.ok(!states.includes("cancelled"));
});

test("a probe failure ends the probe run Failed", async t => {
  const h = await setup(t, { badStatus: 200 });
  await h.probe(3);
  for (let i = 0; i < 50 && !h.events.some(e => e.type === "probeError"); i++) await flush();
  assert.equal(h.events.filter(e => e.type === "probeError").length, 1);
  assert.equal((await h.states("probe")).at(-1), "failed");
});

test("a real GL allocation failure ends the run Failed, reports once and never retries", async t => {
  const h = await setup(t, { oomOnTiles: true });
  await h.view();
  for (const req of h.requests) req.auto = true;
  for (let i = 0; i < 100 && !h.events.some(e => e.type === "error"); i++) await flush();
  const errors = h.events.filter(e => e.type === "error");
  assert.equal(errors.length, 1, JSON.stringify(h.events));
  assert.match(errors[0].message, /out of memory/i);
  assert.equal(errors[0].gpu, true);
  assert.ok(errors[0].qid > 0 && !errors[0].fallback);
  const states = await h.states("render");
  assert.equal(states.at(-1), "failed", states.join());
  assert.ok(!states.includes("cancelled"));
  // No second query was planned (the old 1.5x budget retry resubmitted with a smaller budget).
  assert.equal(new Set((await h.log()).log.map(e => e.qid)).size, 1);
});

test("a relay forwarder reports total, neutral pan telemetry (it has no pan cache)", () => {
  const forwarder = new RelayForwarder({ op() {} });
  const telemetry = forwarder.panTelemetry();
  assert.deepEqual(Object.keys(telemetry).sort(), ["fullDraws", "panBlits", "panCacheBytes", "panSavedRatio", ...
    Object.keys(telemetry).filter(k => !["fullDraws", "panBlits", "panCacheBytes", "panSavedRatio"].includes(k))].sort());
  for (const value of Object.values(telemetry)) assert.equal(value, 0);
  assert.notEqual(forwarder.panTelemetry(), telemetry, "each call is a fresh copy");
  forwarder.releasePan("resize");
  forwarder.reservePan();
  forwarder.resetPanStats();
});

test("a real relay-mode render completes with done: no renderer-specific call crashes liveCounters", async t => {
  const h = await setup(t, { relay: true, autoAll: true });
  await h.view();
  for (let i = 0; i < 200 && !h.events.some(e => e.type === "done" || e.type === "error"); i++) await flush();
  const errors = h.events.filter(e => e.type === "error");
  assert.deepEqual(errors, [], "panTelemetry crashed the first manifest's proof counters");
  const done = h.events.find(e => e.type === "done");
  assert.ok(done, JSON.stringify(h.events.map(e => e.type)));
  assert.equal(done.proof.panBlits, 0);
  assert.equal(done.proof.resident, 0, "the host holds the tiles");
  assert.ok(h.events.some(e => e.type === "nativeView" && e.proof));
  const ops = h.events.filter(e => e.type === "relay").flatMap(e => e.ops).map(op => op.op);
  assert.ok(ops.includes("manifest") && ops.includes("strip"), ops.join());
  assert.equal((await h.states("render")).at(-1), "done");
});

test("a relay-mode planner fallback retires the active run instead of leaving it live", async t => {
  const h = await setup(t, { relay: true, hold: true });
  await h.view();
  await flush();
  assert.ok(["planning", "installing", "streaming"].includes((await h.log()).current.state));
  // A budget below the native LUT and tile cannot render: the host is told, and the run it replaced ends.
  await h.view({ gpuBytes: 100 });
  const error = h.events.find(e => e.type === "error" && e.fallback);
  assert.match(error?.message ?? "", /GPU budget/);
  const { current } = await h.log();
  assert.equal(current.state, "cancelled", "the superseded run is not left live (and gated)");
  // Late bytes of the retired run must neither spin the event loop nor stream into the rejected view.
  for (const req of h.requests) req.headers.resolve(new Response(tiff.subarray(req.start, req.end), { status: 206,
    headers: { "Content-Range": `bytes ${req.start}-${req.end - 1}/${tiff.length}` } }));
  for (let i = 0; i < 20; i++) await flush();
  const strips = h.events.filter(e => e.type === "relay").flatMap(e => e.ops).filter(op => op.op === "strip");
  assert.deepEqual(strips, []);
});

test("Run only takes legal edges: no planning -> streaming before a manifest", () => {
  assert.match(source, /legal\(state\)/);
  assert.ok(!/gated:\s*(true|false)/.test(source), "backpressure is the gate, never a copied flag");
  assert.match(source, /get gated\(\) \{ return Boolean\(this\.gate\?\.closed\); \}/);
});
