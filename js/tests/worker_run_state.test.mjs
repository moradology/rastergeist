// The worker's run lifecycle is one explicit `Run` state machine whose terminal states come only
// from the session's terminal events. Source invariants plus real-engine transitions.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { responseHeaders } from "../host/fetch_timing.mjs";
import { gpu } from "./gl_mock.mjs";
import { RelayForwarder } from "../../dist/host/relay.js";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const source = await readFile(workerUrl, "utf8");
const [, abiPath] = source.match(/import \{[^}]*Abi[^}]*\} from "([^"]+)"/);
const { Abi, POLL } = await import(new URL(abiPath, workerUrl));
const [, rendererPath] = source.match(/import \{ NativeRenderer \} from "([^"]+)"/);
const { NativeRenderer } = await import(new URL(rendererPath, workerUrl));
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

async function setup(t, { badStatus = 0, hold = false, oomOnTiles = false, relay = false, autoAll = false, location = workerUrl, pagedNative } = {}) {
  const requests = [], events = [];
  let failCommand = null;
  const origInstantiate = WebAssembly.instantiateStreaming;
  t.mock.method(WebAssembly, "instantiateStreaming", async (resp, imports) => {
    const res = await origInstantiate.call(WebAssembly, resp, imports);
    const ex = res.instance.exports;
    const wrapped = {
      ...ex,
      rg_command(handle, inPtr, inLen, outPtr, outCap) {
        if (failCommand && inLen >= 4) {
          const op = new DataView(ex.memory.buffer, inPtr, inLen).getUint32(0, true);
          const msg = failCommand(op);
          if (msg) {
            const bytes = new TextEncoder().encode(msg + "\0");
            new Uint8Array(ex.memory.buffer, outPtr, outCap).set(bytes.subarray(0, outCap));
            return -1;
          }
        }
        return ex.rg_command(handle, inPtr, inLen, outPtr, outCap);
      },
    };
    return { module: res.module, instance: { exports: wrapped } };
  });
  // Each imported worker normally owns a separate Performance instance.
  t.mock.method(performance, "addEventListener", () => {});
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "http/1.1" }]);
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return Promise.resolve(new Response(wasm, { headers: { "Content-Type": "application/wasm" } }));
    }
    const [, start, last] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const end = Math.min(Number(last) + 1, tiff.length);
    const req = { start: Number(start), end, ifMatch: options.headers["If-Match"], signal: options.signal, headers: Promise.withResolvers() };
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
  const scope = { location, postMessage: msg => events.push(msg) };
  const frames = [];
  globalThis.self = scope;
  globalThis.requestAnimationFrame = cb => { frames.push(cb); return frames.length; };
  await import(`${workerUrl}?test=${encodeURIComponent(t.name)}`);
  const send = msg => scope.onmessage({ data: msg });
  t.after(async () => {
    try { await send({ type: "cancel" }); } catch {}
    scope.postMessage = () => {};
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  // Relay mode: the host owns the GL context; the worker only forwards ops.
  const driver = gpu();
  if (relay) await send({ type: "init", relay: true, epoch: 1, testHooks: true,
    capabilities: { maxTextureSize: 4096, maxArrayTextureLayers: 256, pagedNative: true, gpuBudgetBytes: 64 << 20 } });
  else await send({ type: "init", canvas: { getContext: () => driver.gl, addEventListener() {} }, testHooks: true,
    ...(pagedNative !== undefined && { pagedNative }) });
  driver.failPool = oomOnTiles;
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
  async function rendererState() {
    const before = events.length;
    await send({ type: "rendererState" });
    return events.splice(before).find(e => e.type === "rendererState");
  }
  return { send, events, view, probe, log, states, requests, frames, rendererState, setFailCommand(fn) { failCommand = fn; } };
}

test("render supersession ends the first run Superseded and the second Done", async t => {
  const h = await setup(t, { hold: true });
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

test("mosaic and series pass each scene's reader and selection to source resolution", async t => {
  const h = await setup(t, { hold: true });
  const seen = [];
  const resolve = Abi.prototype.resolveSource;
  t.mock.method(Abi.prototype, "resolveSource", function(url, revision, descriptor) {
    seen.push([url, descriptor.sourceKind, descriptor.selection]);
    // Exercise the default WASM with the harness TIFF after checking the ABI boundary.
    return resolve.call(this, url, revision);
  });
  const url = "https://t/manifest.json";
  const scenes = [{url, sourceKind:"kerchunk", selection:"temp"},
    {inputs:[{url, sourceKind:"kerchunk", selection:"pressure"}]}];
  const expected = [[url, "kerchunk", "temp"], [url, "kerchunk", "pressure"]];
  await h.send({type:"inspectSeries", seq:1, fetch:false, scenes, x:1020, y:1980, level:0,
    irBytes:compileFormula("b0",{b0:0})});
  assert.deepEqual(seen.splice(0), expected);
  await h.view({type:"nativeMosaic3857", scenes});
  assert.deepEqual(seen, expected);
});

test("series worker serves a warm-only miss, streams each fetched scene once, then reuses it", async t => {
  const h = await setup(t,{autoAll:true});
  const args = {type:"inspectSeries", x:1020.5,y:1980.5,level:0,
    scenes:[{id:"a",inputs:[{url:"https://t/a.tif"}]},{id:"b",inputs:[{url:"https://t/b.tif",scale:2,addOffset:1}]}],
    irBytes:compileFormula("b0",{b0:0})};
  const run = async (seq,fetch) => {
    await h.send({...args,seq,fetch});
    for(let i=0;i<500;i++) {
      const event=h.events.find(e=>e.seq===seq && (e.type==="seriesError" || e.type==="inspectedSeries"));
      if(event) {assert.equal(event.type,"inspectedSeries",event.message);return event.result;}
      await flush();
    }
    assert.fail("No series result");
  };
  assert.deepEqual((await run(1,false)).samples.map(s=>s.status),["not-resident","not-resident"]);
  assert.equal(h.requests.length,0);
  const fetched=await run(2,true);
  assert.ok(fetched.httpGets > 0 && fetched.bytesFetched > 0);
  assert.deepEqual(fetched.samples.map(s=>s.id),["a","b"]);
  assert.equal(fetched.samples[1].value,2*(1+fetched.samples[0].value));
  assert.equal(h.events.filter(m=>m.type==="seriesSample" && m.seq===2).length,2);
  const gets=h.requests.length;
  const warm=await run(3,false);
  assert.equal(warm.fromCache,2);
  assert.equal(warm.httpGets,0);
  assert.deepEqual(warm.samples,fetched.samples);
  assert.equal(h.requests.length,gets);
});

test("worker folds a viewport composite, reads the same texel, and restyles with zero GETs", async t=>{
  const h=await setup(t,{autoAll:true,relay:true});
  const bounds=[1016,1952,1048,1984], width=32,height=32;
  const x=1020.5,y=1980.5;
  await h.view({type:"nativeMosaic3857",bounds,width,height,
    scenes:[{inputs:[{url:"https://t/a.tif"}]},{inputs:[{url:"https://t/b.tif",scale:2,addOffset:1}]}],
    composite:{op:3,grid:1}});
  for(let i=0;i<1000 && !h.events.some(e=>e.type==="done" || e.type==="error");i++) await flush();
  const done=h.events.find(e=>e.type==="done");
  assert.ok(done,JSON.stringify(h.events.filter(e=>e.type==="error")));
  const ops=h.events.flatMap(e=>e.ops??[]);
  const init=ops.find(o=>o.op==="viewportComposite");
  assert.deepEqual(init?.bounds,bounds);
  assert.ok(done.stats.peakArenaBytes<=1<<24);
  const col=x-bounds[0]-.5, row=bounds[3]-y-.5;
  const patch=ops.find(o=>o.op==="compositePatch" && col>=o.rect[0] && row>=o.rect[1] &&
    col<o.rect[0]+o.rect[2] && row<o.rect[1]+o.rect[3]);
  assert.ok(patch);
  const word=patch.values[(row-patch.rect[1])*patch.rect[2]+col-patch.rect[0]];
  await h.send({type:"inspect",x,y,seq:10});
  const hit=h.events.find(e=>e.type==="inspected" && e.seq===10)?.exact;
  assert.ok(hit?.valid);
  assert.equal(word,(new Uint32Array(Float32Array.of(hit.value).buffer)[0]^0x7f800000)>>>0);
  const gets=h.requests.length;
  await h.send({type:"nativeStyle",seq:11,style:{vmin:1,vmax:64}});
  assert.equal(h.events.find(e=>e.type==="nativeStyled" && e.seq===11)?.applied,true);
  assert.equal(h.requests.length,gets);
});

for (const mode of ["first-valid","best"]) test(`calibrated ${mode} publishes one native layer and reads the calibrated winner`, async t=>{
  const h=await setup(t,{autoAll:true,relay:true});
  const url="https://t/a.tif", env={b0:0,b1:1};
  const scenes=[
    {inputs:[{url,scale:2,addOffset:1},{url,scale:1}]},
    {inputs:[{url,scale:3,addOffset:2},{url,scale:-1}]},
  ];
  await h.view({type:"nativeMosaic3857",scenes,irBytes:compileFormula("b0",env),
    ...(mode==="best" ? {composite:{op:5,keyIr:compileFormula("b1",env),maximize:true}} : {})});
  for(let i=0;i<1000&&!h.events.some(e=>e.type==="done"||e.type==="error");i++) await flush();
  assert.ok(h.events.some(e=>e.type==="done"),JSON.stringify(h.events.filter(e=>e.type==="error")));
  const ops=h.events.flatMap(e=>e.ops??[]);
  const manifest=ops.find(o=>o.op==="manifest");
  assert.ok(manifest);
  const header=new DataView(manifest.bytes.buffer,manifest.bytes.byteOffset);
  assert.equal(header.getUint32(8,true)&33,32);
  assert.equal(header.getUint32(16,true),1);
  const x=1020.5,y=1980.5;
  await h.send({type:"inspect",x,y,seq:20});
  await h.send({type:"inspectSeries",x,y,seq:21,fetch:false,level:0xffffffff,
    scenes:[{inputs:[{url}]}],irBytes:compileFormula("b0",env)});
  const raw=h.events.find(e=>e.seq===21&&e.type==="inspectedSeries").result.samples[0].raw;
  const actual=h.events.find(e=>e.seq===20&&e.type==="inspected").exact;
  assert.ok(raw>0 && actual?.valid);
  assert.equal(actual.value,mode==="best" ? (raw+1)*2 : (raw+2)*3);
  assert.equal(actual.scene,mode==="best" ? 0 : 1);
});

test("fresh worker native Min, forced viewport, 0-GET restyle, and fetching inspectSeries preserve display readout", async t => {
  const h = await setup(t, { autoAll: true, relay: true });
  const env = { b0: 0 };
  const irBytes = compileFormula("b0", env);
  const bounds = [1016, 1952, 1048, 1984], width = 32, height = 32;
  const x = 1020.5, y = 1980.5;
  const waitFor = async (pred) => {
    for (let i = 0; i < 1000 && !h.events.some(pred); i++) await flush();
    const hit = h.events.find(pred);
    assert.ok(hit, JSON.stringify(h.events.filter(e => e.type === "error" || e.type === "seriesError")));
    return hit;
  };

  // 1. Native Min composite (grid: 0 = auto/native)
  const scenes = [
    { inputs: [{ url: "https://t/min-a.tif", scale: 2 }] },
    { inputs: [{ url: "https://t/min-b.tif", scale: 1 }] },
  ];
  await h.view({ type: "nativeMosaic3857", bounds, width, height, scenes, irBytes, composite: { op: 1, grid: 0 } });
  await waitFor(e => e.type === "done");
  await h.send({ type: "inspect", x, y, seq: 100 });
  const nativeHit = (await waitFor(e => e.type === "inspected" && e.seq === 100)).exact;
  assert.ok(nativeHit?.valid);
  assert.equal(nativeHit.value, 59);

  // 2. Forced viewport Min composite (grid: 1 = viewport)
  const doneBefore = h.events.filter(e => e.type === "done").length;
  await h.view({ type: "nativeMosaic3857", bounds, width, height, scenes, irBytes, composite: { op: 1, grid: 1 } });
  await waitFor(() => h.events.filter(e => e.type === "done").length > doneBefore);
  await h.send({ type: "inspect", x, y, seq: 101 });
  const viewportHit = (await waitFor(e => e.type === "inspected" && e.seq === 101)).exact;
  assert.ok(viewportHit?.valid);
  assert.equal(viewportHit.value, 59);

  // 3. Restyle with 0 GETs
  const getsBeforeStyle = h.requests.length;
  await h.send({ type: "nativeStyle", seq: 102, style: { vmin: 10, vmax: 120 } });
  const styled = await waitFor(e => e.type === "nativeStyled" && e.seq === 102);
  assert.equal(styled.applied, true);
  assert.equal(h.requests.length, getsBeforeStyle);

  // 4. Fetching inspectSeries on a different scene/URL with different calibration
  await h.send({
    type: "inspectSeries", x, y, seq: 103, fetch: true, level: 0xfffffffe,
    scenes: [{ inputs: [{ url: "https://t/other-drill.tif", scale: 3 }] }],
    irBytes,
  });
  const drill = await waitFor(e => e.type === "inspectedSeries" && e.seq === 103);
  assert.equal(drill.result.samples.length, 1);
  assert.equal(drill.result.samples[0].valid, true);
  assert.equal(drill.result.samples[0].value, 177);
  assert.ok(drill.result.httpGets > 0);

  // 5. Inspect original display again: must preserve viewport Min readout (59, not 177)
  await h.send({ type: "inspect", x, y, seq: 104 });
  const afterDrill = (await waitFor(e => e.type === "inspected" && e.seq === 104)).exact;
  assert.ok(afterDrill?.valid);
  assert.equal(afterDrill.value, 59);
});

test("Scalar ramp 4 (NLCD) -> RGB -> Scalar ramp 4 preserves lutAlphaOpaque = false", async t => {
  const h = await setup(t, { autoAll: true });
  const ir = compileFormula("b0", { b0: 0 });
  const waitDone = async (after) => {
    for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length <= after; i++) await flush();
    for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length <= after; i++) {
      await new Promise(r => setTimeout(r, 2));
    }
    assert.ok(h.events.filter(e => e.type === "done").length > after, JSON.stringify(h.events.filter(e => e.type === "error")));
  };
  const state = async () => {
    const before = h.events.length;
    await h.send({ type: "rendererState" });
    return h.events.slice(before).find(e => e.type === "rendererState");
  };

  // 1. Scalar with NLCD (rampKind: 4) — LUT has alpha < 255 entries so lutAlphaOpaque = false.
  await h.view({ rampKind: 4, discrete: false, resample: 1 });
  await waitDone(0);
  let s = await state();
  assert.equal(s.lutAlphaOpaque, false);
  assert.equal(s.lutOpaque, false);

  // 2. Switch to RGB — must set lutOpaque = true without clobbering lutAlphaOpaque.
  await h.view({ irBytes: null, rgbIrBytes: [ir, ir, ir], gamma: 1, resample: 1 });
  await waitDone(1);
  s = await state();
  assert.equal(s.lutOpaque, true);
  assert.equal(s.lutAlphaOpaque, false, "RGB must not overwrite lutAlphaOpaque");

  // 3. Switch back to Scalar ramp 4 (discrete: false) — LUT upload is skipped (same rampKind),
  //    so lutOpaque must still observe lutAlphaOpaque === false.
  await h.view({ rampKind: 4, discrete: false, resample: 1 });
  await waitDone(2);
  s = await state();
  assert.equal(s.lutAlphaOpaque, false);
  assert.equal(s.lutOpaque, false, "Scalar ramp 4 after RGB must preserve lutOpaque = false");
});

test("invalid nativeStyle rejects before mutating replayToken", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view({ rampKind: 2, resample: 1 });
  for (let i = 0; i < 500 && !h.events.some(e => e.type === "done"); i++) await flush();
  const state = async () => {
    const before = h.events.length;
    await h.send({ type: "rendererState" });
    return h.events.slice(before).find(e => e.type === "rendererState");
  };
  const before = await state();
  assert.equal(before.replayStyle.rampKind, 2);

  // Invalid paletteBytes length must throw, reply applied: false, and leave replayToken untouched.
  await assert.rejects(
    () => h.send({ type: "nativeStyle", seq: 201, style: { paletteBytes: new Uint8Array(10) } }),
    /1024-byte Uint8Array/
  );
  assert.equal(h.events.find(e => e.type === "nativeStyled" && e.seq === 201)?.applied, false);
  assert.deepEqual((await state()).replayStyle, before.replayStyle, "invalid paletteBytes must not poison replayToken");

  // Invalid rampKind must throw, reply applied: false, and leave replayToken untouched.
  await assert.rejects(
    () => h.send({ type: "nativeStyle", seq: 202, style: { rampKind: 99 } }),
    /Invalid native color ramp/
  );
  assert.equal(h.events.find(e => e.type === "nativeStyled" && e.seq === 202)?.applied, false);
  assert.deepEqual((await state()).replayStyle, before.replayStyle, "invalid rampKind must not poison replayToken");
});

test("coalesced nativeStyle and mesh edits do not drop deferred filterUpgrade replan", async t => {
  const h = await setup(t, { autoAll: true });
  const scenes = [
    { inputs: [{ url: "https://t/a.tif" }] },
    { inputs: [{ url: "https://t/b.tif" }] },
  ];
  await h.view({ type: "nativeMosaic3857", scenes, rampKind: 0, resample: 0 });
  for (let i = 0; i < 500 && !h.events.some(e => e.type === "done"); i++) await flush();
  const state = async () => {
    const before = h.events.length;
    await h.send({ type: "rendererState" });
    return h.events.slice(before).find(e => e.type === "rendererState");
  };
  let s = await state();
  assert.equal(s.planned?.kind, "mosaic");
  assert.equal(s.planned?.bilinear, false);
  assert.equal(s.filter, "nearestPending");

  const doneBefore = h.events.filter(e => e.type === "done").length;
  // Same-tick: toggle bilinear (schedules deferred replan with filterUpgrade), then immediately
  // drag vmin/vmax and toggle mesh overlay before the macrotask fires.
  await h.send({ type: "nativeStyle", seq: 301, style: { resample: 1 } });
  await h.send({ type: "nativeStyle", seq: 302, style: { vmin: 10, vmax: 200 } });
  await h.send({ type: "mesh", enabled: false });

  // Wait for the deferred replan to fire and complete.
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length <= doneBefore; i++) {
    await new Promise(r => setTimeout(r, 2));
  }
  assert.ok(h.events.filter(e => e.type === "done").length > doneBefore, "deferred filterUpgrade replan must not be dropped");
  s = await state();
  assert.equal(s.planned?.bilinear, true);
  assert.equal(s.bilinear, true, "must not be stranded in nearest mode");
  assert.equal(s.filter, "exact");
});

test("calibrated first-valid composite has planned.kind === composite and never replans on style-only edits", async t => {
  const h = await setup(t, { autoAll: true, relay: true });
  const scenes = [
    { inputs: [{ url: "https://t/a.tif", scale: 2, addOffset: 1 }] },
    { inputs: [{ url: "https://t/b.tif", scale: 3, addOffset: 2 }] },
  ];
  await h.view({ type: "nativeMosaic3857", scenes, rampKind: 0, resample: 0 });
  for (let i = 0; i < 500 && !h.events.some(e => e.type === "done"); i++) await flush();
  const before = h.events.length;
  await h.send({ type: "rendererState" });
  const s = h.events.slice(before).find(e => e.type === "rendererState");
  assert.equal(s.planned?.kind, "composite");

  const doneBefore = h.events.filter(e => e.type === "done").length;
  await h.send({ type: "nativeStyle", seq: 401, style: { resample: 1, rampKind: 4, discrete: false } });
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 2));
  assert.equal(h.events.filter(e => e.type === "done").length, doneBefore, "calibrated composite must never replan on style-only edits");
});

test("malformed installHeaderPack and attachBlockStats emit scoped packError/statsError instead of error", async t => {
  const h = await setup(t, { autoAll: true });
  await h.send({ type: "installHeaderPack", bytes: null, trust: "verified" });
  await h.send({ type: "attachBlockStats", source: "https://t/a.tif", bytes: null });
  assert.ok(h.events.some(e => e.type === "packError"), "malformed pack must emit packError");
  assert.ok(h.events.some(e => e.type === "statsError"), "malformed stats must emit statsError");
  assert.equal(h.events.filter(e => e.type === "error").length, 0, "must not emit unscoped error");
});

for (const mode of ["single", "rgb", "rgb mosaic"]) test(`input calibration agrees with series for ${mode}`, async t => {
  const h = await setup(t, { autoAll: true, relay: true });
  const url = "https://t/calibration.tif", x = 1020.5, y = 1980.5;
  const ir = compileFormula("b0", { b0: 0 });
  for (const scale of [2, 3]) {
    h.events.length = 0;
    const inputs = [{ url, scale, addOffset: 1 }];
    await h.view({
      ...(mode === "rgb mosaic" ? { type: "nativeMosaic3857", scenes: [{ inputs }, { inputs }] }
        : { sources: [url], inputs }),
      ...(mode === "single" ? { irBytes: ir } : { irBytes: null, rgbIrBytes: [ir, ir, ir], gamma: 1 }),
    });
    for (let n = 0; n < 2000 && !h.events.some(e => e.type === "done" || e.type === "error"); n++) await flush();
    assert.ok(h.events.some(e => e.type === "done"), h.events.find(e => e.type === "error")?.message);
    await h.send({ type: "inspect", x, y, seq: 20 });
    await h.send({ type: "inspectSeries", x, y, seq: 21, fetch: false, level: 0xffffffff, irBytes: ir });
    const hit = h.events.find(e => e.type === "inspected").exact;
    const samples = h.events.find(e => e.type === "inspectedSeries").result.samples;
    // seam_3857 at (20,19) is 1 + 20 + 2*19.
    const expected = (59 + 1) * scale;
    assert.equal(hit.raw, 59);
    if (mode === "single") assert.equal(hit.value, expected);
    else assert.deepEqual(hit.rgb, [expected, expected, expected]);
    assert.deepEqual(samples.map(s => s.value), Array(mode === "rgb mosaic" ? 2 : 1).fill(expected));
  }
  assert.deepEqual(ir, compileFormula("b0", { b0: 0 }));
});

test("RGB scene order and calibration stay aligned across warm edits and repeated bindings", async t => {
  const h = await setup(t, { autoAll: true, relay: true });
  const ir = compileFormula("b0", { b0: 0 });
  const url = "https://t/a", x = 1020.5, y = 1980.5;
  for (const scales of [[2, 3], [3, 2], [3, 4]]) {
    h.events.length = 0;
    const scenes = scales.map(scale => ({ inputs: [{ url, scale, addOffset: 1 }] }));
    await h.view({ type: "nativeMosaic3857", scenes, irBytes: null, rgbIrBytes: [ir, ir, ir], gamma: 1 });
    for (let i = 0; i < 2000 && !h.events.some(e => e.type === "done" || e.type === "error"); i++) await flush();
    assert.ok(h.events.some(e => e.type === "done"), h.events.find(e => e.type === "error")?.message);
    await h.send({ type: "inspect", x, y, seq: 21 });
    await h.send({ type: "inspectSeries", x, y, seq: 22, fetch: false, level: 0xffffffff, irBytes: ir });
    const hit = h.events.find(e => e.type === "inspected").exact;
    assert.equal(hit.scene, 1);
    assert.deepEqual(hit.rgb, Array(3).fill(60 * scales[1]));
    const { samples } = h.events.find(e => e.type === "inspectedSeries").result;
    assert.deepEqual(samples.map(s => s.value), scales.map(scale => 60 * scale));
  }
});

test("rejected calibration cannot drill or replay the previous source", async t => {
  const h = await setup(t, { autoAll: true, relay: true });
  await h.view({ viewportId: 1 });
  for (let i = 0; i < 2000 && !h.events.some(e => e.type === "done"); i++) await flush();
  assert.ok(h.events.some(e => e.type === "done"));
  h.events.length = 0;
  const irBytes = compileFormula("b0 + 4", { b0: 0 });
  await h.view({ viewportId: 2, inputs: [{ url: "https://t/new", scale: Infinity }], irBytes });
  assert.ok(h.events.some(e => e.type === "error" && e.viewportId === 2));
  await h.send({ type: "inspectSeries", seq: 9, x: 1020.5, y: 1980.5, level: 0xffffffff, fetch: false, irBytes });
  assert.ok(h.events.some(e => e.type === "seriesError" && e.seq === 9));
  await h.send({ type: "relayResync", epoch: 2 });
  await flush();
  assert.ok(!h.events.some(e => e.viewportId === 1));
});

for (const kind of ["probe", "pointSeries"]) {
  for (const stage of ["transport", "submit"]) {
    test(`${kind} failure during ${stage} never strands a retiring predecessor and subsequent renders succeed`, async t => {
      const h = await setup(t, { hold: true, relay: true });
      await h.view();
      await flush();
      const before = await h.rendererState();
      assert.equal(before.live, true);
      assert.equal(before.retiring, false);

      // Opcode 3 = setTransport (configureTransport), opcode 16 = submit (abi.submit).
      const targetOp = stage === "transport" ? 3 : 16;
      let armed = true;
      h.setFailCommand((op) => {
        if (armed && op === targetOp) {
          armed = false;
          return `injected ${stage} failure`;
        }
        return null;
      });

      if (kind === "probe") {
        await h.probe(41);
        const err = h.events.find(e => e.type === "probeError" && e.seq === 41);
        assert.match(err?.message ?? "", new RegExp(`injected ${stage} failure`));
      } else {
        await h.send({
          type: "inspectSeries",
          seq: 42,
          x: 1020.5,
          y: 1980.5,
          level: 0,
          fetch: true,
          scenes: [{ id: "a", inputs: [{ url: "https://tiles.s3.amazonaws.com/seam.tif" }] }],
          irBytes: compileFormula("b0", { b0: 0 }),
        });
        const err = h.events.find(e => e.type === "seriesError" && e.seq === 42);
        assert.match(err?.message ?? "", new RegExp(`injected ${stage} failure`));
      }

      const after = await h.rendererState();
      assert.ok(!(after.live && after.retiring), "must never strand a live+retiring predecessor run");
      if (stage === "transport") {
        // Transport setup runs before settle, so the predecessor stays active and undisturbed.
        assert.equal(after.live, true);
        assert.equal(after.retiring, false);
      } else {
        // Submit fails after settle, so the predecessor must be aborted cleanly through the session.
        assert.equal(after.live, false);
        assert.equal((await h.log()).current.state, "cancelled");
      }

      // Subsequent renders work cleanly to completion.
      h.events.length = 0;
      await h.view({ bounds: [1004, 1976, 1024, 1992] });
      for (let i = 0; i < 400 && !h.events.some(e => e.type === "done" || e.type === "error"); i++) {
        for (const req of h.requests) {
          if (!req.resolved && !req.signal.aborted) {
            req.resolved = true;
            req.headers.resolve(new Response(tiff.subarray(req.start, req.end), {
              status: 206, headers: { "Content-Range": `bytes ${req.start}-${req.end - 1}/${tiff.length}` },
            }));
          }
        }
        await flush();
      }
      assert.ok(h.events.some(e => e.type === "done"), JSON.stringify(h.events.filter(e => e.type === "error")));
    });
  }
}

test("RelayForwarder suppresses style ops and byte accounting while suspended", () => {
  const ops = [];
  const sink = { suspended: true, inflight: 0, op(op, transfer = [], bytes = 0) { ops.push(op); this.inflight += bytes; } };
  const forwarder = new RelayForwarder(sink);
  const lut = new Uint8Array(1024).fill(255);
  for (let i = 0; i < 200; i++) {
    forwarder.style(i, i + 100, i % 2 === 0, lut, false);
  }
  assert.equal(ops.length, 0);
  assert.equal(sink.inflight, 0);
  assert.equal(forwarder.bilinear, false);

  sink.suspended = false;
  forwarder.style(10, 200, true, lut, true);
  assert.equal(ops.length, 1);
  assert.equal(ops[0].op, "style");
  assert.equal(sink.inflight, 1024);
  assert.equal(forwarder.bilinear, true);
});

test("hundreds of style and palette updates while relay-suspended emit 0 ops, 0 inflight growth, and restore cleanly", async t => {
  const h = await setup(t, { relay: true, autoAll: true });
  await h.view();
  for (let i = 0; i < 200 && !h.events.some(e => e.type === "done" || e.type === "error"); i++) await flush();
  assert.ok(h.events.some(e => e.type === "done"), JSON.stringify(h.events.filter(e => e.type === "error")));

  // Acknowledge all epoch-1 relay traffic so inflight starts at 0.
  const epoch1Bytes = h.events.filter(e => e.type === "relay" && e.epoch === 1).reduce((s, e) => s + e.bytes, 0);
  await h.send({ type: "relayAck", epoch: 1, bytes: epoch1Bytes });
  assert.equal((await h.rendererState()).relayInflight, 0);

  // Suspend relay (e.g. MapLibre WebGL context loss) and spam 250 style/palette updates.
  await h.send({ type: "relaySuspend" });
  const beforeSuspendEvents = h.events.length;
  const finalPalette = new Uint8Array(1024);
  for (let i = 0; i < 256; i++) {
    finalPalette[4 * i] = i;
    finalPalette[4 * i + 1] = 255 - i;
    finalPalette[4 * i + 2] = (i * 3) & 255;
    finalPalette[4 * i + 3] = 255;
  }

  for (let i = 1; i <= 250; i++) {
    const isFinal = i === 250;
    const style = isFinal
      ? { vmin: 12, vmax: 234, resample: 0, paletteBytes: finalPalette, discrete: true }
      : i % 2 === 0
        ? { vmin: i, vmax: i + 100, resample: 1, rampKind: i % 5 }
        : { vmin: i, vmax: i + 50, resample: 0, paletteBytes: new Uint8Array(1024).fill(i & 255), discrete: true };
    await h.send({ type: "nativeStyle", seq: i, style });
  }
  await flush();

  const duringSuspend = h.events.slice(beforeSuspendEvents);
  const styled = duringSuspend.filter(e => e.type === "nativeStyled");
  assert.equal(styled.length, 250);
  assert.ok(styled.every(e => e.applied === true), "every style update is still retained and acknowledged");
  const suspendedRelay = duringSuspend.filter(e => e.type === "relay");
  assert.equal(suspendedRelay.length, 0, "no renderer ops transmitted while suspended");

  const suspendedState = await h.rendererState();
  assert.equal(suspendedState.relaySuspended, true);
  assert.equal(suspendedState.relayInflight, 0, "no inflight credit growth while suspended");
  assert.deepEqual(suspendedState.replayStyle, {
    rampKind: 3,
    paletteBytes: 1024,
    discrete: true,
    resample: 0,
  });

  // Restore via relayResync on epoch 2: final retained style + 1024-byte LUT are applied cleanly.
  const beforeResyncEvents = h.events.length;
  await h.send({ type: "relayResync", epoch: 2 });
  for (let i = 0; i < 200 && !h.events.slice(beforeResyncEvents).some(e => e.type === "done" || e.type === "error"); i++) await flush();
  const afterResync = h.events.slice(beforeResyncEvents);
  assert.deepEqual(afterResync.filter(e => e.type === "error"), []);
  assert.ok(afterResync.some(e => e.type === "done" && e.epoch === 2));

  const styleOps = afterResync
    .filter(e => e.type === "relay" && e.epoch === 2)
    .flatMap(e => e.ops)
    .filter(op => op.op === "style");
  assert.ok(styleOps.length >= 1, "resync emits the retained style op");
  const finalOp = styleOps.at(-1);
  assert.equal(finalOp.min, 12);
  assert.equal(finalOp.max, 234);
  assert.equal(finalOp.bilinear, false);
  assert.equal(finalOp.discrete, true);
  assert.equal(finalOp.lut?.byteLength, 1024);
  assert.deepEqual(finalOp.lut, finalPalette);
});

function probeResponse(req, body, headers = {}) {
  return new Response(body, { status: 206, headers: {
    "Content-Range": `bytes ${req.start}-${req.end - 1}/${tiff.length}`, ...headers,
  } });
}

async function waitForProbe(h) {
  for (let i = 0; i < 100; i++) {
    const result = h.events.find(e => e.type === "probed" || e.type === "probeError");
    if (result) return result;
    await flush();
  }
  assert.fail("probe did not settle");
}

test("CORS accepts hidden Content-Range with Last-Modified but rejects malformed exposed ranges", () => {
  const modified = "Thu, 01 Jan 1970 00:00:02 GMT";
  const headers = new Headers({ "Last-Modified": modified, "Content-Length": "10" });
  const parse = () => responseHeaders({ type: "cors", status: 206, headers }, 1n, 10n, 19n);
  assert.deepEqual(parse(), {
    fetchId: 1n, status: 206, crStart: 10n, crEnd: 19n, completeLength: null, len: 10n, validator: modified,
    etag: null, lastModifiedSecs: 2n,
  });
  for (const range of ["", "bytes 10-19/*", "bytes 10-19/19", "bytes 19-10/20", "invalid"]) {
    headers.set("Content-Range", range);
    assert.throws(parse, /Content-Range/);
  }
});

for (const range of [null, "bytes 0-3/*", "bytes 0-3/18446744073709551616", "bytes 0-3/4junk"]) {
  test(`probe rejects an unverifiable Content-Range (${range})`, async t => {
    const h = await setup(t, { hold: true });
    await h.probe(1);
    h.requests[0].headers.resolve(new Response(tiff, {
      status: 206, headers: range ? { "Content-Range": range } : {},
    }));
    assert.equal((await waitForProbe(h)).type, "probeError");
    assert.equal(h.requests.length, 1);
  });
}

for (const delta of [-1, 1]) {
  test(`metadata probe rejects a body length off by ${delta}`, async t => {
    const h = await setup(t, { hold: true });
    await h.probe(1);
    const [first] = h.requests;
    const body = delta < 0 ? tiff.subarray(0, -1) : Buffer.concat([tiff, Buffer.of(0)]);
    first.headers.resolve(probeResponse(first, body));
    assert.equal((await waitForProbe(h)).type, "probeError");
  });
}

for (const mode of ["resume", "clean EOF", "412", "changed", "wrong offset", "wrong total", "wrong length", "second reset", "weak", "no validator"]) {
  test(`mid-body disconnect with ${mode}`, async t => {
    const h = await setup(t, { hold: true });
    await h.probe(1);
    const [first] = h.requests;
    const prefix = 173;
    const disconnect = start => new ReadableStream({
      start(c) { c.enqueue(tiff.subarray(start, start + prefix)); },
      pull(c) { if (mode === "clean EOF") c.close(); else c.error(new TypeError("connection reset")); },
    });
    const pinned = mode !== "weak" && mode !== "no validator";
    first.headers.resolve(probeResponse(first, disconnect(0),
      pinned ? { ETag: '"one"' } : mode === "weak" ? { ETag: 'W/"one"' } : {}));
    if (pinned) {
      for (let i = 0; i < 50 && h.requests.length === 1; i++) await flush();
      const second = h.requests[1];
      assert.equal(second?.ifMatch, '"one"');
      assert.equal(second.start, prefix);
      assert.equal(second.end, first.end);
      second.headers.resolve(mode === "412" ? new Response(null, { status: 412 }) :
        probeResponse(second, mode === "second reset" ? disconnect(prefix) : tiff.subarray(prefix), {
          ETag: mode === "changed" ? '"two"' : '"one"',
          ...(mode === "wrong total" ? { "Content-Range": `bytes ${prefix}-${first.end - 1}/${tiff.length + 1}` } : {}),
          ...(mode === "wrong length" ? { "Content-Length": String(tiff.length) } : {}),
          ...(mode === "wrong offset" ? { "Content-Range": `bytes 0-${first.end - 1}/${tiff.length}` } : {}),
        }));
    }
    assert.equal((await waitForProbe(h)).type, (mode === "resume" || mode === "clean EOF") ? "probed" : "probeError");
    assert.equal(h.requests.length, pinned ? 2 : 1);
  });
}

for (const [strong, sameOrigin] of [[true, true], [true, false], [false, false]]) {
  test(`metadata pins ${strong ? "ETag" : "Last-Modified"} on a ${sameOrigin ? "same" : "cross"}-origin block GET`, async t => {
    const location = sameOrigin ? new URL("https://tiles.s3.amazonaws.com/worker.js") : workerUrl;
    const h = await setup(t, { hold: true, location });
    await h.view({ slowMo: "paced" }); // Force a separate GET even for tiles inside the probe.
    const [first] = h.requests;
    assert.equal(first.ifMatch, undefined);
    const headers = strong ? { ETag: '"version-1"' } : { "Last-Modified": "Thu, 01 Jan 1970 00:00:02 GMT" };
    first.headers.resolve(probeResponse(first, tiff.subarray(first.start, first.end), headers));
    for (let i = 0; i < 100 && h.requests.length === 1; i++) await flush();
    const block = h.requests[1];
    assert.ok(block?.start > 0);
    assert.equal(block.ifMatch, sameOrigin && strong ? headers.ETag : undefined);
    block.headers.resolve(sameOrigin ? new Response(null, { status: 412 }) :
      probeResponse(block, tiff.subarray(block.start, block.end), strong ? { ETag: '"version-2"' } : { "Last-Modified": "Thu, 01 Jan 1970 00:00:03 GMT" }));
    for (let i = 0; i < 100 && !h.events.some(e => e.type === "error"); i++) await flush();
    const errors = h.events.filter(e => e.type === "error");
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, sameOrigin ? /412/ : /validator changed/);
    assert.equal((await h.states("render")).at(-1), "failed");
  });
}

async function waitDoneCount(h, count) {
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length < count; i++) {
    for (const frame of h.frames.splice(0)) frame(performance.now());
    await flush();
  }
  for (let i = 0; i < 100 && h.events.filter(e => e.type === "done").length < count; i++) {
    for (const frame of h.frames.splice(0)) frame(performance.now());
    await new Promise(r => setTimeout(r, 2));
  }
  assert.ok(h.events.filter(e => e.type === "done").length >= count, JSON.stringify(h.events.filter(e => e.type === "error")));
}

test("one-shot coldReload/forceReplay applies to initial run but is stripped from replayToken", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view();
  await waitDoneCount(h, 1);
  const warmGets = h.requests.length;
  assert.ok(warmGets > 0);

  // Initial clearCache-style submit with coldReload + forceReplay MUST re-fetch.
  await h.view({ coldReload: true, forceReplay: true });
  await waitDoneCount(h, 2);
  const afterColdGets = h.requests.length;
  assert.ok(afterColdGets > warmGets, "initial coldReload submit must re-fetch from network");

  // Subsequent tab hide/show replay uses replayToken.msg and must NOT trigger another cold reload.
  await h.send({ type: "visibility", hidden: true });
  await h.send({ type: "visibility", hidden: false });
  await waitDoneCount(h, 3);
  assert.equal(h.requests.length, afterColdGets, "tab hide/show replay must not re-trigger coldReload");
});

test("deferred coldReload submitted while hidden executes cold once on show, then stays warm", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view();
  await waitDoneCount(h, 1);
  const warmGets = h.requests.length;
  assert.ok(warmGets > 0);

  // Hide the tab, then submit a clearCache-style coldReload while hidden.
  await h.send({ type: "visibility", hidden: true });
  await h.view({ coldReload: true, forceReplay: true });
  assert.equal(h.requests.length, warmGets, "hidden submit must stay deferred");

  // Showing the tab must execute the deferred coldReload ONCE (re-fetching from network).
  await h.send({ type: "visibility", hidden: false });
  await waitDoneCount(h, 2);
  const afterDeferredColdGets = h.requests.length;
  assert.ok(afterDeferredColdGets > warmGets, "deferred coldReload must still execute cold on show");

  // A second hide/show must stay warm (one-shot flags consumed when runQuery started).
  await h.send({ type: "visibility", hidden: true });
  await h.send({ type: "visibility", hidden: false });
  await waitDoneCount(h, 3);
  assert.equal(h.requests.length, afterDeferredColdGets, "second hide/show must stay warm");
});

test("cancelled probe reports superseded: false, cancelled: true and preserves replayToken", async t => {
  const h = await setup(t, { hold: true });
  await h.view();
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length < 1; i++) {
    for (const req of h.requests) {
      if (!req.resolved) {
        req.resolved = true;
        req.headers.resolve(probeResponse(req, tiff.subarray(req.start, req.end)));
      }
    }
    for (const frame of h.frames.splice(0)) frame(performance.now());
    await flush();
  }
  assert.equal(h.events.filter(e => e.type === "done").length, 1);

  // Start a probe for a different URL; hold: true keeps its fetch in-flight.
  await h.send({ type: "probe", seq: 77, sources: ["https://tiles.s3.amazonaws.com/other.tif"] });
  await flush();
  await h.send({ type: "visibility", hidden: true });

  const err = h.events.find(e => e.type === "probeError" && e.seq === 77);
  assert.ok(err, "cancelled probe must emit probeError");
  assert.equal(err.superseded, false, "cancelled probe must not claim superseded: true");
  assert.equal(err.cancelled, true, "cancelled probe must report cancelled: true");
  assert.match(err.message, /cancel/i);

  // Showing the tab again must still replay the previously displayed layer (replayToken preserved).
  const doneBefore = h.events.filter(e => e.type === "done").length;
  await h.send({ type: "visibility", hidden: false });
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length <= doneBefore; i++) {
    for (const req of h.requests) {
      if (!req.resolved) {
        req.resolved = true;
        req.headers.resolve(probeResponse(req, tiff.subarray(req.start, req.end)));
      }
    }
    for (const frame of h.frames.splice(0)) frame(performance.now());
    await flush();
  }
  assert.ok(h.events.filter(e => e.type === "done").length > doneBefore, "replayToken must survive a cancelled probe");
});

test("bilinear filterUpgrade interrupted by probe does not strand planned.bilinear or nearest sampling", async t => {
  const h = await setup(t, { autoAll: true });
  const scenes = [
    { inputs: [{ url: "https://t/a.tif" }] },
    { inputs: [{ url: "https://t/b.tif" }] },
  ];
  await h.view({ type: "nativeMosaic3857", scenes, rampKind: 0, resample: 0 });
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length < 1; i++) await flush();
  let s = await h.rendererState();
  assert.equal(s.planned?.bilinear, false);
  assert.equal(s.filter, "nearestPending");

  // Pause the upgrade run's poll so it stays in-flight when probe() interrupts it.
  let holdUpgrade = true;
  const origPoll = Abi.prototype.poll;
  t.mock.method(Abi.prototype, "poll", function (...args) {
    if (holdUpgrade) return { code: 0 };
    return origPoll.apply(this, args);
  });

  await h.send({ type: "nativeStyle", seq: 501, style: { resample: 1 } });
  await new Promise(r => setTimeout(r, 10));

  s = await h.rendererState();
  assert.equal(s.filter, "upgrading");
  assert.equal(s.bilinear, false, "upgrade samples nearest while in-flight");
  assert.equal(s.planned?.bilinear, false, "planned.bilinear must not be stamped true before upgrade finishes");

  // Interrupt the in-flight upgrade with a probe().
  holdUpgrade = false;
  await h.probe(502);
  for (let i = 0; i < 500 && !h.events.some(e => e.type === "probed" && e.seq === 502); i++) await flush();

  s = await h.rendererState();
  assert.equal(s.planned?.bilinear, false, "interrupted upgrade must leave planned.bilinear false");
  assert.equal(s.bilinear, true, "interrupted upgrade by probe must restore desired bilinear style");

  // Subsequent nativeStyle with bilinear still desired must replan and complete the upgrade.
  const doneBefore = h.events.filter(e => e.type === "done").length;
  await h.send({ type: "nativeStyle", seq: 503, style: { vmin: 5, vmax: 200 } });
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length <= doneBefore; i++) {
    await new Promise(r => setTimeout(r, 2));
  }
  assert.ok(h.events.filter(e => e.type === "done").length > doneBefore, "needsReplan must re-trigger bilinear upgrade");
  s = await h.rendererState();
  assert.equal(s.planned?.bilinear, true);
  assert.equal(s.bilinear, true);
  assert.equal(s.filter, "exact");
});

test("RGB mosaic bilinear filterUpgrade interrupted by probe does not prematurely claim completion", async t => {
  const h = await setup(t, { autoAll: true });
  const scenes = [
    { inputs: [{ url: "https://t/a.tif" }] },
    { inputs: [{ url: "https://t/b.tif" }] },
  ];
  const ch = compileFormula("b0", { b0: 0 });
  await h.view({
    type: "nativeMosaic3857",
    scenes,
    irBytes: null,
    rgbIrBytes: [ch, ch, ch],
    gamma: 1.0,
    resample: 0,
  });
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length < 1; i++) await flush();
  let s = await h.rendererState();
  assert.equal(s.planned?.bilinear, false);
  assert.equal(s.filter, "nearestPending");

  let holdUpgrade = true;
  const origPoll = Abi.prototype.poll;
  t.mock.method(Abi.prototype, "poll", function (...args) {
    if (holdUpgrade) return { code: 0 };
    return origPoll.apply(this, args);
  });

  await h.send({ type: "nativeStyle", seq: 601, style: { resample: 1 } });
  await new Promise(r => setTimeout(r, 10));

  s = await h.rendererState();
  assert.equal(s.filter, "upgrading", "RGB mosaic upgrade must track upgrading state");
  assert.equal(s.bilinear, false, "RGB mosaic upgrade must sample nearest while in-flight");
  assert.equal(s.planned?.bilinear, false, "RGB mosaic planned.bilinear must stay false until done");

  holdUpgrade = false;
  await h.probe(602);
  for (let i = 0; i < 500 && !h.events.some(e => e.type === "probed" && e.seq === 602); i++) await flush();

  s = await h.rendererState();
  assert.equal(s.planned?.bilinear, false, "interrupted RGB mosaic upgrade must keep planned.bilinear false");
  assert.equal(s.bilinear, true, "interrupted RGB mosaic upgrade by probe must restore desired bilinear style");

  const doneBefore = h.events.filter(e => e.type === "done").length;
  await h.send({ type: "nativeStyle", seq: 603, style: { resample: 1 } });
  for (let i = 0; i < 500 && h.events.filter(e => e.type === "done").length <= doneBefore; i++) {
    await new Promise(r => setTimeout(r, 2));
  }
  assert.ok(h.events.filter(e => e.type === "done").length > doneBefore, "RGB mosaic needsReplan must re-trigger upgrade");
  s = await h.rendererState();
  assert.equal(s.planned?.bilinear, true);
  assert.equal(s.bilinear, true);
  assert.equal(s.filter, "exact");
});

test("planner-side localJpeg.decode receives run.abort.signal and aborts on retire without poisoning JpegFallback.failed", async t => {
  const h = await setup(t, { hold: true });
  let decodeCalls = 0;
  let closedCount = 0;
  let releaseFirst;
  const firstPending = new Promise(resolve => { releaseFirst = resolve; });
  const goodFrame = {
    format: "RGBA",
    codedWidth: 1,
    codedHeight: 1,
    colorSpace: { fullRange: true },
    async copyTo(dst) { dst.set([10, 20, 30, 255]); },
    close() {},
  };

  class MockImageDecoder {
    constructor() { this.call = ++decodeCalls; this.closed = false; }
    decode() { return this.call === 1 ? firstPending : Promise.resolve({ image: goodFrame }); }
    close() { if (!this.closed) { this.closed = true; closedCount++; } }
  }
  const origImageDecoder = globalThis.ImageDecoder;
  globalThis.ImageDecoder = MockImageDecoder;
  t.after(() => {
    if (origImageDecoder === undefined) delete globalThis.ImageDecoder;
    else globalThis.ImageDecoder = origImageDecoder;
  });

  // Inject one POLL.externalDecode record per run into the planner pump.
  let injectOnce = false;
  const origPoll = Abi.prototype.poll;
  t.mock.method(Abi.prototype, "poll", function (...args) {
    if (injectOnce) {
      injectOnce = false;
      return {
        code: POLL.externalDecode,
        key: [42, 0, 0],
        blob: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
        spec: { width: 1, height: 1, spp: 3, photometric: 6 },
        epoch: this.x.rg_decode_epoch(this.handle),
      };
    }
    return origPoll.apply(this, args);
  });

  // Run 1: starts hung ImageDecoder, then cancel() retires the run and must abort it cleanly.
  injectOnce = true;
  await h.view();
  await flush();
  assert.equal(decodeCalls, 1);

  await h.send({ type: "cancel" });
  await flush();
  assert.equal(closedCount, 1, "retire() must abort localJpeg.decode via run.abort.signal and close ImageDecoder");
  releaseFirst({ image: goodFrame });
  await flush();

  // Run 2: same IFD key [42, 0, 0] must still invoke ImageDecoder (JpegFallback.failed was NOT poisoned).
  injectOnce = true;
  await h.view();
  await flush();
  assert.equal(decodeCalls, 2, "aborted localJpeg.decode must not poison JpegFallback.failed for the same IFD");
});

test("retire() draining a multi-turn manifest install schedules a draw frame and emits nativeView", async t => {
  const origManifestSteps = NativeRenderer.prototype.manifestSteps;
  t.mock.method(NativeRenderer.prototype, "manifestSteps", function* (bytes) {
    // Yield once and ensure measurable elapsed time so slice.exhausted triggers after step 1.
    const start = performance.now();
    while (performance.now() - start < 0.05) {}
    yield;
    yield* origManifestSteps.call(this, bytes);
  });

  const h = await setup(t, { autoAll: true });
  await h.view({ sliceMs: 0.01 });
  for (let i = 0; i < 200; i++) {
    const cur = (await h.log()).current;
    if (cur.state === "installing") break;
    await flush();
  }
  assert.equal((await h.log()).current.state, "installing", "run must be mid-install before retire");

  // Fire any rAF scheduled before install began: drawFrame() bails while native.installing is true,
  // leaving no rAF pending unless retire() schedules one when draining run.job.
  while (h.frames.length) h.frames.shift()(performance.now());
  const viewsBefore = h.events.filter(e => e.type === "nativeView").length;

  await h.send({ type: "cancel" });

  assert.ok(h.frames.length > 0, "retire() draining run.job must schedule a draw frame");
  assert.ok(h.events.filter(e => e.type === "nativeView").length > viewsBefore, "retire() draining run.job must emit nativeView");

  // Running the scheduled animation frame must present the drained manifest.
  h.frames.shift()(performance.now());
  const s = await h.rendererState();
  assert.equal(s.presentedRevision, s.installedRevision, "scheduled draw frame must present the installed manifest");
  // Let any queued slice turn settle before test teardown deletes globalThis.self.
  await new Promise(r => setTimeout(r, 10));
});

// ---- Sweep #5: two-phase render submit, lastRender, superseding kind, fallback scope ----

const SUBMIT_OP = 16; // abi.submit
const settle = async (h, pred, turns = 500) => {
  for (let i = 0; i < turns && !pred(); i++) await flush();
  for (let i = 0; i < turns && !pred(); i++) await new Promise(r => setTimeout(r, 2));
  return pred();
};
const count = (h, type) => h.events.filter(e => e.type === type).length;
const failNextSubmit = (h) => {
  let armed = true;
  h.setFailCommand(op => (armed && op === SUBMIT_OP ? (armed = false, "injected submit failure") : null));
};

test("a submit is prepared until the engine returns its qid, then accepted", async t => {
  const h = await setup(t, { autoAll: true });
  assert.equal((await h.rendererState()).replayPhase, null);
  // Deferred while hidden: recorded, not accepted, nothing submitted.
  await h.send({ type: "visibility", hidden: true });
  await h.view({ viewportId: 1 });
  let s = await h.rendererState();
  assert.equal(s.replayPhase, "prepared");
  assert.equal(s.submittedQid, 0);
  assert.equal(s.lastRender, null);
  // Shown: the replay is its first attempt, and commits.
  await h.send({ type: "visibility", hidden: false });
  assert.ok(await settle(h, () => count(h, "done") === 1), JSON.stringify(h.events.filter(e => e.type === "error")));
  s = await h.rendererState();
  assert.equal(s.replayPhase, "accepted");
  assert.ok(s.submittedQid > 0);
  assert.deepEqual(s.lastRender, { qid: s.submittedQid, viewportId: 1, sketch: true });
});

test("a submit that throws before its qid rolls back: no replay on show, and a cleared frame stays blank", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view({ viewportId: 1 });
  assert.ok(await settle(h, () => count(h, "done") === 1));
  await h.send({ type: "cancel", clear: true });
  let s = await h.rendererState();
  assert.equal(s.frameCleared, true);
  assert.equal(s.replayPhase, null);

  failNextSubmit(h);
  await h.view({ viewportId: 2, bounds: [1004, 1976, 1024, 1992] });
  const errors = h.events.filter(e => e.type === "error");
  assert.equal(errors.length, 1, JSON.stringify(h.events.map(e => e.type)));
  assert.match(errors[0].message, /injected submit failure/);
  assert.equal(errors[0].viewportId, 2);
  s = await h.rendererState();
  assert.equal(s.replayPhase, null, "the rejected submit must not stay as the replay token");
  assert.equal(s.frameCleared, true, "a rejected submit must not un-blank the cleared frame");
  assert.ok(!(s.live && s.retiring));

  // Hide/show: there is nothing to replay, so no second error and no stale `done`.
  const before = h.events.length;
  await h.send({ type: "visibility", hidden: true });
  await h.send({ type: "visibility", hidden: false });
  for (let i = 0; i < 20; i++) await flush();
  assert.deepEqual(h.events.slice(before).filter(e => ["error", "done", "progress"].includes(e.type)), []);
  assert.equal((await h.rendererState()).frameCleared, true);

  // The next good submit commits and un-blanks.
  await h.view({ viewportId: 3 });
  assert.ok(await settle(h, () => count(h, "done") === 2));
  s = await h.rendererState();
  assert.equal(s.replayPhase, "accepted");
  assert.equal(s.frameCleared, false);
});

test("a rejected submit over a displayed render is not replayed by a relay resync", async t => {
  const h = await setup(t, { autoAll: true, relay: true });
  await h.view({ viewportId: 1 });
  assert.ok(await settle(h, () => count(h, "done") === 1));
  failNextSubmit(h);
  await h.view({ viewportId: 2, bounds: [1004, 1976, 1024, 1992] });
  assert.equal(count(h, "error"), 1);
  assert.equal((await h.rendererState()).replayPhase, null);
  const before = h.events.length;
  await h.send({ type: "relayResync", epoch: 2 });
  for (let i = 0; i < 20; i++) await flush();
  assert.deepEqual(h.events.slice(before).filter(e => ["error", "done"].includes(e.type)), []);
});

test("lastRender outlives a probe: restyle bins still come from the displayed render's sketch", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view({ viewportId: 7 });
  assert.ok(await settle(h, () => count(h, "done") === 1));
  const done = h.events.find(e => e.type === "done");
  assert.ok(done.sketch, "the native render completes with a sketch");
  await h.send({ type: "nativeStyle", seq: 1, style: { vmin: 0, vmax: 128 } });
  const direct = h.events.find(e => e.type === "nativeStyled" && e.seq === 1);
  assert.equal(direct.bins?.length, 64);

  // A header probe replaces `current` (and zeroes the render qid the counters read)...
  await h.probe(2);
  assert.ok(await settle(h, () => h.events.some(e => e.type === "probed" && e.seq === 2)));
  let s = await h.rendererState();
  assert.equal(s.submittedQid, 0);
  assert.deepEqual(s.lastRender, { qid: done.qid, viewportId: 7, sketch: true });
  // ...but the displayed render's sketch still re-bins.
  await h.send({ type: "nativeStyle", seq: 3, style: { vmin: 0, vmax: 128 } });
  const afterProbe = h.events.find(e => e.type === "nativeStyled" && e.seq === 3);
  assert.equal(afterProbe.applied, true);
  assert.deepEqual(afterProbe.bins, direct.bins, "same style, same sketch: same bins after the probe");

  // The next accepted render clears it until its own `done`.
  await h.view({ viewportId: 8, bounds: [1004, 1976, 1024, 1992] });
  assert.ok(await settle(h, () => count(h, "done") === 2));
  s = await h.rendererState();
  assert.equal(s.lastRender.viewportId, 8);
  assert.notEqual(s.lastRender.qid, done.qid);
});

for (const [name, relay, messages] of [
  ["a wheel reversal", false, [{ type: "camera", bounds: [1004, 1976, 1024, 1992], reverseWheel: true }]],
  ["a suspended relay", true, [{ type: "relaySuspend" }]],
  ["a relay resync with nothing to replay", true, [{ type: "relaySuspend" }, { type: "relayResync", epoch: 2 }]],
]) test(`${name} leaves a point series waiting for headers active`, async t => {
  const h = await setup(t, { hold: true, relay });
  await h.send({
    type: "inspectSeries", seq: 2, x: 1020.5, y: 1980.5, level: 0xfffffffe, fetch: true,
    scenes: [{ inputs: [{ url: "https://tiles.s3.amazonaws.com/drill.tif" }] }],
    irBytes: compileFormula("b0", { b0: 0 }),
  });
  assert.ok(await settle(h, () => h.requests.length > 0));
  for (const message of messages) await h.send(message);
  assert.equal(h.requests[0].signal.aborted, false);
  const serve = () => {
    for (const req of h.requests) req.headers.resolve(new Response(tiff.subarray(req.start, req.end), { status: 206,
      headers: { "Content-Range": `bytes ${req.start}-${req.end - 1}/${tiff.length}` } }));
  };
  assert.ok(await settle(h, () => {
    serve();
    return h.events.some(e => e.type === "inspectedSeries" && e.seq === 2);
  }), JSON.stringify(h.events.filter(e => e.type === "seriesError")));
});

test("lastRender outlives a fetching inspectSeries", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view({ viewportId: 1 });
  assert.ok(await settle(h, () => count(h, "done") === 1));
  await h.send({ type: "nativeStyle", seq: 1, style: { vmin: 0, vmax: 200 } });
  const direct = h.events.find(e => e.type === "nativeStyled" && e.seq === 1);
  await h.send({
    type: "inspectSeries", seq: 2, x: 1020.5, y: 1980.5, level: 0xfffffffe, fetch: true,
    scenes: [{ inputs: [{ url: "https://tiles.s3.amazonaws.com/other-drill.tif" }] }],
    irBytes: compileFormula("b0", { b0: 0 }),
  });
  assert.ok(await settle(h, () => h.events.some(e => e.type === "inspectedSeries" && e.seq === 2)),
    JSON.stringify(h.events.filter(e => e.type === "seriesError")));
  assert.ok(h.events.some(e => e.type === "seriesStarted" && e.seq === 2), "the drill fetched, replacing the render run");
  await h.send({ type: "nativeStyle", seq: 3, style: { vmin: 0, vmax: 200 } });
  const after = h.events.find(e => e.type === "nativeStyled" && e.seq === 3);
  assert.equal(after.applied, true);
  assert.equal(after.bins?.length, 64);
  assert.deepEqual(after.bins, direct.bins);
});

test("a probe whose submit throws leaves the displayed render's qid and sketch in place", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view({ viewportId: 1 });
  assert.ok(await settle(h, () => count(h, "done") === 1));
  const before = await h.rendererState();
  failNextSubmit(h);
  await h.probe(5);
  assert.match(h.events.find(e => e.type === "probeError" && e.seq === 5)?.message ?? "", /injected submit failure/);
  const after = await h.rendererState();
  assert.equal(after.submittedQid, before.submittedQid, "no probe was accepted: the render qid stays accurate");
  assert.deepEqual(after.lastRender, before.lastRender);
  assert.equal(after.replayPhase, "accepted");
});

test("a filter upgrade superseded by a render leaves the style to that render; a series hands it back", async t => {
  const h = await setup(t, { autoAll: true });
  const scenes = [{ inputs: [{ url: "https://t/a.tif" }] }, { inputs: [{ url: "https://t/b.tif" }] }];
  await h.view({ type: "nativeMosaic3857", scenes, rampKind: 0, resample: 0 });
  assert.ok(await settle(h, () => count(h, "done") === 1));
  let hold = true;
  const origPoll = Abi.prototype.poll;
  t.mock.method(Abi.prototype, "poll", function (...args) {
    return hold ? { code: 0 } : origPoll.apply(this, args);
  });
  await h.send({ type: "nativeStyle", seq: 1, style: { resample: 1 } });
  await new Promise(r => setTimeout(r, 10));
  let s = await h.rendererState();
  assert.equal(s.filter, "upgrading");
  assert.equal(s.bilinear, false);

  // Superseded by a render that asks for nearest: the old run must not re-apply bilinear over it.
  // (The held upgrade run is still live; the replacement pumps normally.)
  hold = false;
  await h.view({ type: "nativeMosaic3857", scenes, rampKind: 0, resample: 0, bounds: [1004, 1976, 1024, 1992] });
  s = await h.rendererState();
  assert.equal(s.bilinear, false, "the superseding render's style stands");
  assert.equal(s.replayStyle.resample, 0);
  assert.ok(await settle(h, () => count(h, "done") === 2));

  // Superseded by a fetching series: the render stays on screen, so its desired style comes back.
  hold = true;
  await h.send({ type: "nativeStyle", seq: 2, style: { resample: 1 } });
  await new Promise(r => setTimeout(r, 10));
  assert.equal((await h.rendererState()).filter, "upgrading");
  hold = false;
  await h.send({
    type: "inspectSeries", seq: 3, x: 1020.5, y: 1980.5, level: 0xfffffffe, fetch: true,
    scenes: [{ inputs: [{ url: "https://t/other-drill.tif" }] }], irBytes: compileFormula("b0", { b0: 0 }),
  });
  assert.ok(await settle(h, () => h.events.some(e => e.type === "seriesStarted" && e.seq === 3)));
  s = await h.rendererState();
  assert.equal(s.bilinear, true, "a series superseding the upgrade restores the host's bilinear style");
});

test("fallback messages carry their scope: a GPU budget miss is per-query", async t => {
  const h = await setup(t, { autoAll: true });
  await h.view({ viewportId: 1, gpuBytes: 1024 });
  const mode = h.events.find(e => e.type === "mode");
  const fb = h.events.find(e => e.type === "fallback");
  assert.ok(fb, JSON.stringify(h.events.map(e => e.type)));
  assert.match(fb.reason, /GPU budget/);
  assert.equal(fb.scope, "query");
  assert.deepEqual([mode.mode, mode.scope, mode.viewportId], ["patches", "query", 1]);
});

test("a planner budget miss falls back by its poll code", async t => {
  const h = await setup(t, { autoAll: true });
  // Above the worker's own floor, below one page: the engine reports the miss.
  await h.view({ viewportId: 1, gpuBytes: 65536 });
  assert.ok(await settle(h, () => h.events.some(e => e.type === "fallback")));
  const fb = h.events.find(e => e.type === "fallback");
  assert.match(fb.reason, /the view needs \d+ bytes/);
  assert.equal(fb.scope, "query");
  assert.ok(!/no common IFD/.test(source), "the worker must not match engine message text");
});

test("fallback messages carry their scope: a disabled page pool is device-wide", async t => {
  const h = await setup(t, { autoAll: true, pagedNative: false });
  await h.view({ viewportId: 1 });
  const mode = h.events.find(e => e.type === "mode");
  const fb = h.events.find(e => e.type === "fallback");
  assert.ok(fb, JSON.stringify(h.events.map(e => e.type)));
  assert.equal(fb.scope, "device");
  assert.deepEqual([mode.mode, mode.scope], ["patches", "device"]);
});

test("disabled zonal-stats rejects before replacing a live render", async t => {
  const h = await setup(t, {hold:true});
  await h.view();
  await flush();
  const first = (await h.log()).current;
  await h.send({type:"analysis",operation:"zonal",seq:12});
  assert.match(h.events.find(e=>e.type==="analysisError").message,/WASM lacks zonal-stats/);
  assert.deepEqual((await h.log()).current,first);
});

test("an over-budget mosaic is rejected before the active run is retired (#271)", async t => {
  const h = await setup(t, { hold: true });
  await h.view();
  await flush();
  const active = (await h.log()).current;
  const before = h.events.length;
  const scene = { inputs: Array.from({ length: 8 }, (_, b) => ({ url: "https://tiles.s3.amazonaws.com/seam.tif", band: b })) };
  await h.view({ type: "nativeMosaic3857", sources: undefined, scenes: Array.from({ length: 513 }, () => scene) });
  await flush();
  const errors = h.events.slice(before).filter(e => e.type === "error");
  assert.equal(errors.length, 1);
  assert.match(errors[0].message, /Too many mosaic inputs \(4104 > 4096\)/);
  const after = (await h.log()).current;
  assert.equal(after.qid, active.qid, "the previous run is still the active one");
  assert.ok(["planning", "installing", "streaming"].includes(after.state), after.state);
});
