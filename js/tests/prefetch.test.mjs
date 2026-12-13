import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as nextTurn } from "node:timers/promises";
import { RastergeistClient, normalizeMosaic, compileFormula } from "../rastergeist.js";
import { Abi } from "../host/abi.js";
import { ReaderPriority, prefetchPolicy, requesterPays, cameraGrid } from "../host/prefetch.js";
import { wheelMotion } from "../host/wheel.js";

test("discrete notches and variable trackpad packets use different priors", () => {
  assert.equal(wheelMotion(Infinity, [1]), "notch");
  assert.equal(wheelMotion(50, [100, 100, 100]), "notch");
  assert.equal(wheelMotion(12, [6.8, 4.7, 3.1]), "continuous");
  assert.equal(wheelMotion(10, [2, 2]), "continuous");
});

test("DPR 2 keeps velocity in CSS pixels while matching each foreground overview grid", () => {
  assert.deepEqual(cameraGrid(1600, 900, 2, true, "desktop"), {width:800, height:450, planningRatio:2});
  assert.deepEqual(cameraGrid(1600, 900, 2, true, "mobile"), {width:800, height:450, planningRatio:1});
  assert.deepEqual(cameraGrid(1600, 900, 2, false, "mobile"), {width:800, height:450, planningRatio:2});
});

test("metering is a hard veto and 3g imposes the throttled ceiling", () => {
  for (const connection of [{saveData: true}, {type: "cellular"}, {effectiveType: "2g"}, {effectiveType: "slow-2g"}]) {
    assert.deepEqual(prefetchPolicy("auto", connection), {enabled: false, throttledCeiling: false});
  }
  assert.deepEqual(prefetchPolicy("auto", {effectiveType: "3g"}), {enabled: true, throttledCeiling: true});
  assert.equal(prefetchPolicy("off", undefined).enabled, false);
  assert.throws(() => prefetchPolicy("always", undefined), RangeError);
});

test("billing query parameters and source opt-outs survive normalization", () => {
  for (const url of ["/a.tif?UserProject=", "/a?X-Amz-Request-Payer=requester",
    "/a?X-Amz-Signature=123&X-Amz-SignedHeaders=host%3Bx-amz-request-payer"]) assert.ok(requesterPays(url), url);
  assert.equal(requesterPays("/userProject=path.tif?foo=userProject"), false);
  const result = normalizeMosaic([{inputs: [{url:"a"}, {url:"b"}], prefetch:false}, {url:"c", prefetch:false}, "d"]);
  assert.deepEqual(result.flatMap(s => s.inputs.map(i => i.prefetch)), [false, false, false, undefined]);
});

test("setPrefetch updates a live client, timestamps camera samples and detaches connection listener", async t => {
  const connection = new EventTarget();
  connection.effectiveType = "4g";
  const descriptor = Object.getOwnPropertyDescriptor(globalThis.navigator, "connection");
  Object.defineProperty(globalThis.navigator, "connection", {configurable:true, value:connection});
  t.after(() => {
    if (descriptor) Object.defineProperty(globalThis.navigator, "connection", descriptor);
    else delete globalThis.navigator.connection;
  });
  const messages = [];
  const worker = {postMessage(m) { messages.push(m); }, terminate() {}};
  const client = new RastergeistClient({workerFactory: () => worker, prefetch:"auto"});
  const ready = client.init({});
  assert.deepEqual(messages.at(-1), {type:"prefetchPolicy", enabled:true, throttledCeiling:false});
  worker.onmessage({data:{type:"ready", renderer:"webgl2"}});
  await ready;
  const before = performance.timeOrigin + performance.now();
  const intent = {bounds:[0, 0, 4, 4], etaMs:200};
  client.setCamera([0, 0, 2, 2], 8, 8, {motion:"program", intent});
  const camera = messages.at(-1);
  assert.equal(camera.motion, "program");
  assert.deepEqual(camera.intent, intent);
  assert.ok(camera.t >= before && camera.t <= performance.timeOrigin + performance.now());
  connection.saveData = true;
  connection.dispatchEvent(new Event("change"));
  assert.equal(messages.at(-1).enabled, false);
  client.setPrefetch("off");
  connection.saveData = false;
  connection.dispatchEvent(new Event("change"));
  assert.equal(messages.at(-1).enabled, false);
  client.dispose();
  const count = messages.length;
  connection.dispatchEvent(new Event("change"));
  assert.equal(messages.length, count);
});

test("a parked reader cannot measure throughput and promotion wakes it during a foreground stream", async () => {
  const priority = new ReaderPriority(), controller = new AbortController();
  let streaming = true, speculative = true, reads = 0;
  const transfer = {measure:true};
  const read = () => priority.read({signal:controller.signal, transfer,
    shouldPark:() => streaming && speculative, read: () => ++reads});
  const pending = read();
  assert.equal(reads, 0);
  assert.equal(transfer.measure, false);
  priority.changed();
  await nextTurn();
  assert.equal(reads, 0);
  speculative = false;
  priority.changed();
  assert.equal(await pending, 1);
  streaming = false;
  assert.equal(await read(), 2);
  assert.equal(transfer.measure, false);
  const fresh = {measure:true};
  assert.equal(await priority.read({signal:controller.signal, transfer:fresh, shouldPark:()=>false, read:()=>7}), 7);
  assert.equal(fresh.measure, true);
});

test("aborting a parked reader releases its waiter without another network read", async () => {
  const controller = new AbortController(), priority = new ReaderPriority();
  const pending = priority.read({signal:controller.signal, transfer:{measure:true}, shouldPark:()=>true,
    read:() => assert.fail("aborted reader resumed")});
  controller.abort();
  assert.deepEqual(await pending, {done:true});
  assert.equal(priority.waiters.size, 0);
});

for (const outcome of ["complete", "policy off before demand", "policy off after promotion",
  "supersede", "cancel and replace", "reader parking", "error", "short EOF"]) {
test(`real worker handles an in-flight compressed GET through ${outcome}`, { timeout: 10_000 }, async t => {
  const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
  const [wasm, rawTiff] = await Promise.all([
    readFile(new URL("../wasm/rg_wasm.wasm", workerUrl)),
    readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url)),
  ]);
  const tileShift = 65536;
  const tiff = new Uint8Array(rawTiff.length + tileShift);
  tiff.set(rawTiff, 0);
  tiff.set(rawTiff.subarray(418, 8610), 418 + tileShift);
  tiff.set(rawTiff.subarray(8882), 8882 + tileShift);
  const tiffView = new DataView(tiff.buffer);
  for (let i = 0; i < 4; i++) {
    const off = 226 + i * 4;
    tiffView.setUint32(off, tiffView.getUint32(off, true) + tileShift, true);
  }
  for (let ifd = 8610, n = tiffView.getUint16(ifd, true), i = 0; i < n; i++) {
    const off = ifd + 2 + i * 12;
    if (tiffView.getUint16(off, true) === 324) {
      tiffView.setUint32(off + 8, tiffView.getUint32(off + 8, true) + tileShift, true);
    }
  }
  const requests = [], events = [];
  const release = Promise.withResolvers(), prefixIngested = Promise.withResolvers();
  const foregroundRead = Promise.withResolvers(), finishForeground = Promise.withResolvers();
  const secondSpecChunk = Promise.withResolvers();
  const measured = [], timingEntries = [];
  let speculativeId, chunks = 0, pulls = 0;
  t.mock.method(performance, "getEntriesByName", url => timingEntries.filter(e => e.name === url));
  // Read-only access to the same session lets the test place its interruption
  // strictly after Rust promotes the fetch, independently of frame slice timing.
  const instantiate = WebAssembly.instantiateStreaming;
  let session;
  t.mock.method(WebAssembly, "instantiateStreaming", async (...args) => {
    const {instance, module} = await instantiate(...args);
    const ex = {...instance.exports};
    ex.rg_command = (handle, ptr, ...args) => {
      const view = new DataView(ex.memory.buffer, ptr);
      if (view.getUint32(0,true) === 4) measured.push(view.getBigUint64(4,true));
      return instance.exports.rg_command(handle, ptr, ...args);
    };
    ex.rg_ingest_bytes = (handle,id,...args) => {
      const speculative = ex.rg_fetch_class(handle,id) === 1;
      const result = instance.exports.rg_ingest_bytes(handle,id,...args);
      if (speculative) {
        speculativeId = id;
        if (++chunks === 2) secondSpecChunk.resolve();
      }
      return result;
    };
    ex.rg_engine_new = (...options) => {
      const handle = instance.exports.rg_engine_new(...options);
      session = new Abi(instance.exports, handle);
      return handle;
    };
    return {instance:{exports:ex}, module};
  });
  t.mock.method(globalThis, "fetch", async (url, opts) => {
    if (url.pathname.endsWith(".wasm")) return new Response(wasm, { headers: {"Content-Type":"application/wasm"} });
    requests.push(opts);
    const started = performance.now();
    timingEntries.push({name:url.href, initiatorType:"fetch", startTime:started, requestStart:started,
      responseStart:started+2, responseEnd:started+5, encodedBodySize:2048, transferSize:2300});
    const [, a, b] = opts.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const end = Math.min(Number(b) + 1, tiff.length);
    let body = tiff.subarray(Number(a), end);
    if (url.pathname === "/gate.tif" && Number(a) === 0) {
      const bytes = body;
      body = new ReadableStream({async pull(c) {
        foregroundRead.resolve();
        await finishForeground.promise;
        c.enqueue(bytes);
        c.close();
      }}, {highWaterMark:0});
    }
    if (opts.priority === "low") {
      const bytes = body, split = Math.floor(bytes.length / 2);
      let prefix = true;
      body = new ReadableStream({
        async pull(c) {
          pulls++;
          if (prefix) { prefix = false; c.enqueue(bytes.subarray(0, split)); }
          else {
            // With a zero-sized read queue this pull proves the worker ingested
            // the first piece and explicitly requested the second.
            prefixIngested.resolve();
            await release.promise;
            if (outcome === "reader parking") {
              if (pulls === 2) { c.enqueue(bytes.subarray(split, split + 1)); return; }
              c.enqueue(bytes.subarray(split + 1));
              c.close();
              return;
            }
            if (outcome === "error") return c.error(new Error("injected mid-body network failure"));
            if (outcome !== "short EOF") c.enqueue(bytes.subarray(split));
            c.close();
          }
        }
      }, {highWaterMark:0});
    }
    return new Response(body, {status:206,
      headers:{"Content-Range":`bytes ${a}-${end - 1}/${tiff.length}`}});
  });
  globalThis.self = {location:workerUrl, postMessage: msg => events.push(msg)};
  globalThis.requestAnimationFrame = () => 1;
  await import(workerUrl.href + "?prefetch-proof=" + encodeURIComponent(outcome));
  const send = data => self.onmessage({data});
  t.after(async () => {
    release.resolve();
    finishForeground.resolve();
    await send({type:"cancel"});
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  await send({type:"init", relay:true, epoch:1, testHooks:true, capabilities:{
    maxTextureSize:4096, maxArrayTextureLayers:256, pagedNative:true, gpuBudgetBytes:64 << 20,
  }});
  const query = {type:"nativeTiles3857", sources:["https://test.invalid/seam.tif"],
    irBytes:compileFormula("b0",{b0:0}), bounds:[970,1904,1098,2032], width:16, height:16,
    arenaBytes:1 << 24, bandRows:4, vmin:0, vmax:255, rampKind:0, resample:1};
  await send(query);
  for (let i=0; i<500 && !events.some(e => ["done","error"].includes(e.type)); i++) await nextTurn();
  const done = events.find(e => e.type === "done");
  assert.ok(done, JSON.stringify(events.filter(e=>e.type==="error")));
  assert.ok(requests.length > 0 && requests.every(r => r.priority !== "low"));
  assert.equal(done.proof.prefetch.issuedBytes, 0);
  assert.equal(done.proof.prefetch.compressedBytes, 0);
  assert.equal(done.proof.prefetch.compressedBudget, 16 << 20);
  assert.equal(done.proof.prefetch.forecast.idle, true);
  const target = [1046, 1938, 1060, 1952];
  await send({type:"prefetchPolicy", enabled:true, throttledCeiling:false});
  await send({type:"camera", bounds:query.bounds, width:192, height:192,
    t:performance.timeOrigin + performance.now(), motion:"program", intent:{bounds:target, etaMs:30}});
  assert.ok(requests.some(r => r.priority === "low"), "completed render dispatched prediction on the idle link");
  await prefixIngested.promise;
  const arrival = requests.length;
  const producer = requests.find(r => r.priority === "low");
  if (outcome === "reader parking") {
    // One read is already in flight when another source begins a foreground
    // body. Deliver that byte; the worker must hold the next read until EOF.
    await send({...query, sources:["https://test.invalid/gate.tif"], viewportId:2});
    await foregroundRead.promise;
    release.resolve();
    await secondSpecChunk.promise;
    await nextTurn();
    assert.equal(pulls, 2);
    finishForeground.resolve();
    for (let i=0; i<1000 && (pulls < 3 || session.x.rg_fetch_class(session.handle,speculativeId) >= 0); i++) await nextTurn();
    assert.equal(pulls, 3, "the final read proceeds when foreground frees the link");
    assert.ok(measured.length, "the mock network timings yielded actual samples");
    assert.ok(!measured.includes(speculativeId), "parked transfer did not reach Cmd::ObserveFetch");
    return;
  }
  const off = () => send({type:"prefetchPolicy", enabled:false, throttledCeiling:false});
  if (outcome === "policy off before demand") {
    await off();
    assert.ok(producer.signal.aborted, "idle engine cancels the unclaimed body immediately");
  }
  const demand = {...query, bounds:target, width:192, height:192, viewportId:2};
  await send(demand);
  if (outcome !== "policy off before demand") {
    for (let i=0; i<500 && !session.prefetchStats().promotedBlocks; i++) await nextTurn();
    assert.ok(session.prefetchStats().promotedBlocks);
  }
  if (outcome === "policy off after promotion") {
    await off();
    assert.equal(producer.signal.aborted, false, "foreground subscriber survives the policy change");
  } else if (outcome === "supersede") {
    await send({...query, viewportId:3});
    assert.equal(producer.signal.aborted, false, "the superseded subscriber's producer survives");
    demand.viewportId = 4;
    await send(demand);
  } else if (outcome === "cancel and replace") {
    await send({type:"cancel"});
    assert.ok(producer.signal.aborted, "hard cancellation immediately stops the body");
    demand.coldReload = true;
    demand.viewportId = 4;
    await send(demand);
  }
  release.resolve();
  for (let i=0; i<1000 && !events.some(e=>e.type==="done" && e.viewportId===demand.viewportId); i++) await nextTurn();
  const second = events.find(e=>e.type==="done" && e.viewportId===demand.viewportId);
  assert.ok(second, JSON.stringify(events.filter(e => e.type==="error")));
  assert.ok(!events.some(e => e.type === "error"), "a speculative failure never escaped");
  if (outcome === "policy off before demand" || outcome === "cancel and replace") {
    assert.equal(second.proof.prefetch.promotedBlocks, 0);
    return;
  }
  assert.ok(second.proof.prefetch.promotedBlocks > 0, JSON.stringify(second.proof.prefetch));
  assert.ok(second.proof.prefetch.promotedBytesSaved > 0, "foreground reused the ingested prefix");
  if (outcome === "error" || outcome === "short EOF") {
    assert.ok(requests.slice(arrival).some(r => r.priority !== "low"), "fresh foreground bytes completed the retry");
    return;
  }
  const range = request => request.headers.Range.slice(6).split("-").map(Number);
  for (const spec of requests.slice(0,arrival).filter(r => r.priority === "low")) {
    const [lo, hi] = range(spec);
    for (const req of requests.slice(arrival).filter(r => r.priority !== "low")) {
      const [start, end] = range(req);
      assert.ok(end < lo || start > hi, "foreground GET overlapped a live speculative range");
    }
  }
});
}
