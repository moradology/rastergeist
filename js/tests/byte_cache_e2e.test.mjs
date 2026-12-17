// End-to-end tests for the persistent OPFS/IDB L2 byte cache wired into
// worker.js and decode_worker.js / DecodePool.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { Abi, POLL } from "../host/abi.js";
import { DecodePool } from "../host/decode_pool.js";
import { serveDecoder } from "../host/decode_worker.js";
import { gpu } from "./gl_mock.mjs";
import { createRequestContext } from "../host/request_context.js";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const wasmBytes = await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url));
const compiledWasm = await WebAssembly.compile(wasmBytes);
const svalbardTiff = await readFile(new URL("../demo/fixtures/svalbard_deflate_3413.tif", import.meta.url));

function compare(a, b) {
  if (!Array.isArray(a)) return a < b ? -1 : a > b ? 1 : 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    const c = compare(a[i], b[i]);
    if (c) return c;
  }
  return a.length - b.length;
}

const keyPathVal = (row, key) => Array.isArray(key) ? key.map(k => row[k]) : row[key];

function createMemoryIDB() {
  let stores = {}, queue = Promise.resolve(), created = false;
  const db = {
    createObjectStore(name, { keyPath }) {
      const store = stores[name] = { keyPath, indexes: {}, rows: new Map() };
      return { createIndex(index, key) { store.indexes[index] = key; } };
    },
    transaction(names) {
      let copy, active = true, count = 0;
      const previous = queue;
      let release;
      queue = new Promise(resolve => { release = resolve; });
      const start = previous.then(() => { copy = structuredClone(stores); });
      function request(fn) {
        const req = {};
        count++;
        start.then(() => {
          if (!active) return;
          try {
            req.result = structuredClone(fn());
            req.onsuccess?.();
          } catch (e) {
            req.error = tx.error = e;
            req.onerror?.();
            tx.abort();
          }
          if (!--count) setImmediate(() => {
            if (!active || count) return;
            stores = copy;
            active = false;
            tx.oncomplete?.();
            release();
          });
        });
        return req;
      }
      const tx = {
        abort() {
          if (active) { active = false; tx.onabort?.(); release(); }
        },
        objectStore(name) {
          assert.ok(names.includes(name));
          const store = () => copy[name];
          function query(index, arg) {
            const key = index ? store().indexes[index] : store().keyPath;
            const entries = [...store().rows.values()].map(row => ({ row, k: keyPathVal(row, key) }));
            return entries.filter(({ k }) => arg === undefined || (arg?.lower !== undefined ?
              compare(k, arg.lower) >= (arg.lowerOpen ? 1 : 0) && compare(k, arg.upper) <= 0 : compare(k, arg) === 0))
              .sort((a, b) => compare(a.k, b.k)).map(e => e.row);
          }
          const reader = index => ({
            get: key => request(() => query(index, key)[0]),
            getAll: (key, n) => request(() => query(index, key).slice(0, n)),
            getAllKeys: key => request(() => query(index, key).map(r => keyPathVal(r, store().keyPath))),
          });
          function put(row, unique) {
            return request(() => {
              const key = JSON.stringify(keyPathVal(row, store().keyPath));
              if (unique && store().rows.has(key)) throw new Error("duplicate");
              store().rows.set(key, structuredClone(row));
            });
          }
          function openCursor(key, direction) {
            const cursor = {};
            let rows;
            function next() {
              const req = request(() => {
                if (!rows) {
                  rows = query(undefined, key);
                  if (direction === "prev") rows.reverse();
                }
                return rows.shift();
              });
              req.onsuccess = () => {
                cursor.result = req.result && { value: req.result, continue: next };
                cursor.onsuccess?.();
              };
            }
            next();
            return cursor;
          }
          return {
            ...reader(),
            openCursor,
            index: reader,
            add: row => put(row, true),
            put: row => put(row, false),
            clear: () => request(() => { store().rows.clear(); }),
            delete: key => request(() => store().rows.delete(JSON.stringify(key))),
          };
        },
      };
      return tx;
    },
  };
  return {
    rows: name => [...(stores[name]?.rows.values() ?? [])],
    IDBKeyRange: { bound: (lower, upper, lowerOpen) => ({ lower, upper, lowerOpen }) },
    indexedDB: {
      open(name, version) {
        assert.equal(name, "rastergeist-byte-cache");
        assert.equal(version, 1);
        const req = { result: db };
        queueMicrotask(() => {
          if (!created) {
            created = true;
            req.onupgradeneeded?.();
          }
          req.onsuccess?.();
        });
        return req;
      },
    },
  };
}

async function waitFor(predicate, timeoutMs = 5000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const val = predicate();
    if (val) return val;
    await flush();
  }
  throw new Error("Timed out waiting for condition");
}

async function spawnFreshWorker(t, tag, { diskCache = "idb", diskCacheBytes = 64 << 20, accessScope } = {}) {
  const events = [];
  const scope = { location: workerUrl, postMessage: msg => events.push(msg) };
  globalThis.self = scope;
  globalThis.requestAnimationFrame = () => {};
  await import(`${workerUrl}?e2e=${encodeURIComponent(tag)}-${Math.random()}`);
  const send = msg => scope.onmessage({ data: msg });
  const driver = gpu();
  await send({
    type: "init",
    canvas: { getContext: () => driver.gl, addEventListener() {} },
    testHooks: true,
    diskCache,
    diskCacheBytes,
    ...(accessScope ? { scope: accessScope } : {}),
  });
  await waitFor(() => events.find(e => e.type === "ready"));

  async function probe(seq = 1, sources = ["https://tiles.example.test/svalbard.tif"]) {
    const before = events.length;
    await send({ type: "probe", seq, sources });
    return waitFor(() => {
      const slice = events.slice(before);
      const err = slice.find(e => e.type === "probeError");
      if (err) throw new Error(`Probe error: ${err.message}`);
      return slice.find(e => e.type === "probed" && e.seq === seq);
    });
  }

  async function renderAndWait(bounds, extra = {}, sources = ["https://tiles.example.test/svalbard.tif"]) {
    const before = events.length;
    await send({
      type: "nativeTiles3857",
      sources,
      irBytes: compileFormula("b0", { b0: 0 }),
      bounds,
      width: 128,
      height: 128,
      arenaBytes: 1 << 24,
      bandRows: 16,
      vmin: 0,
      vmax: 256,
      rampKind: 0,
      slowMo: "off",
      sliceMs: 5000,
      ...extra,
    });
    return waitFor(() => {
      const slice = events.slice(before);
      const err = slice.find(e => e.type === "error");
      if (err) throw new Error(`Worker error: ${err.message}`);
      return slice.find(e => e.type === "done");
    });
  }

  async function inspect(x, y, seq) {
    const before = events.length;
    await send({ type: "inspect", seq, x, y });
    return waitFor(() => events.slice(before).find(e => e.type === "inspected" && e.seq === seq));
  }

  async function readPixels() {
    const before = events.length;
    await send({ type: "readPixels" });
    return waitFor(() => events.slice(before).find(e => e.type === "pixels"));
  }

  async function clearDiskCache(seq = 99) {
    const before = events.length;
    await send({ type: "clearDiskCache", seq });
    return waitFor(() => events.slice(before).find(e => e.type === "diskCacheCleared" && e.seq === seq));
  }

  async function shutdown() {
    try { await send({ type: "cancel" }); } catch {}
    scope.postMessage = () => {};
  }

  t.after(shutdown);
  return { send, events, probe, renderAndWait, inspect, readPixels, clearDiskCache, shutdown };
}

function mockSvalbardCache(t) {
  const mem = createMemoryIDB();
  const prevIDB = globalThis.indexedDB;
  const prevRange = globalThis.IDBKeyRange;
  globalThis.indexedDB = mem.indexedDB;
  globalThis.IDBKeyRange = mem.IDBKeyRange;
  t.after(() => {
    if (prevIDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = prevIDB;
    if (prevRange === undefined) delete globalThis.IDBKeyRange;
    else globalThis.IDBKeyRange = prevRange;
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });

  const requests = [];
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "h2" }]);
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return Promise.resolve(new Response(wasmBytes, { headers: { "Content-Type": "application/wasm" } }));
    }
    assert.equal(options.cache, "no-store");
    const [, startStr, lastStr] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const start = Number(startStr);
    const end = Math.min(Number(lastStr) + 1, svalbardTiff.length);
    requests.push({ start, end, ifMatch: options.headers["If-Match"] ?? null, url: String(url) });
    return Promise.resolve(new Response(svalbardTiff.subarray(start, end), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end - 1}/${svalbardTiff.length}`,
        "ETag": '"svalbard-v1"',
        // Only persist the target, keeping pressure probes out of the test IDB.
        ...(String(url).includes("/pressure/") ? { "Cache-Control": "no-store" } : {}),
      },
    }));
  });

  return { mem, requests };
}

test("same worker reparses an evicted COG from IDB without an HTTP request", async t => {
  const { mem, requests } = mockSvalbardCache(t);
  const worker = await spawnFreshWorker(t, "long-pan");
  const cold = await worker.probe(1);
  assert.ok(cold.httpGets > 0);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));

  const urls = Array.from({ length: 256 }, (_, i) => `https://tiles.example.test/pressure/${i}.tif`);
  await worker.probe(2, urls);
  requests.length = 0;
  const revisit = await worker.probe(3);
  assert.deepEqual(revisit.bounds, cold.bounds);
  assert.ok(revisit.bytesMeta > 0, "evicted index must reparse");
  assert.equal(revisit.httpGets, 0);
  assert.equal((await worker.probe(4)).bytesMeta, 0, "reparsed index must stay warm");
  assert.equal(requests.length, 0);
});

test("real worker populates IDB L2 cache on first render and serves fresh worker with 0 HTTP imagery GETs and identical output", async t => {
  const { mem, requests } = mockSvalbardCache(t);
  // 1. First worker (cold): probe footprint, then render — fetches header + imagery blocks over HTTP and populates IDB.
  const w1 = await spawnFreshWorker(t, "w1", { diskCache: "idb" });
  const probed = await w1.probe(1);
  const bounds = probed.bounds[0].slice(0, 4);
  const cx = (bounds[0] + bounds[2]) / 2;
  const cy = (bounds[1] + bounds[3]) / 2;
  requests.length = 0;

  const done1 = await w1.renderAndWait(bounds);
  const w1ImageryGets = requests.filter(r => r.start > 0);
  assert.ok(w1ImageryGets.length > 0, `expected cold worker to issue imagery GETs, got ${w1ImageryGets.length}`);
  assert.equal(done1.httpGets, requests.length);
  assert.equal(done1.stats.l2Backend, "idb");
  assert.equal(done1.proof.l2Backend, "idb");
  const sample1 = await w1.inspect(cx, cy, 1);
  const pixels1 = await w1.readPixels();
  assert.ok(sample1.exact?.valid, "expected valid exact readout on worker 1");

  // Wait for the deferred (non-blocking) idle flush to publish committed segments to IDB.
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await w1.shutdown();

  // 2. Second fresh worker (brand-new engine, empty L1 RAM cache, shared IDB):
  //    serves BOTH COG headers (start === 0) and imagery from L2 with 0 HTTP GETs and identical output!
  requests.length = 0;
  const w2 = await spawnFreshWorker(t, "w2", { diskCache: "idb" });
  const done2 = await w2.renderAndWait(bounds);
  const w2HeaderGets = requests.filter(r => r.start === 0);
  const w2ImageryGets = requests.filter(r => r.start > 0);
  assert.equal(w2HeaderGets.length, 0, `expected 0 HTTP header GETs on warm L2 worker, got ${JSON.stringify(w2HeaderGets)}`);
  assert.equal(w2ImageryGets.length, 0, `expected 0 HTTP imagery GETs on warm L2 worker, got ${JSON.stringify(w2ImageryGets)}`);
  assert.equal(requests.length, 0, `expected 0 total HTTP GETs on warm L2 worker, got ${JSON.stringify(requests)}`);
  assert.ok(done2.stats.l2Hits > 0, `expected l2Hits > 0, got ${done2.stats.l2Hits}`);
  assert.ok(done2.stats.l2BytesServed > 0, `expected l2BytesServed > 0, got ${done2.stats.l2BytesServed}`);
  assert.equal(done2.stats.l2Backend, "idb");
  assert.equal(done2.proof.l2Hits, done2.stats.l2Hits);
  assert.equal(done2.httpGets, 0, "L2 hits must not increment httpGets");

  const sample2 = await w2.inspect(cx, cy, 2);
  const pixels2 = await w2.readPixels();
  assert.deepEqual(sample2.exact, sample1.exact, "warm L2 render must produce identical exact readout");
  assert.deepEqual(pixels2.pixels, pixels1.pixels, "warm L2 render must produce byte-for-byte identical pixels");

  // 3. Per-source cache: "off" and coldReload bypass L2.
  requests.length = 0;
  await w2.renderAndWait(bounds, {
    coldReload: true,
    inputs: [{ url: "https://tiles.example.test/svalbard.tif", cache: "off" }],
  });
  assert.ok(requests.filter(r => r.start > 0).length > 0, "coldReload / cache:off must bypass L2");

  // 4. clearDiskCache empties IDB so a subsequent fresh worker must fetch imagery over HTTP again.
  const ack = await w2.clearDiskCache(42);
  assert.equal(ack.error, undefined);
  assert.equal(mem.rows("segments").length, 0);
  assert.equal(mem.rows("spans").length, 0);
  await w2.shutdown();

  requests.length = 0;
  const w3 = await spawnFreshWorker(t, "w3", { diskCache: "idb" });
  await w3.renderAndWait(bounds);
  assert.ok(requests.filter(r => r.start > 0).length > 0, "fresh worker after clearDiskCache must fetch imagery over HTTP");
});

test("decode_worker populates IDB L2 under slab backpressure (rc===1 retries) and serves second render with 0 HTTP imagery GETs", async t => {
  const mem = createMemoryIDB();
  const httpRequests = [];

  async function runWithDecodeWorker(cancelAtEnd = false) {
    const wasm = (await WebAssembly.instantiate(compiledWasm, {})).exports;
    const abi = new Abi(wasm, wasm.rg_engine_new(48 << 20, 16));
    abi.setDrainingEnabled(false);
    // Request the full 512-row height of Tile 0 so the foreground query genuinely
    // consumes the whole tile and never triggers early-stop POLL.cancel mid-stream.
    const width = 64, height = 512;
    const stage = wasm.rg_alloc(65536);
    const output = new Uint8Array(width * height * 4);
    let done = null, cancelled = false, failure = null, l2Responses = 0, httpCounted = 0, overrunsSeen = 0;
    // Diagnostics the decoder sends once an async L2 flush has settled.
    const flushDiagnostics = [];

    const decoderEnv = {
      location: { href: "https://app.example.test/", origin: "https://app.example.test" },
      indexedDB: mem.indexedDB,
      IDBKeyRange: mem.IDBKeyRange,
      crypto: globalThis.crypto,
      fetch(href, options) {
        assert.equal(options.cache, "no-store");
        const [, s, e] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
        const start = Number(s);
        const end = Math.min(Number(e) + 1, svalbardTiff.length);
        httpRequests.push({ start, end });
        return Promise.resolve(new Response(svalbardTiff.subarray(start, end), {
          status: 206,
          headers: {
            "Content-Range": `bytes ${start}-${end - 1}/${svalbardTiff.length}`,
            "ETag": '"svalbard-v1"',
          },
        }));
      },
    };

    const pool = new DecodePool({
      module: compiledWasm,
      cap: 1,
      epoch: wasm.rg_decode_epoch(abi.handle),
      budget: 8 << 20,
      slabs: 1,
      slabBytes: 4096, // small slab to exercise rc===1 backpressure retries in decode_worker
      windowRows: 4,
      diskCache: "idb",
      diskCacheBytes: 64 << 20,
      spawn: () => {
        const { port1, port2 } = new MessageChannel();
        port1.addEventListener("message", ({ data }) => {
          if (data?.type === "diskCacheDiagnostics") flushDiagnostics.push(data.l2);
        });
        if (cancelAtEnd) {
          const instantiate = WebAssembly.instantiate;
          t.mock.method(WebAssembly, "instantiate", async (...args) => {
            const { exports: x } = await instantiate(...args);
            return {
              exports: {
                ...x,
                rg_dec_end(dec, fetchId, ok) {
                  const rc = x.rg_dec_end(dec, fetchId, ok);
                  if (rc === 0) {
                    // Schedule cancel right after the synchronous w.commit() while
                    // the final async drain() is still in flight.
                    port2.onmessage({ data: { type: "cancel", epoch: pool.epoch, fetchId } });
                  }
                  return rc;
                },
              },
            };
          }, { times: 1 });
        }
        serveDecoder(port2, decoderEnv);
        return port1;
      },
      activate: (...args) => wasm.rg_activate_decoder(abi.handle, ...args),
      lost: worker => { abi.decoderLost(worker); failure = `worker ${worker} lost`; },
      consume: async (m, route) => {
        try {
          if (m.transportSource === "l2" && m.type === "headers") l2Responses++;
          if (m.transportSource !== "l2" && (m.type === "headers" || m.type === "end") && !route.httpCounted) {
            route.httpCounted = true;
            route.onHttpGet?.();
          }
          if (m.cursor !== undefined && m.cursor > route.cursor) {
            abi.remoteProgress(m.fetchId, m.cursor);
            route.cursor = m.cursor;
          }
          if (m.type === "headers") abi.remoteResponse(m);
          else if (m.type === "strip") {
            abi.ingestRows(m, new Uint8Array(m.slab, 0, m.byteLen));
          } else if (m.type === "block") abi.remoteBlock(m);
          else if (m.type === "cancelled") {
            cancelled = true;
            abi.remoteCancelled(m);
          } else if (m.type === "end") {
            overrunsSeen += m.overruns ?? 0;
            if (m.ok) abi.fetchEnd(m.fetchId, true);
            else abi.fetchFail(m.fetchId, m.cause);
          }
          pump();
        } catch (err) {
          failure = err?.message ?? String(err);
          throw err;
        }
      },
    });
    t.after(() => {
      pool.shrink();
      wasm.rg_free(stage, 65536);
      wasm.rg_engine_free(abi.handle);
    });

    await pool.prime(1, 5000);
    assert.equal(pool.readyCount(), 1, "expected an active decode worker");
    const src = abi.resolveSource("https://tiles.example.test/svalbard.tif", null);
    abi.setTransport(src, abi.resolveOrigin("https://tiles.example.test"), 0);
    const ir = compileFormula("b0", { b0: 0 });
    const qid = abi.submit("ir", {
      sources: [src],
      numInputs: 1,
      ifd: 0,
      window: [0, 0, width, height],
      vmin: 0,
      vmax: 256,
      ramp: 0,
      ir,
    });

    function pump() {
      while (!done && !failure) {
        const rec = abi.poll(1_000_000);
        if (rec.code === 0) break;
        if (rec.code === 1) {
          // Header fetch served directly with ETag so decodeFetch gets the validator.
          const start = Number(rec.offset);
          const end = Math.min(start + Number(rec.len), svalbardTiff.length);
          const slice = svalbardTiff.subarray(start, end);
          abi.responseHeaders({
            fetchId: rec.fetchId,
            status: 206,
            crStart: BigInt(start),
            crEnd: BigInt(end - 1),
            len: BigInt(slice.length),
            completeLength: BigInt(svalbardTiff.length),
            validator: '"svalbard-v1"',
          });
          for (let pos = 0; pos < slice.length; pos += 65536) {
            const chunk = slice.subarray(pos, pos + 65536);
            new Uint8Array(wasm.memory.buffer, stage, chunk.length).set(chunk);
            assert.equal(wasm.rg_ingest_bytes(abi.handle, rec.fetchId, stage, chunk.length), 0);
          }
          abi.fetchEnd(rec.fetchId, true);
        } else if (rec.code === POLL.decodeFetch) {
          pool.dispatch(rec, {
            validator: abi.fetchValidator(rec.fetchId),
            url: abi.sourceUrl(rec.source),
            revision: null,
            noStore: false,
            bypassL2: false,
            onHttpGet: () => { httpCounted++; },
            measure: false,
            headerMs: 5000,
            idleMs: 5000,
          });
        } else if (rec.code === POLL.extendDecode) {
          pool.extend(rec);
        } else if (rec.code === POLL.externalDecode) {
          abi.externalFailed(rec);
        } else if (rec.code === POLL.cancel) {
          pool.cancel(rec.fetchId);
        } else if (rec.code === POLL.readCredit) {
          continue;
        } else if (rec.code === 2) {
          const [x, y, w, h] = rec.rect;
          const bytes = new Uint8Array(wasm.memory.buffer, abi.fragmentPtr(rec.token), rec.len);
          for (let row = 0; row < h; row++) {
            output.set(bytes.subarray(row * w * 4, (row + 1) * w * 4), ((y + row) * width + x) * 4);
          }
          abi.releaseFrag(rec.token);
        } else if (rec.code === 3) {
          done = rec.stats;
        } else if (rec.code === 4) {
          continue;
        } else if (rec.code < 0) {
          failure = rec.message;
        }
      }
    }

    pump();
    await waitFor(() => failure || ((cancelAtEnd ? cancelled : done) && pool.routes.size === 0));
    assert.equal(failure, null);
    assert.ok(qid > 0);
    return { output, l2Responses, httpCounted, overrunsSeen, l2Stats: pool.l2Stats(), pool, flushDiagnostics };
  }

  // First render: cold decode_worker fetches imagery over HTTP and populates IDB.
  const first = await runWithDecodeWorker();
  assert.ok(httpRequests.length > 0, "expected cold decode_worker to fetch imagery over HTTP");
  assert.equal(first.httpCounted, httpRequests.length);
  assert.equal(first.l2Responses, 0);
  assert.ok(first.overrunsSeen > 0, "expected cold HTTP ingest to exercise rc===1 backpressure retries");
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  // The flush outcome reaches the pool after the `end` that triggered it: the decoder's
  // diagnostics there reflect the completed write (its storage estimate was consulted).
  await waitFor(() => first.flushDiagnostics.length > 0);
  {
    const [{ worker, ...l2 }] = first.pool.l2Diagnostics();
    assert.equal(worker, 0);
    assert.deepEqual(l2, first.flushDiagnostics.at(-1));
    assert.equal(l2.estimate, "missing", "the flush's capacity check is reported");
    assert.equal(l2.l2WriteDrops, 0);
  }

  // Second render: brand-new decode_worker serves imagery from IDB with 0 HTTP GETs and identical pixels!
  httpRequests.length = 0;
  const second = await runWithDecodeWorker();
  assert.equal(httpRequests.length, 0, `expected 0 HTTP imagery GETs on warm decode_worker, got ${httpRequests.length}`);
  assert.equal(second.httpCounted, 0, "L2 hits in decode_worker must not be counted as HTTP GETs");
  assert.ok(second.l2Responses > 0, "expected decode_worker to mark responses with transportSource: 'l2'");
  assert.ok(second.l2Stats.l2Hits > 0, "expected decodePool.l2Stats().l2Hits > 0");
  assert.ok(second.overrunsSeen > 0, "expected warm L2 ingest to exercise rc===1 backpressure retries");
  assert.deepEqual(second.output, first.output, "warm decode_worker L2 render must produce identical RGBA output");

  // DecodePool.clearDiskCache() awaits explicit ack from live decode worker and clears IDB.
  const clearPool = new DecodePool({
    module: compiledWasm,
    cap: 1,
    epoch: 1,
    budget: 8 << 20,
    slabs: 1,
    slabBytes: 4096,
    windowRows: 4,
    diskCache: "idb",
    diskCacheBytes: 64 << 20,
    spawn: () => {
      const { port1, port2 } = new MessageChannel();
      serveDecoder(port2, {
        location: { href: "https://app.example.test/", origin: "https://app.example.test" },
        indexedDB: mem.indexedDB,
        IDBKeyRange: mem.IDBKeyRange,
        crypto: globalThis.crypto,
      });
      return port1;
    },
    activate: () => true,
    lost: () => {},
    consume: async () => {},
  });
  t.after(() => clearPool.shrink());
  await clearPool.prime(1, 5000);
  await clearPool.clearDiskCache(2000);
  // The clear ack carries the decoder's diagnostics, so the clear's outcome is visible at once.
  const [cleared] = clearPool.l2Diagnostics();
  assert.ok(cleared?.lastClear, `clear ack diagnostics: ${JSON.stringify(cleared)}`);
  assert.equal(cleared.lastClear.retained, 0);
  assert.equal(mem.rows("spans").length, 0);
  assert.equal(mem.rows("segments").length, 0);

  // Post-commit cancellation regression: a committed span must still flush and publish
  // to IDB if cancel arrives during the final drain() after rg_dec_end() + w.commit().
  httpRequests.length = 0;
  await runWithDecodeWorker(true);
  assert.ok(httpRequests.length > 0, "expected a fresh HTTP imagery range after clearDiskCache");
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  assert.ok(mem.rows("spans").length > 0);
});

test("L2 header persistence respects Cache-Control no-cache/max-age=0 and invalidates on validator change", async t => {
  const mem = createMemoryIDB();
  const prevIDB = globalThis.indexedDB;
  const prevRange = globalThis.IDBKeyRange;
  globalThis.indexedDB = mem.indexedDB;
  globalThis.IDBKeyRange = mem.IDBKeyRange;
  t.after(() => {
    if (prevIDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = prevIDB;
    if (prevRange === undefined) delete globalThis.IDBKeyRange;
    else globalThis.IDBKeyRange = prevRange;
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });

  let cacheControl = "no-cache";
  let etag = '"svalbard-v1"';
  const requests = [];
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "h2" }]);
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return Promise.resolve(new Response(wasmBytes, { headers: { "Content-Type": "application/wasm" } }));
    }
    const [, startStr, lastStr] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const start = Number(startStr);
    const end = Math.min(Number(lastStr) + 1, svalbardTiff.length);
    requests.push({ start, end, ifMatch: options.headers["If-Match"] ?? null });
    if (options.headers["If-Match"] && options.headers["If-Match"] !== etag) {
      return Promise.resolve(new Response(null, { status: 412, statusText: "Precondition Failed" }));
    }
    return Promise.resolve(new Response(svalbardTiff.subarray(start, end), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end - 1}/${svalbardTiff.length}`,
        "ETag": etag,
        ...(cacheControl ? { "Cache-Control": cacheControl } : {}),
      },
    }));
  });

  // 1. With Cache-Control: no-cache, fresh worker must NOT serve unvalidated header from L2.
  const w1 = await spawnFreshWorker(t, "nocache-1", { diskCache: "idb" });
  const probed = await w1.probe(1);
  const bounds = probed.bounds[0].slice(0, 4);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await w1.shutdown();

  requests.length = 0;
  const w2 = await spawnFreshWorker(t, "nocache-2", { diskCache: "idb" });
  await w2.probe(1);
  assert.ok(requests.filter(r => r.start === 0).length > 0, "Cache-Control: no-cache must not serve unvalidated L2 header");
  await w2.shutdown();

  // 2. With Cache-Control: public, max-age=3600, fresh worker gets 0 header GETs,
  //    and coldReload picks up a new ETag and replaces the cached object version.
  cacheControl = "public, max-age=3600";
  const w3 = await spawnFreshWorker(t, "maxage-1", { diskCache: "idb" });
  await w3.renderAndWait(bounds);
  await waitFor(() => mem.rows("segments").length >= 2);
  await w3.shutdown();

  requests.length = 0;
  const w4 = await spawnFreshWorker(t, "maxage-2", { diskCache: "idb" });
  await w4.probe(1);
  assert.equal(requests.filter(r => r.start === 0).length, 0, "max-age=3600 header must hit L2 on fresh worker");

  // Rotate ETag on server; coldReload bypasses L2 and expires stale v1 in IDB.
  etag = '"svalbard-v2"';
  requests.length = 0;
  await w4.renderAndWait(bounds, { coldReload: true });
  assert.ok(requests.filter(r => r.start === 0).length > 0, "coldReload must re-fetch header over HTTP");
  await w4.shutdown();

  // 3. A subsequent fresh worker w5 after coldReload must NOT reuse stale v1; it must fetch v2!
  requests.length = 0;
  const w5 = await spawnFreshWorker(t, "maxage-3", { diskCache: "idb" });
  await w5.renderAndWait(bounds);
  assert.ok(requests.filter(r => r.start === 0).length > 0, "fresh worker after coldReload must fetch v2 header over HTTP");
  await waitFor(() => mem.rows("objects").some(o => o.validator === '"svalbard-v2"'));
  await w5.shutdown();
});

test("412 or changed validator on HTTP imagery GET expires cached L2 header so next worker fetches fresh version", async t => {
  const mem = createMemoryIDB();
  const prevIDB = globalThis.indexedDB;
  const prevRange = globalThis.IDBKeyRange;
  globalThis.indexedDB = mem.indexedDB;
  globalThis.IDBKeyRange = mem.IDBKeyRange;
  t.after(() => {
    if (prevIDB === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = prevIDB;
    if (prevRange === undefined) delete globalThis.IDBKeyRange;
    else globalThis.IDBKeyRange = prevRange;
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });

  let etag = '"rot-v1"';
  const requests = [];
  t.mock.method(performance, "getEntriesByName", () => [{ nextHopProtocol: "h2" }]);
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      return Promise.resolve(new Response(wasmBytes, { headers: { "Content-Type": "application/wasm" } }));
    }
    const [, startStr, lastStr] = options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const start = Number(startStr);
    const end = Math.min(Number(lastStr) + 1, svalbardTiff.length);
    requests.push({ start, end, ifMatch: options.headers["If-Match"] ?? null });
    if (options.headers["If-Match"] && options.headers["If-Match"] !== etag) {
      return Promise.resolve(new Response(null, { status: 412, statusText: "Precondition Failed" }));
    }
    return Promise.resolve(new Response(svalbardTiff.subarray(start, end), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end - 1}/${svalbardTiff.length}`,
        "ETag": etag,
        "Cache-Control": "public, max-age=3600",
      },
    }));
  });

  // 1. Worker 1 probes ONLY (caches header for v1 in L2, no imagery spans cached).
  const w1 = await spawnFreshWorker(t, "412-w1", { diskCache: "idb" });
  const probed = await w1.probe(1);
  const bounds = probed.bounds[0].slice(0, 4);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await w1.shutdown();

  // 2. Server rotates to v2. Worker 2 serves v1 header from L2, then its imagery GET receives
  //    v2 (validator changed) or 412, which expires the v1 header in IDB!
  etag = '"rot-v2"';
  requests.length = 0;
  const w2 = await spawnFreshWorker(t, "412-w2", { diskCache: "idb" });
  await assert.rejects(w2.renderAndWait(bounds), /412|Precondition|validator changed|rejected/i);
  assert.equal(requests.filter(r => r.start === 0).length, 0, "w2 served v1 header from L2 before hitting validator mismatch");
  assert.ok(requests.some(r => r.start > 0), "w2 issued HTTP imagery GET");
  await w2.shutdown();

  // 3. Worker 3 must now fetch the v2 header over HTTP (not loop on stale v1!) and render cleanly.
  requests.length = 0;
  const w3 = await spawnFreshWorker(t, "412-w3", { diskCache: "idb" });
  await w3.renderAndWait(bounds);
  assert.ok(requests.filter(r => r.start === 0).length > 0, "w3 must re-fetch header over HTTP after validator mismatch expiry");
  await waitFor(() => mem.rows("objects").some(o => o.validator === '"rot-v2"'));
  await w3.shutdown();
});

// ---------------------------------------------------------------------------------------------
// Access scopes (#264): protected defaults, opt-in partitions, managed signatures, redaction
// ---------------------------------------------------------------------------------------------

const SENTINEL = "SENTINELsig264";
const PRIVATE = "https://tiles.example.test/svalbard.tif";
const signed = (sig, extra = "") => `${PRIVATE}?X-Amz-Signature=${SENTINEL}${sig}${extra}`;
const json = value => JSON.stringify(value, (_, v) => typeof v === "bigint" ? String(v) : v);

function countIdbOpens() {
  const opens = { n: 0 };
  const idb = globalThis.indexedDB;
  globalThis.indexedDB = { open(...args) { opens.n++; return idb.open(...args); } };
  return opens;
}

async function boundsOf(t) {
  const { requests } = mockSvalbardCache(t);
  const w = await spawnFreshWorker(t, "bounds", { diskCache: "off" });
  const probed = await w.probe(1);
  await w.shutdown();
  requests.length = 0;
  return probed.bounds[0].slice(0, 4);
}

test("protected default: zero L2 reads and writes (header included), no-store fetches, nothing protected in done", async t => {
  const bounds = await boundsOf(t);
  const { mem, requests } = mockSvalbardCache(t);
  const opens = countIdbOpens();
  const ctx = createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/" }] });
  const w = await spawnFreshWorker(t, "protected-default", { diskCache: "auto", accessScope: ctx.wire() });
  const done = await w.renderAndWait(bounds, {}, [signed("a")]);
  assert.ok(requests.length > 0 && requests.some(r => r.start === 0));
  assert.ok(requests.every(r => r.url.includes(SENTINEL)), "the wire URL carries the managed signature");
  await flush();
  assert.equal(opens.n, 0, "a protected default never opens IndexedDB");
  assert.equal(mem.rows("segments").length + mem.rows("objects").length, 0);
  assert.equal(done.stats.l2Hits, 0);
  assert.deepEqual(done.fetchedUrls, [], "protected URLs are omitted from fetchedUrls");
  assert.ok(!json(w.events).includes(SENTINEL));
});

test("cachePartition: two accounts on one URL/ETag/length never share L2; a new session needs a live header pin", async t => {
  const bounds = await boundsOf(t);
  const { mem, requests } = mockSvalbardCache(t);
  const account = partition => createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/",
    cachePartition: partition }] });
  // Account A, first session: everything over the network, persisted under A's partition.
  const a1 = await spawnFreshWorker(t, "acct-a1", { diskCache: "idb", accessScope: account("acct-a").wire() });
  const doneA1 = await a1.renderAndWait(bounds, {}, [signed("a1")]);
  assert.ok(requests.some(r => r.start > 0));
  assert.equal(doneA1.stats.l2Hits, 0);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await a1.shutdown();
  const rows = json(mem.rows("objects")) + json(mem.rows("spans")) + json(mem.rows("segments"));
  assert.ok(!rows.includes(SENTINEL) && !rows.includes("tiles.example.test"), "cache metadata holds only opaque keys");

  // Account B, same URL, ETag and length: no L2 hit, every byte from the network.
  requests.length = 0;
  const b = await spawnFreshWorker(t, "acct-b", { diskCache: "idb", accessScope: account("acct-b").wire() });
  const doneB = await b.renderAndWait(bounds, {}, [signed("b")]);
  assert.equal(doneB.stats.l2Hits, 0, "account B never reads account A's partition");
  assert.ok(requests.some(r => r.start === 0) && requests.some(r => r.start > 0));
  await b.shutdown();

  // Account A, new session (new scope, same partition): the header must come from the network
  // (no unvalidated offset-0 bootstrap); once it pins the strong ETag + length, imagery is warm.
  requests.length = 0;
  const a2 = await spawnFreshWorker(t, "acct-a2", { diskCache: "idb", accessScope: account("acct-a").wire() });
  const doneA2 = await a2.renderAndWait(bounds, {}, [signed("a2")]);
  assert.ok(requests.some(r => r.start === 0), "the first header read is a live network pin");
  assert.equal(requests.filter(r => r.start > 0).length, 0, "pinned imagery is served from the partition");
  assert.ok(doneA2.stats.l2Hits > 0);
  assert.deepEqual(doneA2.fetchedUrls, []);
});

test("managed signature rotation keeps the source and warm blocks; a new versionId does not", async t => {
  const bounds = await boundsOf(t);
  const { requests } = mockSvalbardCache(t);
  const ctx = createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/" }] });
  const w = await spawnFreshWorker(t, "rotation", { diskCache: "off", accessScope: ctx.wire() });
  await w.renderAndWait(bounds, {}, [signed("one", "&versionId=1")]);
  assert.ok(requests.length > 0);
  requests.length = 0;
  // Same object, rotated signature: no header refetch and no imagery refetch (same source id).
  const rotated = await w.renderAndWait(bounds, {}, [signed("two", "&versionId=1")]);
  assert.equal(requests.length, 0, `rotation refetched ${json(requests.map(r => r.start))}`);
  assert.equal(rotated.httpGets, 0);
  // Another version of the same path is a different object: its header is fetched again with
  // the current wire signature.
  const versioned = await w.renderAndWait(bounds, {}, [signed("three", "&versionId=2")]);
  assert.ok(requests.some(r => r.start === 0), "a new versionId must not reuse version 1");
  assert.ok(requests.every(r => r.url.includes("three") && r.url.includes("versionId=2")));
  assert.ok(versioned.httpGets > 0);
});

test("public diagnostics: fetchedUrls keep origin and path only; failures never echo signed URLs", async t => {
  const bounds = await boundsOf(t);
  const { requests } = mockSvalbardCache(t);
  const w = await spawnFreshWorker(t, "public-diag", { diskCache: "off" });
  const done = await w.renderAndWait(bounds, {}, [`${PRIVATE}?tile=1#frag`]);
  assert.deepEqual(done.fetchedUrls, [PRIVATE]);
  assert.ok(requests.length > 0);
  // An unrouted signed URL is protected: a failing request reports no URL, query or body.
  t.mock.method(globalThis, "fetch", () => Promise.reject(new TypeError(`fetch failed for ${signed("boom")}`)));
  const before = w.events.length;
  await w.send({ type: "nativeTiles3857", sources: [signed("boom", "&versionId=9")], irBytes: compileFormula("b0", { b0: 0 }),
    bounds, width: 64, height: 64, arenaBytes: 1 << 24, bandRows: 16, vmin: 0, vmax: 256, rampKind: 0,
    slowMo: "off", sliceMs: 5000 });
  const error = await waitFor(() => w.events.slice(before).find(e => e.type === "error"));
  assert.ok(!error.message.includes(SENTINEL), error.message);
  assert.ok(!error.message.includes("svalbard.tif?"), error.message);
});
