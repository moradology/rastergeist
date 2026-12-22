// End-to-end tests for the persistent OPFS/IDB L2 byte cache wired into
// worker.js and decode_worker.js / DecodePool.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { compileFormula } from "../../dist/host/expr.js";
import { createByteCache } from "../host/byte_cache.js";
import { Abi, POLL } from "../host/abi.js";
import { DecodePool } from "../host/decode_pool.js";
import { serveDecoder } from "../host/decode_worker.js";
import { gpu } from "./gl_mock.mjs";
import { createRequestContext } from "../host/request_context.js";
import { RequestAgent } from "../host/request_broker.js";
import { azureSas, azureSig, azureUserSas, sigV2Session, sigV4, sigV4Sdk } from "./signed_urls.mjs";

const workerUrl = new URL("../../dist/host/worker.js", import.meta.url);
const wasmBytes = await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url));
const compiledWasm = await WebAssembly.compile(wasmBytes);
const svalbardTiff = await readFile(new URL("../demo/fixtures/svalbard_deflate_3413.tif", import.meta.url));
const seamTiff = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));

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
    drop: (name, row) => stores[name].rows.delete(JSON.stringify(keyPathVal(row, stores[name].keyPath))),
    /** Resolves between transactions, when `drop` and `put` cannot be undone by a running one. */
    async idle() { for (let q; q !== queue;) await (q = queue); },
    /** Transactions started from now on wait for `gate`. */
    hold(gate) { queue = queue.then(() => gate); },
    put: (name, row) => stores[name].rows.set(JSON.stringify(keyPathVal(row, stores[name].keyPath)), structuredClone(row)),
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

async function spawnFreshWorker(t, tag, { diskCache = "idb", diskCacheBytes = 64 << 20, accessScope, requestPort } = {}) {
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
    ...(accessScope ? { scope: accessScope, requestPort } : {}),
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

test("cachePartition: query-selected representations of one path never share L2; a rotated signature still does", async t => {
  const bounds = await boundsOf(t);
  const { mem, requests } = mockSvalbardCache(t);
  const session = () => createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/",
    cachePartition: "acct" }] }).wire();
  const a1 = await spawnFreshWorker(t, "item-a1", { diskCache: "idb", accessScope: session() });
  await a1.renderAndWait(bounds, {}, [signed("a1", "&item=A")]);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await a1.shutdown();

  // The server reuses one ETag and length for both items: only the selector tells them apart.
  requests.length = 0;
  const b = await spawnFreshWorker(t, "item-b", { diskCache: "idb", accessScope: session() });
  const doneB = await b.renderAndWait(bounds, {}, [signed("b", "&item=B")]);
  assert.equal(doneB.stats.l2Hits, 0, "item B never reads item A's entry");
  assert.ok(requests.some(r => r.start > 0), "item B's imagery comes from its own URL");
  await b.shutdown();

  requests.length = 0;
  const a2 = await spawnFreshWorker(t, "item-a2", { diskCache: "idb", accessScope: session() });
  await a2.renderAndWait(bounds, {}, [signed("a2", "&item=A")]);
  assert.equal(requests.filter(r => r.start > 0).length, 0, "item A stays warm under a rotated signature");
  await a2.shutdown();
  const rows = json(mem.rows("objects")) + json(mem.rows("spans")) + json(mem.rows("segments"));
  assert.ok(!rows.includes(SENTINEL) && !rows.includes("item="), "cache metadata holds only opaque keys");
});

test("cachePartition: a rotated SigV2 signature with temporary credentials stays warm", async t => {
  const bounds = await boundsOf(t);
  const { mem, requests } = mockSvalbardCache(t);
  const session = () => createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/",
    cachePartition: "acct" }] }).wire();
  const w1 = await spawnFreshWorker(t, "v2-1", { accessScope: session() });
  await w1.renderAndWait(bounds, {}, [`${PRIVATE}?${sigV2Session("a")}`]);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  requests.length = 0;
  await w1.renderAndWait(bounds, {}, [`${PRIVATE}?${sigV2Session("b")}`]);
  assert.equal(requests.length, 0, "the rotated signature reads the same resident source");
  await w1.shutdown();
  const w2 = await spawnFreshWorker(t, "v2-2", { accessScope: session() });
  const done = await w2.renderAndWait(bounds, {}, [`${PRIVATE}?${sigV2Session("c")}`]);
  assert.deepEqual(requests.map(r => r.start), [0], "a new session only needs its live header pin");
  assert.ok(done.stats.l2Hits > 0);
  await w2.shutdown();
});

/** A 2-chunk Zarr store whose objects share one length and one ETag: only the URL tells them apart. */
function zarrStore(t) {
  const { mem } = mockSvalbardCache(t); // its IndexedDB; the fetch mock is replaced below
  const size = 512;
  const doc = Buffer.from(JSON.stringify({
    zarr_format: 3, node_type: "array", data_type: "uint8", shape: [1, 2 * size], dimension_names: ["y", "x"],
    fill_value: 0, chunk_grid: { name: "regular", configuration: { chunk_shape: [1, size] } },
    chunk_key_encoding: { name: "v2" }, codecs: [{ name: "bytes" }],
  }).padEnd(size));
  const objects = { "zarr.json": doc, "0.0": new Uint8Array(size).fill(10), "0.1": new Uint8Array(size).fill(200) };
  let gets = [];
  t.mock.method(globalThis, "fetch", async (href, options) => {
    const { pathname } = new URL(href);
    if (pathname.endsWith(".wasm")) return new Response(wasmBytes, { headers: { "Content-Type": "application/wasm" } });
    const name = pathname.split("/").at(-1);
    const headers = { ETag: '"1"', "Content-Length": String(size) };
    if (options.method === "HEAD") return new Response(null, { headers });
    gets.push(name);
    return new Response(objects[name], { status: 206, headers: { ...headers, "Content-Range": `bytes 0-${size - 1}/${size}` } });
  });
  const ownImageData = typeof globalThis.ImageData !== "function";
  if (ownImageData) globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };
  t.after(() => { if (ownImageData) delete globalThis.ImageData; });

  async function session(tag, routes) {
    const events = [], pixels = new Uint8Array(8 * size);
    gets = [];
    const scope = { location: workerUrl, postMessage: msg => events.push(msg) };
    globalThis.self = scope;
    globalThis.requestAnimationFrame = f => setImmediate(() => f(performance.now()));
    await import(`${workerUrl}?zarr=${tag}-${Math.random()}`);
    const send = data => scope.onmessage({ data });
    const ctx = { fillRect() {}, putImageData({ data, width }, x) { pixels.set(data.subarray(0, width * 4), x * 4); } };
    await send({ type: "init", canvas: { getContext: kind => kind === "2d" ? ctx : null }, diskCache: "idb",
      scope: createRequestContext({ routes }).wire() });
    await send({ type: "run", sources: ["https://tiles.example.test/data.zarr"], irBytes: compileFormula("b0", { b0: 0 }),
      width: 2 * size, height: 1, arenaBytes: 1 << 24, vmin: 0, vmax: 255, rampKind: 0, slowMo: "off" });
    await waitFor(() => events.some(e => e.type === "done" || e.type === "error"));
    assert.deepEqual(events.filter(e => e.type === "error"), []);
    return { gets, pixels: [pixels[0], pixels[4 * size]] };
  }
  return { mem, objects, session };
}

test("cachePartition: child objects of one Zarr store never share a key or a pin", { timeout: 10000 }, async t => {
  const { mem, session } = zarrStore(t);
  const routes = [{ id: "tenant", match: "https://tiles.example.test/", cachePartition: "acct" }];
  const cold = await session("cold", routes);
  assert.deepEqual(cold.gets.toSorted(), ["0.0", "0.1", "zarr.json"]);
  assert.notEqual(cold.pixels[0], cold.pixels[1], "the chunks differ");
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  // The metadata's live read pins only the metadata: neither chunk may be served through it.
  const next = await session("next", routes);
  assert.deepEqual(next.pixels, cold.pixels, "each chunk shows its own bytes");
  assert.deepEqual(next.gets.toSorted(), ["0.0", "0.1", "zarr.json"]);
  assert.equal(new Set(mem.rows("spans").map(s => s.objectKey)).size, 3, "one key per object");
});

test("a Zarr child on a protected route never uses the public store's cache policy", { timeout: 10000 }, async t => {
  const { mem, objects, session } = zarrStore(t);
  const chunk = "https://tiles.example.test/data.zarr/0.0";
  const routes = [{ id: "chunk", match: chunk }];
  const first = await session("public-store", routes);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  objects["0.0"] = new Uint8Array(512).fill(90); // another grant's representation, same ETag and length
  const second = await session("public-store-2", routes);
  assert.deepEqual(second.gets, ["0.0"], "only the protected chunk is read again");
  assert.notEqual(second.pixels[0], first.pixels[0], "the previous grant's chunk is not shown");
  assert.equal(second.pixels[1], first.pixels[1]);
  assert.equal(new Set(mem.rows("spans").map(s => s.objectKey)).size, 2, "the protected chunk is never stored");

  // A protected store and a protected child must agree on the partition.
  for (const [partition, stored] of [["acct", 3], ["other", 2], [undefined, 2]]) {
    const clearer = await spawnFreshWorker(t, "clear", {});
    await clearer.clearDiskCache();
    await clearer.shutdown();
    await session(`mixed-${partition}`, [{ id: "chunk", match: chunk, cachePartition: partition },
      { id: "store", match: "https://tiles.example.test/", cachePartition: "acct" }]);
    await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
    assert.equal(new Set(mem.rows("spans").map(s => s.objectKey)).size, stored, `child partition ${partition}`);
  }
});

test("cachePartition: selectors a server may tell apart never share L2 or a source", async t => {
  const bounds = await boundsOf(t);
  const session = () => createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/",
    cachePartition: "acct" }] }).wire();
  const sas = `?sv=2026-01-01&${azureSig("t")}`;
  for (const [a, b] of [["?versionId=a+b", "?versionId=a%20b"], ["?b=1&b=2", "?b=2&b=1"], ["?sr=1", "?sr=2"],
    ["?expires=1", "?expires=2"], ["?item=1&?X-Amz-Signature=A", "?item=1&?X-Amz-Signature=B"],
    ["?item=A&token=t", "?item=B&token=t"], ["?token=t&sr=1", "?token=t&sr=2"], [`${sas}&st=CA`, `${sas}&st=NY`],
    [`${sas}&sp=r&sr=b&se=CA`, `${sas}&sp=r&sr=b&se=NY`]]) {
    const { mem, requests } = mockSvalbardCache(t);
    const w1 = await spawnFreshWorker(t, "sel-1", { accessScope: session() });
    await w1.renderAndWait(bounds, {}, [PRIVATE + a]);
    await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
    requests.length = 0;
    await w1.renderAndWait(bounds, {}, [PRIVATE + a]);
    assert.equal(requests.length, 0, `${a} itself stays resident`);
    await w1.shutdown();
    const w2 = await spawnFreshWorker(t, "sel-2", { accessScope: session() });
    const other = await w2.renderAndWait(bounds, {}, [PRIVATE + b]);
    assert.equal(other.stats.l2Hits, 0, `${b} never reads the entry of ${a}`);
    requests.length = 0;
    await w2.renderAndWait(bounds, {}, [PRIVATE + a]);
    assert.ok(requests.some(r => r.start === 0 && r.url.endsWith(a)), `${a} is not ${b}'s resident source`);
    await w2.shutdown();
  }
});

test("parameters beside a signature keep in-memory sources apart; a rotated signature does not", async t => {
  const bounds = await boundsOf(t);
  const { requests } = mockSvalbardCache(t);
  const session = createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/" }] }).wire();
  const w = await spawnFreshWorker(t, "beside", { diskCache: "off", accessScope: session });
  const reads = async query => {
    requests.length = 0;
    await w.renderAndWait(bounds, {}, [`${PRIVATE}?${query}`]);
    return requests.length;
  };
  for (const service of ["execute-api", "s3"]) {
    const v4 = seed => `scene=${service}&${sigV4(seed, service)}`;
    assert.ok(await reads(v4("a")) > 0);
    assert.equal(await reads(v4("b")), 0, `${service}: only the signature rotated`);
    for (const extra of ["x-id=GetObject", "X-Amz-Content-Sha256=UNSIGNED-PAYLOAD", "x-amz-checksum-mode=ENABLED"]) {
      assert.ok(await reads(`${v4("a")}&${extra}`) > 0, `${service}: ${extra} may select a representation`);
      assert.equal(await reads(`${v4("b")}&${extra}`), 0);
    }
  }
  assert.ok(await reads(azureSas("a")) > 0);
  assert.equal(await reads(azureSas("b")), 0);
  assert.ok(await reads(azureSas("b").replace("sp=r", "sp=rl")) > 0, "the grant stays in the identity");
});

/** A partitioned session whose requests go through `route`'s hooks; `signed` counts signer calls. */
function hookedSession(t, route) {
  const count = { signed: 0 };
  const { transformRequest } = route;
  const ctx = createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/", cachePartition: "acct",
    ...route, ...(transformRequest ? { transformRequest: r => { count.signed++; return transformRequest(r); } } : {}) }] });
  const broker = ctx.openBroker({ workerGen: 1 });
  t.after(() => broker.close());
  return { count, ctx, accessScope: ctx.wire(), requestPort: broker.port };
}

test("a request hook that may select another object bypasses L2; one that only signs stays warm", async t => {
  const bounds = await boundsOf(t);
  const run = async (tag, route) => {
    const s = hookedSession(t, route);
    const w = await spawnFreshWorker(t, tag, s);
    const done = await w.renderAndWait(bounds, {}, [PRIVATE]);
    for (let i = 0; i < 50; i++) await flush();
    await w.shutdown();
    return { done, ...s };
  };
  const cases = {
    "query selector": item => ({ transformRequest: r => ({ url: `${r.url}?item=${item}` }) }),
    "signed query selector": item => ({ transformRequest: r => ({ url: `${r.url}?item=${item}&${sigV4(SENTINEL)}` }) }),
    "SDK constant for another service than S3": () => ({ transformRequest: r => ({
      url: `${r.url}?${sigV4(SENTINEL, "execute-api")}&x-id=GetObject` }) }),
    "patched header": item => ({ transformRequest: () => ({ headers: { "X-Item": item } }) }),
    "header named like a credential parameter": item => ({ transformRequest: () => ({ headers: { Policy: item } }) }),
    "selector beside a SAS": item => ({ transformRequest: r => ({ url: `${r.url}?item=${item}&${azureSas(SENTINEL)}` }) }),
    "incomplete SAS": item => ({ transformRequest: r => ({ url: `${r.url}?sv=2022-11-02&sr=b&${azureSig(item)}` }) }),
    "static header": item => ({ headers: { "X-Item": item } }),
  };
  for (const [name, route] of Object.entries(cases)) {
    const { mem, requests } = mockSvalbardCache(t);
    await run("hook-a", route("A"));
    requests.length = 0;
    const { done } = await run("hook-b", route("B"));
    assert.equal(done.stats.l2Hits, 0, `${name}: B never reads what A's hook selected`);
    assert.ok(requests.some(r => r.start > 0), name);
    assert.equal(mem.rows("objects").length + mem.rows("segments").length, 0, `${name}: nothing is stored`);
  }

  const { mem, requests } = mockSvalbardCache(t);
  let n = 0;
  const signer = { headers: { Authorization: `Bearer ${SENTINEL}` }, transformRequest: r => ({
    url: `${r.url}?${sigV4(SENTINEL + ++n)}`, headers: { "X-Amz-Security-Token": SENTINEL } }) };
  const cold = await run("sign-a", signer);
  assert.equal(cold.count.signed, requests.length, "a miss is signed once");
  assert.ok(mem.rows("segments").some(s => s.state === "published"));
  requests.length = 0;
  const warm = await run("sign-b", signer);
  assert.ok(warm.done.stats.l2Hits > 0);
  assert.equal(requests.filter(r => r.start > 0).length, 0, "a signer that only signs keeps the cache warm");
  assert.ok(!json(["objects", "spans", "segments"].map(mem.rows)).includes(SENTINEL));

  // The hook is asked before each read: one that starts selecting mid-session is honoured at once.
  requests.length = 0;
  const flip = await run("sign-flip", { transformRequest: r => r.range.startsWith("bytes=0-") ? null : { url: `${r.url}?item=B` } });
  assert.equal(flip.done.stats.l2Hits, 0);
  assert.ok(requests.some(r => r.start > 0) && requests.filter(r => r.start > 0).every(r => r.url.endsWith("?item=B")));

  for (const [name, query] of Object.entries({ sigV4Sdk, azureSas, azureUserSas })) {
    const { mem, requests } = mockSvalbardCache(t);
    const route = { transformRequest: r => ({ url: `${r.url}?${query(SENTINEL + ++n)}` }) };
    await run(`${name}-a`, route);
    requests.length = 0;
    const { done } = await run(`${name}-b`, route);
    assert.ok(done.stats.l2Hits > 0, `${name} only signs`);
    assert.equal(requests.filter(r => r.start > 0).length, 0, name);
    assert.ok(mem.rows("segments").some(s => s.state === "published"), name);
  }
});

/** The first imagery read the engine hands to a decode worker for the test raster. */
async function decoderRead(t) {
  const wasm = (await WebAssembly.instantiate(compiledWasm, {})).exports;
  const abi = new Abi(wasm, wasm.rg_engine_new(48 << 20, 16));
  t.after(() => wasm.rg_engine_free(abi.handle));
  abi.setDrainingEnabled(false);
  assert.ok(wasm.rg_activate_decoder(abi.handle, 0, 8 << 20, 65536, 2, 4));
  const src = abi.resolveSource(PRIVATE, null), stage = wasm.rg_alloc(svalbardTiff.length);
  abi.setTransport(src, abi.resolveOrigin(new URL(PRIVATE).origin), 0);
  abi.submit("ir", { sources: [src], numInputs: 1, ifd: 0, window: [0, 0, 64, 512], vmin: 0, vmax: 256, ramp: 0,
    ir: compileFormula("b0", { b0: 0 }) });
  for (;;) {
    const rec = abi.poll(1_000_000);
    if (rec.code === POLL.decodeFetch) {
      assert.equal(rec.tables.length, 0);
      return { desc: rec.blob.buffer, fetchId: rec.fetchId, epoch: rec.epoch, validator: abi.fetchValidator(rec.fetchId) };
    }
    assert.equal(rec.code, 1, "the header is read first");
    const start = Number(rec.offset), slice = svalbardTiff.subarray(start, start + Number(rec.len));
    abi.responseHeaders({ fetchId: rec.fetchId, status: 206, crStart: BigInt(start), crEnd: BigInt(start + slice.length - 1),
      len: BigInt(slice.length), completeLength: BigInt(svalbardTiff.length), validator: '"svalbard-v1"' });
    new Uint8Array(wasm.memory.buffer, stage, slice.length).set(slice);
    assert.equal(wasm.rg_ingest_bytes(abi.handle, rec.fetchId, stage, slice.length), 0);
    abi.fetchEnd(rec.fetchId, true);
  }
}

/** A decode worker over `mem`; `run(options)` issues `read` and reports how it ended. */
async function decoder(t, mem, read, { respond, agent } = {}) {
  const requests = [], ends = [], lane = {}, { port1, port2 } = new MessageChannel();
  t.after(() => port1.close());
  let ready = false, transport = null;
  port1.on("message", m => {
    if (m.type === "ready") ready = true;
    if (m.type === "auth") agent.serveDecoder(m, reply => port1.postMessage(reply), lane);
    if (m.type === "headers") transport = m.transportSource;
    if (m.slab) port1.postMessage({ type: "credit", epoch: read.epoch, slabs: [m.slab] }, [m.slab]);
    if (m.type === "end") ends.push({ ok: m.ok, transport });
  });
  serveDecoder(port2, {
    location: { href: "https://app.example.test/", origin: "https://app.example.test" },
    indexedDB: mem.indexedDB, IDBKeyRange: mem.IDBKeyRange, crypto: globalThis.crypto,
    async fetch(href, options) {
      const [start, last] = options.headers.Range.match(/\d+/g).map(Number);
      requests.push(String(href));
      return respond?.({ start, last, headers: options.headers }) ?? new Response(svalbardTiff.subarray(start, last + 1), { status: 206,
        headers: { "Content-Range": `bytes ${start}-${last}/${svalbardTiff.length}`, ETag: '"svalbard-v1"' } });
    },
  });
  const slabs = [new ArrayBuffer(65536), new ArrayBuffer(65536)];
  port1.postMessage({ type: "hello", worker: 0, epoch: read.epoch, module: compiledWasm, budget: 8 << 20, slabBytes: 65536,
    windowRows: 4, diskCache: "idb", diskCacheBytes: 64 << 20, timeOrigin: performance.timeOrigin, slabs }, slabs);
  await waitFor(() => ready);
  return { requests, async run(options = {}) {
    const n = ends.length;
    transport = null;
    port1.postMessage({ type: "reset", epoch: read.epoch });
    port1.postMessage({ type: "fetch", ...read, desc: read.desc.slice(0), url: PRIVATE, revision: null, noStore: false,
      bypassL2: false, measure: false, headerMs: 5000, idleMs: 5000, ...options });
    await waitFor(() => ends.length > n);
    for (let i = 0; i < 50; i++) await flush();
    return ends[n];
  } };
}

test("decode workers bypass L2 when a request hook may select another object", async t => {
  const read = await decoderRead(t);
  const session = (t, mem, transformRequest, partition = "acct") => {
    const s = hookedSession(t, { transformRequest });
    const agent = new RequestAgent({ scope: s.accessScope, port: s.requestPort, workerGen: 1 });
    t.after(() => agent.close());
    const auth = { routeId: "tenant", kind: "raster", hooked: true };
    const scope = { access: "protected", scopeId: s.ctx.scopeId, routeId: "tenant", logicalUrl: PRIVATE, partition,
      pin: { etag: '"svalbard-v1"', completeLength: BigInt(svalbardTiff.length) } };
    return decoder(t, mem, read, { agent }).then(d => ({ ...d, ...s, run: () => d.run({ auth, scope }) }));
  };
  for (const patch of [item => r => ({ url: `${r.url}?item=${item}` }), item => () => ({ headers: { "X-Item": item } })]) {
    const mem = createMemoryIDB();
    const a = await session(t, mem, patch("A"));
    assert.deepEqual(await a.run(), { ok: true, transport: "http" });
    const b = await session(t, mem, patch("B"));
    assert.deepEqual(await b.run(), { ok: true, transport: "http" }, "B never reads what A's hook selected");
    assert.equal(b.requests.length, 1);
  }
  let mem;
  for (const [name, query] of Object.entries({ sigV4, sigV4Sdk, azureSas, azureUserSas })) {
    mem = createMemoryIDB();
    let n = 0;
    const sign = r => ({ url: `${r.url}?${query(SENTINEL + ++n)}` });
    const a = await session(t, mem, sign);
    assert.deepEqual(await a.run(), { ok: true, transport: "http" });
    assert.equal(a.count.signed, 1, "a miss is signed once");
    await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
    const b = await session(t, mem, sign);
    assert.deepEqual(await b.run(), { ok: true, transport: "l2" }, `${name}: a signer that only signs keeps the cache warm`);
  }
  // One session's hook starts selecting: the entry its earlier reads made is not served.
  let item = "";
  const c = await session(t, mem, r => ({ url: r.url + item }));
  assert.equal((await c.run()).transport, "l2");
  item = "?item=B";
  assert.equal((await c.run()).transport, "http");
  assert.deepEqual(c.requests, [PRIVATE + item]);
});

/**
 * A hooked route whose static header rotates, and whose cookie expires, while the first imagery
 * lookup is still waiting for storage. `answer(headers)` is the server's 401, if any.
 */
function rotatingSession(t, mem) {
  let token = "one", cookie = true, rotated = false;
  const sent = [], state = { refreshes: 0, sent };
  const s = hookedSession(t, { headers: { Authorization: "Bearer one" }, refreshScope: "object",
    refresh: async () => { state.refreshes++; cookie = true; return "retry"; },
    transformRequest: r => {
      if (!rotated && !r.range.startsWith("bytes=0-")) {
        rotated = true;
        const gate = Promise.withResolvers();
        mem.hold(gate.promise);
        setTimeout(() => {
          token = "two";
          cookie = false;
          s.ctx.updateHeaders("tenant", { Authorization: "Bearer two" });
          setTimeout(gate.resolve, 60);
        }, 20);
      }
      return null;
    } });
  return Object.assign(state, s, { answer(headers) {
    if (rotated) sent.push(headers.Authorization);
    return headers.Authorization === `Bearer ${token}` && cookie ? undefined : new Response(null, { status: 401 });
  } });
}

test("headers rotated during the L2 lookup are the ones sent, and the refresh is still available", async t => {
  await t.test("planner", async t => {
    const bounds = await boundsOf(t);
    const { mem } = mockSvalbardCache(t);
    const serve = globalThis.fetch, s = rotatingSession(t, mem);
    t.mock.method(globalThis, "fetch", (url, options) => {
      const denied = options?.headers?.Range && s.answer(options.headers);
      return denied ? Promise.resolve(denied) : serve(url, options);
    });
    const w = await spawnFreshWorker(t, "rotate", s);
    await w.renderAndWait(bounds, {}, [PRIVATE]);
    assert.ok(s.sent.length > 0);
    assert.ok(s.sent.every(value => value === "Bearer two"), s.sent.join());
    assert.equal(s.refreshes, 1);
  });
  await t.test("decoder", async t => {
    const read = await decoderRead(t), mem = createMemoryIDB(), s = rotatingSession(t, mem);
    // The database is already open, so the lookup itself waits.
    await decoder(t, mem, read).then(d => d.run());
    const agent = new RequestAgent({ scope: s.accessScope, port: s.requestPort, workerGen: 1 });
    t.after(() => agent.close());
    const d = await decoder(t, mem, read, { agent, respond: ({ headers }) => s.answer(headers) });
    const scope = { access: "protected", scopeId: s.ctx.scopeId, routeId: "tenant", logicalUrl: PRIVATE, partition: "acct",
      pin: { etag: '"svalbard-v1"', completeLength: BigInt(svalbardTiff.length) } };
    assert.deepEqual(await d.run({ auth: { routeId: "tenant", kind: "raster", hooked: true }, scope }), { ok: true, transport: "http" });
    assert.deepEqual(s.sent, ["Bearer two", "Bearer two"], "one 401 for the cookie, then its replay");
    assert.equal(s.refreshes, 1);
  });
});

test("a signature that expires during the L2 lookup is replaced before it is sent", async t => {
  const read = await decoderRead(t);
  for (const [name, lifeMs, signatures, next] of [["expired", 40, 2, ""], ["long-lived", 3600e3, 1, ""],
    ["replaced by another selection", 40, 2, "?item=B"]]) {
    const mem = createMemoryIDB(), { open } = mem.indexedDB;
    // Storage answers after the signature has expired.
    mem.indexedDB.open = (...args) => {
      const req = open(...args);
      const slow = {};
      req.onupgradeneeded = () => { slow.result = req.result; slow.onupgradeneeded?.(); };
      req.onsuccess = () => setTimeout(() => { slow.result = req.result; slow.onsuccess?.(); }, 100);
      return slow;
    };
    let expiry = 0, late = 0;
    const s = hookedSession(t, { transformRequest: r => {
      expiry = Date.now() + lifeMs;
      return { url: r.url + (s.count.signed > 1 ? next : ""), headers: { Authorization: "Bearer x" }, expiresAtMs: expiry };
    } });
    const agent = new RequestAgent({ scope: s.accessScope, port: s.requestPort, workerGen: 1 });
    t.after(() => agent.close());
    const d = await decoder(t, mem, read, { agent, respond: () => { if (Date.now() > expiry) late++; } });
    const scope = { access: "protected", scopeId: s.ctx.scopeId, routeId: "tenant", logicalUrl: PRIVATE, partition: "acct",
      pin: { etag: '"svalbard-v1"', completeLength: BigInt(svalbardTiff.length) } };
    assert.deepEqual(await d.run({ auth: { routeId: "tenant", kind: "raster", hooked: true }, scope }), { ok: true, transport: "http" });
    assert.equal(late, 0, `${name}: no expired credential is sent`);
    assert.equal(s.count.signed, signatures, name);
    if (next) assert.equal(mem.rows("objects").length, 0, "the replacement is checked too: nothing is stored");
  }
});

test("decode workers: an error response only removes a pin, and another validator on it expires the object", async t => {
  const read = await decoderRead(t);
  let respond;
  const failing = (status, headers) => () => new Response(null, { status, headers });
  const mem = createMemoryIDB();
  const d = await decoder(t, mem, read, { respond: at => respond?.(at) });
  const scope = { access: "protected", scopeId: "s", routeId: "tenant", logicalUrl: PRIVATE, partition: "acct", pin: null };
  assert.equal((await d.run({ scope })).transport, "http");
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  assert.equal((await d.run({ scope })).transport, "l2");
  for (const [status, headers] of [[502, {}], [502, { ETag: '"error-page"' }], [404, { ETag: '"svalbard-v1"' }], [416, {}]]) {
    respond = failing(status, headers);
    assert.equal((await d.run({ scope, noStore: true })).ok, false);
    respond = null;
    assert.equal((await d.run({ scope })).transport, "http", `HTTP ${status} removes the pin`);
    assert.equal((await d.run({ scope })).transport, "l2", `HTTP ${status}: a live read pins it again`);
  }

  // Public entries: any response naming another validator expires the object's freshness.
  const pub = createMemoryIDB();
  const p = await decoder(t, pub, read, { respond: at => respond?.(at) });
  await p.run();
  await waitFor(() => pub.rows("segments").some(s => s.state === "published"));
  const cache = createByteCache({ mode: "idb" }, { ...pub, crypto: globalThis.crypto });
  const fresh = () => pub.rows("objects")[0].freshUntil > 0;
  await cache.begin({ url: PRIVATE, start: 0n, end: 4n, headers: { "Cache-Control": "max-age=3600",
    validator: '"svalbard-v1"', completeLength: BigInt(svalbardTiff.length) } });
  assert.ok(fresh());
  for (const [status, headers] of [[502, {}], [404, {}], [416, {}], [416, { ETag: '"svalbard-v1"' }]]) {
    respond = failing(status, headers);
    await p.run({ noStore: true });
    assert.ok(fresh(), `HTTP ${status} ${json(headers)} is no evidence of a new version`);
  }
  for (const [status, headers] of [[502, { ETag: '"error-page"' }], [404, { ETag: '"error-page"' }], [416, { ETag: '"svalbard-v2"' }], [412, {}]]) {
    respond = null;
    await cache.begin({ url: PRIVATE, start: 0n, end: 4n, headers: { "Cache-Control": "max-age=3600",
      validator: '"svalbard-v1"', completeLength: BigInt(svalbardTiff.length) } });
    assert.ok(fresh());
    respond = failing(status, headers);
    await p.run({ noStore: true });
    assert.ok(!fresh(), `HTTP ${status} ${json(headers)} is`);
  }
});

test("a public COG replaced by a smaller one recovers once a 416 names the new version", async t => {
  const { mem } = mockSvalbardCache(t);
  const serve = globalThis.fetch;
  let bytes = svalbardTiff, etag = '"v1"', reads = [];
  t.mock.method(globalThis, "fetch", (url, options) => {
    if (!options?.headers?.Range) return serve(url, options);
    const [start, last] = options.headers.Range.match(/\d+/g).map(Number), end = Math.min(last + 1, bytes.length);
    const past = start >= bytes.length;
    reads.push([past ? 416 : 206, start]);
    return Promise.resolve(new Response(past ? null : bytes.subarray(start, end), { status: past ? 416 : 206,
      headers: { ETag: etag, "Content-Range": past ? `bytes */${bytes.length}` : `bytes ${start}-${end - 1}/${bytes.length}` } }));
  });
  const w1 = await spawnFreshWorker(t, "shrunk-1");
  const bounds = (await w1.probe(1)).bounds[0].slice(0, 4);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await w1.shutdown();

  bytes = seamTiff;
  etag = '"v2"';
  reads = [];
  const w2 = await spawnFreshWorker(t, "shrunk-2");
  await assert.rejects(w2.renderAndWait(bounds), /416|source validator changed/);
  assert.ok(reads.length > 0 && reads.every(([status]) => status === 416), "the old header came from L2");
  await w2.shutdown();

  reads = [];
  const w3 = await spawnFreshWorker(t, "shrunk-3");
  await w3.renderAndWait(bounds);
  assert.deepEqual(reads[0], [206, 0], "the third load reads the new header");
  await w3.shutdown();
});

test("planner: a 412 or another validator on any response expires a cached object", async t => {
  const bounds = await boundsOf(t);
  const { mem } = mockSvalbardCache(t);
  const serve = globalThis.fetch;
  let failure = null;
  t.mock.method(globalThis, "fetch", (url, options) => failure && options?.headers?.Range && !options.headers.Range.startsWith("bytes=0-")
    ? Promise.resolve(new Response(null, failure)) : serve(url, options));
  const fresh = () => mem.rows("objects")[0].freshUntil > 0;
  for (const [init, kept] of [[{ status: 502, headers: { ETag: '"error-page"' } }, false],
    [{ status: 404, headers: { ETag: '"error-page"' } }, false], [{ status: 502 }, true], [{ status: 416 }, true],
    [{ status: 416, headers: { ETag: '"svalbard-v2"' } }, false], [{ status: 412 }, false]]) {
    failure = null;
    const w1 = await spawnFreshWorker(t, "pub-err");
    await w1.clearDiskCache();
    await w1.renderAndWait(bounds);
    await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
    assert.ok(fresh());
    await w1.shutdown();
    failure = init;
    // Only the imagery is refetched: the header still comes from L2.
    for (const s of mem.rows("spans")) if (BigInt("0x" + s.startHex) > 0n) mem.drop("spans", s);
    const w2 = await spawnFreshWorker(t, "pub-err-2");
    await assert.rejects(w2.renderAndWait(bounds));
    assert.equal(fresh(), kept, `HTTP ${init.status}`);
    await w2.shutdown();
  }
});

test("planner: an error response removes the live pin", async t => {
  const bounds = await boundsOf(t);
  const { mem, requests } = mockSvalbardCache(t);
  const serve = globalThis.fetch;
  let failure = null;
  t.mock.method(globalThis, "fetch", (url, options) => failure && options?.headers?.Range
    ? Promise.resolve(new Response(null, failure)) : serve(url, options));
  const session = () => createRequestContext({ routes: [{ id: "tenant", match: "https://tiles.example.test/",
    cachePartition: "acct" }] }).wire();
  const w1 = await spawnFreshWorker(t, "pin-1", { accessScope: session() });
  await w1.renderAndWait(bounds, {}, [PRIVATE]);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await w1.shutdown();
  const imagery = mem.rows("spans").filter(s => BigInt("0x" + s.startHex) > 0n);
  assert.ok(imagery.length > 0);
  for (const status of [502, 404]) {
    const w = await spawnFreshWorker(t, `pin-${status}`, { accessScope: session() });
    await w.probe(1, [PRIVATE]); // the live header pins the object
    await mem.idle();
    for (const s of imagery) mem.drop("spans", s);
    failure = { status };
    await assert.rejects(w.renderAndWait(bounds, {}, [PRIVATE]));
    failure = null;
    await mem.idle();
    for (const s of imagery) mem.put("spans", s);
    requests.length = 0;
    await w.renderAndWait(bounds, {}, [PRIVATE]);
    assert.ok(requests.some(r => r.start > 0), `HTTP ${status}`);
    await w.shutdown();
  }
});

test("a read that bypasses L2 removes the live pin: planner, by a hook or a static header", async t => {
  const bounds = await boundsOf(t);
  const { mem, requests } = mockSvalbardCache(t);
  const serve = globalThis.fetch;
  let failure = null, trace = null;
  t.mock.method(globalThis, "fetch", (url, options) => failure && options?.headers?.Range
    ? Promise.resolve(new Response(null, failure)) : serve(url, options));
  const session = () => hookedSession(t, { transformRequest: () => trace && { headers: { "X-Trace": trace } } });
  const w1 = await spawnFreshWorker(t, "bypass-pin", session());
  await w1.renderAndWait(bounds, {}, [PRIVATE]);
  await waitFor(() => mem.rows("segments").some(s => s.state === "published"));
  await w1.shutdown();
  for (const how of ["hook", "static header"]) for (const status of [404, 502]) {
    const s = session(), w = await spawnFreshWorker(t, `bypass-pin-${how}-${status}`, s);
    await w.probe(1, [PRIVATE]); // the live header pins the object
    await mem.idle();
    if (how === "hook") trace = "1"; else s.ctx.updateHeaders("tenant", { "X-Trace": "1" });
    for (let i = 0; i < 50; i++) await flush();
    failure = { status };
    await assert.rejects(w.renderAndWait(bounds, { noStore: true }, [PRIVATE]));
    if (how === "hook") trace = null; else s.ctx.updateHeaders("tenant", {});
    for (let i = 0; i < 50; i++) await flush();
    requests.length = 0;
    await assert.rejects(w.renderAndWait(bounds, {}, [PRIVATE]), new RegExp(status), `${how}: HTTP ${status} is asked again`);
    failure = null;
    await w.shutdown();
  }
});

test("a read that bypasses L2 removes the live pin: decode worker", async t => {
  const read = await decoderRead(t), mem = createMemoryIDB();
  let failure = null, trace = null;
  const s = hookedSession(t, { transformRequest: () => trace && { headers: { "X-Trace": trace } } });
  const agent = new RequestAgent({ scope: s.accessScope, port: s.requestPort, workerGen: 1 });
  t.after(() => agent.close());
  const d = await decoder(t, mem, read, { agent, respond: () => failure && new Response(null, failure) });
  const scope = { access: "protected", scopeId: s.ctx.scopeId, routeId: "tenant", logicalUrl: PRIVATE, partition: "acct", pin: null };
  const run = options => d.run({ auth: { routeId: "tenant", kind: "raster", hooked: true }, scope, ...options });
  assert.equal((await run()).transport, "http");
  await waitFor(() => mem.rows("segments").some(x => x.state === "published"));
  for (const [name, options, status] of [["hook", {}, 404], ["hook", {}, 502],
    ["static header", { scope: { ...scope, partition: null, bypassed: "acct" } }, 404]]) {
    assert.equal((await run()).transport, "l2", `${name}: pinned`);
    trace = name === "hook" ? "1" : null;
    failure = { status };
    assert.equal((await run({ ...options, noStore: true })).ok, false);
    trace = failure = null;
    assert.equal((await run()).transport, "http", `${name}: HTTP ${status} removes the pin`);
  }
  trace = "1";
  assert.equal((await run()).transport, "http", "a served bypass is no evidence about the cached object");
  trace = null;
  assert.equal((await run()).transport, "http");
  assert.equal((await run()).transport, "l2");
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
