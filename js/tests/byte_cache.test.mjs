import test from "node:test";
import assert from "node:assert/strict";
import { crc32, update } from "../host/byte_cache_crc32.js";
import { createByteCache } from "../host/byte_cache.js";
import { hex64, openByteCacheDB } from "../host/byte_cache_idb.js";
import { DecodePool } from "../host/decode_pool.js";
import { responseHeaders } from "../host/fetch_timing.mjs";
import { azureSas, azureSig, azureUserSas, cloudCdn, cloudFront, gcsV4, sigV2, sigV2Session, sigV4, sigV4Sdk } from "./signed_urls.mjs";

function compare(a, b) {
  if (!Array.isArray(a)) return a < b ? -1 : a > b ? 1 : 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    const c = compare(a[i], b[i]);
    if (c) return c;
  }
  return a.length - b.length;
}

const path = (row, key) => Array.isArray(key) ? key.map(k => row[k]) : row[key];

// One FIFO transaction queue shared across connections. Requests see staged
// writes in order. Commit a snapshot only after all request callbacks drain.
function memoryDB() {
  let stores = {}, queue = Promise.resolve(), created = false;
  const faults = {};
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
            tx.oncomplete();
            release();
          });
        });
        return req;
      }
      const tx = {
        abort() {
          if (active) { active = false; tx.onabort(); release(); }
        },
        objectStore(name) {
          assert.ok(names.includes(name));
          const store = () => copy[name];
          function query(index, arg) {
            const key = index ? store().indexes[index] : store().keyPath;
            const entries = [...store().rows.values()].map(row => ({ row, k: path(row, key) }));
            return entries.filter(({ k }) => arg === undefined || (arg?.lower !== undefined ?
              compare(k, arg.lower) >= (arg.lowerOpen ? 1 : 0) && compare(k, arg.upper) <= 0 : compare(k, arg) === 0))
              .sort((a, b) => compare(a.k, b.k)).map(e => e.row);
          }
          const reader = index => ({
            get: key => request(() => query(index, key)[0]),
            getAll: (key, n) => request(() => query(index, key).slice(0, n)),
            getAllKeys: key => request(() => query(index, key).map(r => path(r, store().keyPath))),
          });
          function put(row, unique) {
            return request(() => {
              if (faults.fullStore === name) throw new DOMException("full", "QuotaExceededError");
              const key = JSON.stringify(path(row, store().keyPath));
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
                cursor.onsuccess();
              };
            }
            next();
            return cursor;
          }
          return { ...reader(), openCursor, index: reader, add: row => put(row, true), put: row => put(row, false),
            clear: () => request(() => { store().rows.clear(); }),
            delete: key => request(() => store().rows.delete(JSON.stringify(key))) };
        },
      };
      return tx;
    },
  };
  return {
    db, faults, rows: name => [...stores[name].rows.values()],
    IDBKeyRange: { bound: (lower, upper, lowerOpen) => ({ lower, upper, lowerOpen }) },
    indexedDB: {
      open(name, version) {
        assert.equal(name, "rastergeist-byte-cache");
        assert.equal(version, 1);
        const req = { result: db };
        queueMicrotask(() => {
          if (!created) req.onupgradeneeded();
          created = true;
          req.onsuccess();
        });
        return req;
      },
    },
  };
}

function environment() {
  const files = new Map(), locks = new Set(), removed = [], reads = [];
  const missing = () => { throw new DOMException("missing", "NotFoundError"); };
  const env = { ...memoryDB(), files, locks, removed, reads, navigator: { connection: {} } };
  function checkQuota() {
    if (env.full) throw new DOMException("full", "QuotaExceededError");
  }
  const dir = {
    async getFileHandle(id, { create } = {}) {
      if (!files.has(id)) {
        if (!create) missing();
        files.set(id, new Uint8Array());
      }
      return {
        async createSyncAccessHandle() {
          if (locks.has(id)) throw new Error("exclusive");
          locks.add(id);
          return {
            write(data, { at }) {
              checkQuota();
              const n = Math.min(2, data.length);
              const bytes = new Uint8Array(at + n);
              bytes.set(files.get(id));
              bytes.set(data.subarray(0, n), at);
              files.set(id, bytes);
              return n;
            },
            flush() { env.onFlush?.(id); },
            close() { locks.delete(id); },
          };
        },
        async createWritable() {
          let bytes;
          return {
            async write(data) { checkQuota(); bytes = data.slice(); },
            async close() { files.set(id, bytes); },
            async abort() {},
          };
        },
        async getFile() {
          reads.push(id);
          if (locks.has(id)) throw new Error("locked");
          if (env.badProbe) return new Blob([]);
          return new Blob([files.get(id)]);
        },
      };
    },
    async removeEntry(id) {
      if (locks.has(id)) throw new Error("locked");
      if (!files.delete(id)) missing();
      removed.push(id);
    },
  };
  env.navigator.storage = { async getDirectory() {
    return { async getDirectoryHandle(name) {
      assert.equal(name, "rastergeist-byte-cache-v1");
      return dir;
    } };
  } };
  return env;
}

const url = "https://example.org/a.tif";
const tag = '"v1"';
const lm = "Wed, 21 Oct 2015 07:28:00 GMT";
const range = (start, end, validator = tag) => ({ url, start: BigInt(start), end: BigInt(end), validator });
const data = (start, end) => Uint8Array.from({ length: end - start }, (_, i) => i + start);
function input(a, b, validator = tag) {
  return { ...range(a, b, validator), headers: { validator, completeLength: 1000n } };
}
async function put(cache, a, b, validator = tag, extra = {}) {
  const writer = await cache.begin({ ...input(a, b, validator), ...extra });
  assert.ok(writer);
  const bytes = data(a, b);
  writer.append(bytes.subarray(0, 1));
  writer.append(bytes.subarray(1));
  await writer.commit();
}
async function hit(cache, a, b, kind, validator = tag) {
  const result = await cache.lookup(range(a, b, validator));
  assert.equal(result?.hitKind, kind);
  assert.deepEqual(result.bytes, data(a, b));
  return result;
}

test("IEEE CRC32 and unsigned keys", () => {
  const bytes = new TextEncoder().encode("123456789");
  assert.equal(crc32(bytes), 0xcbf43926);
  assert.equal(update(crc32(bytes.slice(0, 3)), bytes.slice(3)), 0xcbf43926);
  assert.equal(hex64(1n), "0000000000000001");
  assert.equal(hex64(2n ** 64n - 1n), "ffffffffffffffff");
  assert.throws(() => hex64(2n ** 64n));
  assert.throws(() => hex64(-1n));
});

test("idle flush, exact and smallest covering range, revision and fragment isolation", async () => {
  const env = environment(), c = createByteCache({}, env);
  await put(c, 0, 40);
  await put(c, 10, 30, tag, { url: url + "#ignored" });
  assert.equal(await c.lookup(range(10, 30)), null);
  await c.flush();
  assert.equal(env.files.size, 1);
  const result = await hit(c, 10, 30, "exact");
  assert.deepEqual(result.headers, { status: 206, crStart: 10n, crEnd: 29n, len: 20n,
    completeLength: 1000n, validator: tag });
  env.files.values().next().value[0] ^= 1; // larger record must not be selected
  for (const [a, b] of [[10, 15], [25, 30], [14, 20]]) await hit(c, a, b, "covering");
  assert.equal(c.stats().l2CoveringHits, 3);
  assert.equal(c.stats().l2BytesServed, 36);
  assert.equal(await c.lookup(range(30, 41)), null);
  assert.equal(await c.lookup({ ...range(10, 30), revision: "other" }), null);
  assert.equal(await c.lookup({ ...range(10, 30), signal: AbortSignal.abort() }), null);
});

test("greedy contiguous reconstruction, overlap, four-record bound and one byte hole", async () => {
  const c = createByteCache({ maxSegmentRecords: 2 }, environment());
  for (const [a,b] of [[0,5],[5,10],[9,15],[15,20],[20,25],[26,30]]) await put(c,a,b);
  await hit(c, 1, 9, "reconstructed");
  await hit(c, 0, 20, "reconstructed");
  assert.equal(c.stats().l2ReconstructedHits, 2);
  assert.equal(await c.lookup(range(0, 25)), null);
  assert.equal(await c.lookup(range(20, 30)), null);
});

test("Sentinel-2 CORS hidden ETag and Content-Range, visible Last-Modified only", async () => {
  const c = createByteCache({}, environment());
  const raw = new Headers({ "Last-Modified": lm, "Content-Length": "5" });
  for (const a of [0, 5]) {
    const headers = responseHeaders({ status: 206, type: "cors", headers: raw }, 1, BigInt(a), BigInt(a+4));
    await put(c, a, a + 5, lm, { headers, responseHeaders: raw });
  }
  await c.flush();
  assert.equal((await hit(c, 1, 4, "covering", lm)).headers.completeLength, null);
  assert.equal(await c.lookup(range(0, 10, lm)), null);
});

for (const fault of ["flip", "missing", "short"]) test(fault + " prunes only corrupt mapping", async () => {
  const env = environment(), c = createByteCache({}, env);
  await put(c, 0, 10);
  await c.flush();
  const [[id, bytes]] = env.files;
  if (fault === "missing") env.files.delete(id);
  if (fault === "flip") bytes[9] ^= 1;
  if (fault === "short") env.files.set(id, bytes.slice(0, 9));
  for (let i = 0; i < 2; i++) assert.equal(await c.lookup(range(0, 2)), null);
  assert.equal(c.stats().l2Corruptions, 1);
  assert.equal(env.rows("spans").length, 0);
});

test("sync short writes stay unpublished until close, concurrent workers share metadata", async () => {
  const env = environment(), writer = createByteCache({ writerMode: "sync" }, env);
  const reader = createByteCache({}, env);
  await reader.lookup(range(0, 8));
  await put(writer, 0, 8);
  // A sync handle cannot yield on this thread. Pause the worker at the
  // publication boundary, retaining its exclusive lock across the reader tx.
  const root = await env.navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle("rastergeist-byte-cache-v1");
  const original = dir.getFileHandle;
  const paused = Promise.withResolvers(), resume = Promise.withResolvers();
  dir.getFileHandle = async (...args) => {
    const file = await original(...args);
    const sync = file.createSyncAccessHandle;
    file.createSyncAccessHandle = async () => {
      const handle = await sync();
      paused.resolve(args[0]);
      await resume.promise;
      return handle;
    };
    return file;
  };
  const db = await openByteCacheDB(env);
  const [{ objectKey, versionKey }] = env.rows("objects");
  let duringWrite, lockedAtFlush;
  env.onFlush = segmentId => {
    lockedAtFlush = env.locks.has(segmentId);
    // Start a second connection's transaction after the final short write
    // but before close releases the lock.
    duringWrite = db.lookupCandidates(objectKey, versionKey, hex64(0), hex64(0), hex64(8));
  };
  const flushing = writer.flush();
  const id = await paused.promise;
  assert.ok(env.locks.has(id));
  assert.equal(await reader.lookup(range(0, 8)), null);
  assert.ok(!env.reads.includes(id));
  resume.resolve();
  await flushing;
  env.onFlush = null;
  assert.equal(lockedAtFlush, true);
  assert.deepEqual(await duringWrite, []);
  assert.equal(env.locks.size, 0);
  await hit(reader, 0, 8, "exact");
  await Promise.all([put(writer, 8, 12), put(reader, 12, 20)]);
  await Promise.all([writer.flush(), reader.flush()]);
  await hit(reader, 0, 20, "reconstructed");
  assert.equal(env.rows("meta")[0].committedBytes, 20);
});

test("FIFO eviction removes the oldest physical segment even after a hit", async () => {
  const env = environment(), c = createByteCache({ maxBytes: 8, maxSegmentBytes: 4 }, env);
  await put(c, 0, 4);
  const [id] = env.files.keys();
  await put(c, 4, 8);
  await hit(c, 0, 4, "exact");
  await put(c, 8, 12);
  assert.ok(env.removed.includes(id));
  assert.equal(env.files.size, 2);
  assert.equal(c.stats().l2SegmentsRemoved, 1);
  assert.equal(await c.lookup(range(0, 4)), null);
  await hit(c, 4, 12, "reconstructed");
  await c.clear();
  assert.equal(env.files.size, 0);
  for (const name of ["objects", "segments", "spans", "blobs"])
    assert.deepEqual(env.rows(name), []);
  assert.equal(env.rows("meta")[0].committedBytes, 0);
  assert.equal(env.rows("meta")[0].reservedBytes, 0);
  assert.ok(env.rows("meta")[0].epoch >= 2);
});

test("generation fences stale buffered writers, including validator reuse and length change", async () => {
  const env = environment(), c = createByteCache({}, env), other = createByteCache({}, env);
  await put(c, 0, 4);
  await c.flush();
  await put(c, 4, 8);
  await put(other, 0, 4, '"new"');
  await other.flush();
  await c.flush();
  assert.equal(c.stats().l2WriteDrops, 1);
  assert.equal(await c.lookup(range(0, 4)), null);
  await hit(c, 0, 4, "exact", '"new"');
  await put(c, 8, 12);
  await c.flush();
  assert.equal(await c.lookup(range(0, 4)), null);
  await put(c, 12, 16, tag, { headers: { validator: tag, completeLength: 2000n } });
  await c.flush();
  assert.equal(await c.lookup(range(8, 16)), null);
  assert.equal(env.rows("objects")[0].generation, 4);
});

test("reservation ownership, expiry, budget and conditional pruning", async () => {
  const env = environment(), db = await openByteCacheDB(env);
  const r = await db.reserveSegment("a", 8, 1000, 10);
  assert.equal(await db.reserveSegment("b", 3, 1000, 10), null);
  assert.equal(await db.publishSegment("a", "wrong", [], "opfs"), false);
  assert.deepEqual(await db.sweepExpiredReservations(Date.now() + 2000), ["a"]);
  assert.equal((await db.getBudget()).reservedBytes, 0);
  assert.equal(await db.publishSegment("a", r.token, [], "opfs"), false);
  const c = createByteCache({ maxSegmentRecords: 1 }, env);
  await put(c, 0, 4);
  const [old] = env.rows("spans");
  await put(c, 0, 4);
  await db.invalidateSpan([old.objectKey, old.versionKey, old.startHex, old.endHex], old.segmentId, old.position);
  await hit(c, 0, 4, "exact");
});

test("admission vetoes sensitive and bypassed requests on both paths", async () => {
  const env = environment(), c = createByteCache({}, env);
  const q = input(0, 2);
  for (const name of ["X-Amz-Signature","X-Goog-Signature","sig","Signature","Policy","Key-Pair-Id",
    "AWSAccessKeyId","token","X-Amz-Request-Payer","userProject","X-Amz-SignedHeaders"]) {
    const query = { ...q, url: url + "?" + name + "=x-amz-request-payer" };
    assert.equal(await c.begin(query), null, name);
    assert.equal(await c.lookup(query), null);
  }
  for (const extra of [{ url: "https://user:pass@example.org" }, { bypass: true }, { coldReload: true },
    { cache: "off" }, { noStore: true }, { saveData: true }, { bypass: { noStore: true } },
    { headers: { validator: 'W/"weak"' } }, { headers: {} }, { headers: { validator: tag, status: 200 } }])
    assert.equal(await c.begin({ ...q, ...extra }), null);
  for (const value of ["public, no-store", "PRIVATE", 'private="foo"'])
    assert.equal(await c.begin({ ...q, responseHeaders: new Headers({ "Cache-Control": value }) }), null);
  env.navigator.connection.saveData = true;
  assert.equal(await c.begin(q), null);
  env.navigator.connection.saveData = false;
  assert.equal(await createByteCache({ mode: "off" }, env).begin(q), null);
  assert.equal(env.reads.length, 0);
});

test("bounded writers reject oversized, partial, aborted and overlong records", async () => {
  const env = environment(), c = createByteCache({ maxSpanBytes: 4 }, env);
  assert.equal(await c.begin(input(0, 5)), null);
  for (const n of [3, 4, 5]) {
    const w = await c.begin(input(0, 4));
    w.append(data(0, n));
    if (n === 4) w.abort();
    await w.commit();
  }
  await c.flush();
  assert.equal(env.files.size, 0);
  assert.equal(c.stats().l2WriteDrops, 2);
});

test("capacity uses committed plus a quarter of available storage", async () => {
  const env = environment(), c = createByteCache({ maxSegmentRecords: 1 }, env);
  env.navigator.storage.estimate = async () => ({ quota: 100, usage: 83 });
  await put(c, 0, 5);
  assert.equal(c.stats().l2WriteDrops, 1);
  await put(c, 0, 4);
  await put(c, 4, 8);
  await hit(c, 0, 8, "reconstructed");
});

for (const writerMode of ["sync", "async"]) test(writerMode + " quota failure releases reservation", async () => {
  const env = environment(), c = createByteCache({ writerMode }, env);
  await put(c, 0, 4);
  env.full = true;
  await c.flush();
  assert.equal(env.locks.size, 0);
  assert.equal(env.files.size, 0);
  assert.equal(env.rows("meta")[0].reservedBytes, 0);
  assert.equal(c.stats().l2WriteDrops, 1);
  env.full = false;
  await put(c, 0, 4);
  await c.flush();
  await hit(c, 0, 4, "exact");
});

test("failed probe falls back to IDB blobs and verifies CRC across connections", async () => {
  const env = environment(), c = createByteCache({}, env);
  env.badProbe = true;
  await put(c, 0, 4);
  await c.flush();
  assert.equal(c.stats().backend, "idb");
  assert.equal(env.files.size, 0);
  const reader = createByteCache({ mode: "idb" }, env);
  assert.equal((await hit(reader, 0, 4, "exact")).backend, "idb");
  env.rows("blobs")[0].bytes[3] ^= 1;
  assert.equal(await reader.lookup(range(0, 2)), null);
  assert.equal(reader.stats().l2Corruptions, 1);
  await reader.clear();
  assert.deepEqual(env.rows("blobs"), []);
});

test("unavailable IDB disables persistence and absorbs asynchronous errors", async () => {
  const env = environment();
  env.indexedDB.open = () => {
    const req = { error: new Error("denied") };
    queueMicrotask(() => req.onerror());
    return req;
  };
  const c = createByteCache({}, env);
  assert.equal(await c.begin(input(0, 4)), null);
  assert.equal(await c.lookup(range(0, 4)), null);
  await c.flush();
  await assert.rejects(c.clear(), /denied/);
  assert.equal(c.stats().backend, "off");
  assert.equal(env.reads.length, 0);
});

test("a version change before idle flush keeps fresh and unrelated records", async () => {
  const env = environment(), c = createByteCache({}, env);
  const stale = await c.begin(input(0, 4));
  stale.append(data(0, 4));
  await put(c, 4, 8);
  await put(c, 8, 12, tag, { revision: "independent" });
  await put(c, 12, 16, '"new"');
  await stale.commit();
  await c.flush();
  assert.equal(c.stats().l2WriteDrops, 2);
  assert.equal(env.rows("meta")[0].committedBytes, 8);
  await hit(c, 12, 16, "exact", '"new"');
  assert.deepEqual((await c.lookup({ ...range(8, 12), revision: "independent" })).bytes, data(8, 12));
});

test("high u64 offsets survive storage, lookup and slicing without Number rounding", async () => {
  const env = environment(), c = createByteCache({}, env);
  const end = (1n << 64n) - 1n;
  const q = range(end - 8n, end);
  const writer = await c.begin({ ...q, headers: { validator: tag, completeLength: end } });
  writer.append(data(0, 8));
  await writer.commit();
  await c.flush();
  const hit = await c.lookup({ ...q, start: end - 3n });
  assert.equal(hit.headers.crEnd, end - 1n);
  assert.deepEqual(hit.bytes, data(5, 8));
});

test("dense lookback window still finds nearby covering and adjacent spans", async () => {
  const c = createByteCache({}, environment());
  for (let i = 0; i < 70; i++) await put(c, i, i + 1);
  await put(c, 70, 80);
  await put(c, 80, 90);
  await c.flush();
  await hit(c, 72, 78, "covering");
  await hit(c, 72, 85, "reconstructed");
});

test("IDB quota abort rolls back publication and frees the reservation", async () => {
  const env = environment(), c = createByteCache({ mode: "idb" }, env);
  await put(c, 0, 8);
  env.faults.fullStore = "spans";
  await c.flush();
  assert.equal(c.stats().l2WriteDrops, 1);
  assert.deepEqual(env.rows("blobs"), []);
  assert.deepEqual(env.rows("spans"), []);
  assert.equal(env.rows("meta")[0].reservedBytes, 0);
  assert.equal(env.rows("meta")[0].committedBytes, 0);
  assert.equal(env.reads.length, 0);
});

test("persistent cacheEpoch fences stale buffered writer across clearAll and completeLength change", async () => {
  const env = environment();
  const a = createByteCache({}, env);
  const b = createByteCache({}, env);
  // A buffers [0, 4) with completeLength 1000n (not flushed yet)
  await put(a, 0, 4, tag, { headers: { validator: tag, completeLength: 1000n } });
  // B clears the cache, bumping persistent epoch
  await b.clear();
  // B publishes [4, 8) with completeLength 2000n
  await put(b, 4, 8, tag, { headers: { validator: tag, completeLength: 2000n } });
  await b.flush();
  // A flushes its pre-clear buffered [0, 4)
  await a.flush();
  // [0, 4) MUST miss and never resurrect or corrupt completeLength
  assert.equal(await b.lookup(range(0, 4)), null);
  assert.equal(await a.lookup(range(0, 4)), null);
  assert.equal(a.stats().l2WriteDrops, 1);
  const h = await hit(b, 4, 8, "exact");
  assert.equal(h.headers.completeLength, 2000n);
});

test("clearAll retains retiring segment rows when OPFS removal fails and mode=off clear still wipes persisted data", async () => {
  const env = environment(), c = createByteCache({}, env);
  await put(c, 0, 4);
  await c.flush();
  const [segId] = env.files.keys();
  env.locks.add(segId);
  await c.clear();
  // Metadata is cleared, but locked segment stays retiring for later recovery
  assert.deepEqual(env.rows("objects"), []);
  assert.deepEqual(env.rows("spans"), []);
  assert.equal(env.rows("segments").length, 1);
  assert.equal(env.rows("segments")[0].state, "retiring");
  assert.equal(env.files.has(segId), true);
  // Unlock and let a fresh instance recover retiring segments on init
  env.locks.delete(segId);
  const c2 = createByteCache({}, env);
  await c2.lookup(range(0, 4));
  assert.equal(env.files.size, 0);
  assert.deepEqual(env.rows("segments"), []);
  // Populate again, then verify a mode="off" cache still clears persisted origin data
  await put(c2, 0, 4);
  await c2.flush();
  assert.equal(env.files.size, 1);
  const offCache = createByteCache({ mode: "off" }, env);
  await offCache.clear();
  assert.equal(env.files.size, 0);
  assert.deepEqual(env.rows("spans"), []);
  assert.deepEqual(env.rows("segments"), []);
});

test("reserveSegment sweeps expired reservations live before rejecting", async () => {
  const env = environment(), db = await openByteCacheDB(env);
  const now = 10_000;
  const r1 = await db.reserveSegment("seg1", 4, 100, 4, now);
  assert.ok(r1);
  assert.equal(await db.reserveSegment("seg2", 4, 100, 4, now + 50), null);
  const r2 = await db.reserveSegment("seg2", 4, 100, 4, now + 100);
  assert.ok(r2);
  assert.deepEqual(r2.retired, ["seg1"]);
  assert.equal((await db.getBudget()).reservedBytes, 4);
});

test("small maxBytes seals buffered segments against min(maxSegmentBytes, maxBytes)", async () => {
  const env = environment(), c = createByteCache({ maxBytes: 6 }, env);
  await put(c, 0, 4);
  await put(c, 4, 8);
  await c.flush();
  assert.equal(c.stats().l2WriteDrops, 0);
  await hit(c, 4, 8, "exact");
});

test("blocked IDB open and stalled lookup/begin degrade cleanly within opTimeoutMs", async () => {
  // 1. Blocked IDB open
  const blockedEnv = environment();
  blockedEnv.indexedDB.open = () => {
    const req = {};
    queueMicrotask(() => req.onblocked?.());
    return req;
  };
  const blockedCache = createByteCache({ opTimeoutMs: 25 }, blockedEnv);
  assert.equal(await blockedCache.lookup(range(0, 4)), null);
  assert.equal(await blockedCache.begin(input(0, 4)), null);
  assert.equal(blockedCache.stats().backend, "off");

  // 2. Stalled lookup/begin on an otherwise open DB
  const stalledEnv = environment();
  const c = createByteCache({ opTimeoutMs: 25 }, stalledEnv);
  await put(c, 0, 4);
  await c.flush();
  // Stall OPFS getFileHandle read
  const root = await stalledEnv.navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle("rastergeist-byte-cache-v1");
  dir.getFileHandle = () => new Promise(() => {});
  assert.equal(await c.lookup(range(0, 4)), null);
});

test("IDB fallback reuses segment blob reads within a single reconstructed lookup", async () => {
  const env = environment();
  const c = createByteCache({ mode: "idb" }, env);
  await put(c, 0, 4);
  await put(c, 4, 8);
  await c.flush();
  assert.equal(env.rows("blobs").length, 1);
  // Spy on indexedDB transactions to verify blobs store is only read once for 2 spans in 1 segment
  const origOpen = env.indexedDB.open;
  let blobTxCount = 0;
  env.indexedDB.open = (...args) => {
    const req = origOpen(...args);
    const origOnSuccess = req.onsuccess;
    queueMicrotask(() => {
      const db = req.result;
      const origTx = db.transaction;
      db.transaction = (names, ...rest) => {
        if (names.length === 1 && names[0] === "blobs") blobTxCount++;
        return origTx.call(db, names, ...rest);
      };
    });
    return req;
  };
  const reader = createByteCache({ mode: "idb" }, env);
  await hit(reader, 0, 8, "reconstructed");
  assert.equal(blobTxCount, 1);
});

test("stale writer under tight cap does not evict post-clear or newer-version entries", async () => {
  // 1. Stale epoch after clear() under a 6-byte cap
  {
    const env = environment();
    const a = createByteCache({ maxBytes: 6 }, env);
    const b = createByteCache({ maxBytes: 6 }, env);
    // Old 4-byte writer buffers in epoch 1 (not flushed yet)
    await put(a, 0, 4);
    // Clear bumps persistent epoch to 2
    await b.clear();
    // New 4-byte entry published in epoch 2 (4/6 bytes committed)
    await put(b, 4, 8);
    await b.flush();
    assert.equal(env.rows("meta")[0].committedBytes, 4);
    assert.equal(env.rows("segments").length, 1);
    // Stale writer flushes: must be rejected in reserveSegment BEFORE evicting b's entry
    await a.flush();
    assert.equal(a.stats().l2WriteDrops, 1);
    assert.equal(env.rows("meta")[0].committedBytes, 4);
    assert.equal(env.rows("segments").length, 1);
    await hit(b, 4, 8, "exact");
    assert.equal(await b.lookup(range(0, 4)), null);
  }

  // 2. Stale object generation under a 6-byte cap (without clear())
  {
    const env = environment();
    const a = createByteCache({ maxBytes: 6 }, env);
    const b = createByteCache({ maxBytes: 6 }, env);
    // Old 4-byte writer buffers with ETag "v1" (generation 1)
    await put(a, 0, 4, '"v1"');
    // Newer 4-byte entry with ETag "v2" bumps object generation to 2 and commits 4/6 bytes
    await put(b, 4, 8, '"v2"');
    await b.flush();
    assert.equal(env.rows("meta")[0].committedBytes, 4);
    // Stale generation-1 writer flushes: must NOT evict the generation-2 segment
    await a.flush();
    assert.equal(a.stats().l2WriteDrops, 1);
    assert.equal(env.rows("meta")[0].committedBytes, 4);
    await hit(b, 4, 8, "exact", '"v2"');
    assert.equal(await b.lookup(range(0, 4, '"v1"')), null);
  }
});

test("clear() propagates IDB clearAll failures honestly and keeps queue self-recovering", async () => {
  // Active mode ("idb")
  const env = environment();
  const c = createByteCache({ mode: "idb" }, env);
  await put(c, 0, 4);
  await c.flush();
  env.faults.fullStore = "meta";
  await assert.rejects(c.clear(), (e) => e?.name === "QuotaExceededError" || /full/.test(String(e?.message)));
  // Queue tail must self-recover after a rejected clear()
  env.faults.fullStore = null;
  await c.clear();
  assert.deepEqual(env.rows("spans"), []);
  await put(c, 8, 12);
  await c.flush();
  await hit(c, 8, 12, "exact");

  // mode: "off" must also propagate clearAll() failures instead of swallowing them
  const off = createByteCache({ mode: "off" }, env);
  env.faults.fullStore = "meta";
  await assert.rejects(off.clear(), (e) => e?.name === "QuotaExceededError" || /full/.test(String(e?.message)));
  env.faults.fullStore = null;
  await off.clear();
  assert.deepEqual(env.rows("spans"), []);
});

test("enabled-mode clear() rejects on first and second calls when indexedDB.open() fails", async () => {
  for (const mode of ["auto", "idb"]) {
    const env = environment();
    env.indexedDB.open = () => {
      throw new Error(`open boom (${mode})`);
    };
    const c = createByteCache({ mode }, env);
    // Trigger init() failure first so ready is memoized as false
    assert.equal(await c.lookup(range(0, 4)), null);
    assert.equal(await c.begin(input(0, 4)), null);
    // Explicit clear() must still reject honestly on BOTH first and second calls
    await assert.rejects(c.clear(), new RegExp(`open boom \\(${mode}\\)`));
    await assert.rejects(c.clear(), new RegExp(`open boom \\(${mode}\\)`));
  }
});

test("clear() rejects promptly within opTimeoutMs when an IDB transaction stalls", async () => {
  const env = environment();
  const c = createByteCache({ mode: "idb", opTimeoutMs: 80 }, env);
  await put(c, 0, 4);
  await c.flush();
  // Stall the next IDB transaction so clearAll() never completes
  const origOpen = env.indexedDB.open.bind(env.indexedDB);
  const req = origOpen("rastergeist-byte-cache", 1);
  await new Promise((r) => { req.onsuccess = r; });
  const dbInst = req.result;
  dbInst.transaction = () => ({
    oncomplete: null,
    onabort: null,
    abort() {},
    objectStore: () => ({
      get: () => ({}),
      getAll: () => ({}),
      put: () => ({}),
      clear: () => ({}),
      delete: () => ({}),
    }),
  });
  const t0 = performance.now();
  await assert.rejects(c.clear(), /byte cache timeout/);
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 500, `expected prompt timeout, took ${elapsed.toFixed(1)}ms`);
});

test("DecodePool.clearDiskCache propagates worker errors, lane drops, and timeouts", async (t) => {
  function makePool(onClear) {
    return new DecodePool({
      module: {},
      cap: 1,
      epoch: 1,
      spawn: () => {
        const port = {
          onmessage: null,
          onerror: null,
          onmessageerror: null,
          postMessage(msg) {
            if (msg.type === "hello") {
              queueMicrotask(() => port.onmessage?.({ data: { type: "ready", caps: {}, memBytes: 1024 } }));
            } else if (msg.type === "clearDiskCache") {
              onClear(port, msg);
            }
          },
          close() {},
          terminate() {},
        };
        return port;
      },
      activate: () => true,
      lost: () => {},
      consume: async () => {},
    });
  }

  // 1. Worker error reply rejects clearDiskCache()
  const errPool = makePool((port, msg) => {
    queueMicrotask(() => port.onmessage?.({ data: { type: "diskCacheCleared", seq: msg.seq, error: "IDB meta write failed" } }));
  });
  t.after(() => errPool.shrink());
  await errPool.prime(1, 1000);
  await assert.rejects(errPool.clearDiskCache(1000), /IDB meta write failed/);

  // 2. Lane dropped mid-clear rejects clearDiskCache()
  const dropPool = makePool((port) => {
    queueMicrotask(() => port.onerror?.());
  });
  t.after(() => dropPool.shrink());
  await dropPool.prime(1, 1000);
  await assert.rejects(dropPool.clearDiskCache(1000), /lost during disk cache clear/);

  // 3. Unresponsive lane rejects with timeout instead of resolving silently
  const hangPool = makePool(() => {});
  t.after(() => hangPool.shrink());
  await hangPool.prime(1, 1000);
  await assert.rejects(hangPool.clearDiskCache(25), /timed out/);
});

test("worker cache: 'off' (including duplicate bindings) produces zero L2 reads/writes in background speculative fetches", async (t) => {
  const env = environment();
  let idbOpenCount = 0;
  let idbTxCount = 0;
  const origOpen = env.indexedDB.open.bind(env.indexedDB);
  env.indexedDB.open = (...args) => {
    idbOpenCount++;
    const req = origOpen(...args);
    queueMicrotask(() => {
      if (req.result && !req.result._wrappedForCount) {
        req.result._wrappedForCount = true;
        const origTx = req.result.transaction.bind(req.result);
        req.result.transaction = (names, ...rest) => {
          idbTxCount++;
          return origTx(names, ...rest);
        };
      }
    });
    return req;
  };

  // Minimal fake WASM engine implementing the Abi wire protocol for init, render, and pumpBackground speculative fetch
  const mem = new WebAssembly.Memory({ initial: 16 });
  let allocPtr = 64;
  const sourcesByKey = new Map();
  const urlById = new Map();
  let nextSourceId = 1;
  let nextQid = 1;
  const pollQueue = [];
  const endedFetches = [];

  function writeEvent(outPtr, tag, payloadBytes) {
    const dv = new DataView(mem.buffer, outPtr);
    dv.setUint32(0, tag, true);
    dv.setUint32(4, payloadBytes.length, true);
    new Uint8Array(mem.buffer, outPtr + 8, payloadBytes.length).set(payloadBytes);
    return 8 + payloadBytes.length;
  }

  const fakeWasm = {
    memory: mem,
    rg_abi_version: () => 6,
    rg_source_capabilities: () => 1, // display profile: the worker verifies every capability mask
    rg_alloc: (n) => { const p = allocPtr; allocPtr = (allocPtr + n + 7) & ~7; return p; },
    rg_free: () => {},
    rg_engine_new: () => 1,
    rg_engine_free: () => {},
    rg_decode_epoch: () => 1,
    rg_planner_budget: () => 0,
    rg_set_external_jpeg: () => {},
    rg_fetch_validator: () => 0,
    rg_fetch_class: () => 1,
    rg_ingest_bytes: () => 0,
    rg_observe_decode_us: () => {},
    rg_decode_backlog: () => 0,
    rg_activate_decoder: () => 1,
    rg_command(_handle, inPtr, inLen, outPtr) {
      const dv = new DataView(mem.buffer, inPtr, inLen);
      const op = dv.getUint32(0, true);
      const dec = new TextDecoder();
      const enc = new TextEncoder();
      const readStr = (off) => {
        const len = dv.getUint32(off, true);
        return [dec.decode(new Uint8Array(mem.buffer, inPtr + off + 4, len)), off + 4 + len];
      };
      if (op === 12) { // limits -> EV.limits (19)
        const b = new Uint8Array(24);
        const bv = new DataView(b.buffer);
        [256, 256, 4096, 256, 256, 8].forEach((v, i) => bv.setUint32(i * 4, v, true));
        return writeEvent(outPtr, 19, b);
      }
      if (op === 9) { // resolveSource -> EV.source (16)
        const [url, o1] = readStr(4);
        const [rev] = readStr(o1);
        const key = `${url}\0${rev}`;
        let id = sourcesByKey.get(key);
        if (!id) { id = nextSourceId++; sourcesByKey.set(key, id); urlById.set(id, url); }
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, id, true);
        return writeEvent(outPtr, 16, b);
      }
      if (op === 10) { // resolveOrigin -> EV.origin (17)
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, 1, true);
        return writeEvent(outPtr, 17, b);
      }
      if (op === 11) { // sourceUrl -> EV.url (18)
        const id = dv.getUint32(4, true);
        const url = urlById.get(id);
        if (!url) return writeEvent(outPtr, 18, new Uint8Array(0));
        const u = enc.encode(url);
        const b = new Uint8Array(4 + u.length);
        new DataView(b.buffer).setUint32(0, u.length, true);
        b.set(u, 4);
        return writeEvent(outPtr, 18, b);
      }
      if (op === 16) { // submit -> EV.submitted (1)
        const qid = nextQid++;
        pollQueue.push({ code: 3, query: qid }); // immediately Done
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, qid, true);
        return writeEvent(outPtr, 1, b);
      }
      if (op === 34) { // fetchEnd
        const fetchId = dv.getBigUint64(4, true);
        endedFetches.push(fetchId);
        return 0;
      }
      if (op === 69) { // readCredit -> EV.readCredit (35)
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, 0xffffffff, true);
        return writeEvent(outPtr, 35, b);
      }
      if (op === 28) { // foregroundBytes -> EV.foregroundBytes (27)
        const b = new Uint8Array(8);
        new DataView(b.buffer).setBigUint64(0, 0n, true);
        return writeEvent(outPtr, 27, b);
      }
      if (op === 25) { // sketchSummary -> EV.sketchSummary (24) empty
        return writeEvent(outPtr, 24, new Uint8Array(0));
      }
      if (op === 26) { // sketchRebin -> EV.sketchRebin (25)
        const b = new Uint8Array(4);
        return writeEvent(outPtr, 25, b);
      }
      if (op === 22) return writeEvent(outPtr, 21, new Uint8Array(0)); // nativeStats -> EV.nativeStats (21)
      if (op === 23) return writeEvent(outPtr, 22, new Uint8Array(64)); // arena -> EV.arena (22)
      if (op === 41) return writeEvent(outPtr, 30, new Uint8Array(0)); // residentStats -> EV.residentStats (30)
      if (op === 49) return writeEvent(outPtr, 34, new Uint8Array(256)); // pagePoolStats -> EV.pagePoolStats (34)
      if (op === 62) return writeEvent(outPtr, 4, new Uint8Array(8)); // inspectSeries -> count=0
      if (op === 73) return writeEvent(outPtr, 37, new Uint8Array(256)); // prefetchStats -> EV.prefetchStats (37)
      return 0;
    },
    rg_poll(_handle, _now, _budget, outPtr) {
      const next = pollQueue.shift() ?? { code: 0, query: 0 };
      const dv = new DataView(mem.buffer, outPtr);
      dv.setInt32(0, next.code, true);
      dv.setUint32(4, next.query ?? 0, true);
      if (next.code === 1) { // POLL.fetch
        dv.setUint32(8, 32, true);
        dv.setUint32(12, 0, true);
        dv.setBigUint64(16, BigInt(next.fetchId), true);
        dv.setBigUint64(24, BigInt(next.offset), true);
        dv.setBigUint64(32, BigInt(next.len), true);
        dv.setUint32(40, next.source, true);
        dv.setUint32(44, next.speculative ? 1 : 0, true);
        return 48;
      }
      if (next.code === 3) { // POLL.done (84 bytes payload, n=0)
        dv.setUint32(8, 84, true);
        dv.setUint32(12, 0, true);
        new Uint8Array(mem.buffer, outPtr + 16, 84).fill(0);
        return 100;
      }
      dv.setUint32(8, 0, true);
      dv.setUint32(12, 0, true);
      return 16;
    },
  };

  const prevSelf = globalThis.self;
  const prevIDB = globalThis.indexedDB;
  const prevRange = globalThis.IDBKeyRange;
  const prevFetch = globalThis.fetch;
  const prevRAF = globalThis.requestAnimationFrame;
  const prevInstantiate = WebAssembly.instantiateStreaming;

  const events = [];
  const fetched = [];
  const scope = {
    location: { href: "https://app.example.test/worker.js", origin: "https://app.example.test" },
    postMessage: (m) => events.push(m),
  };
  globalThis.self = scope;
  globalThis.indexedDB = env.indexedDB;
  globalThis.IDBKeyRange = env.IDBKeyRange;
  globalThis.requestAnimationFrame = () => {};
  WebAssembly.instantiateStreaming = async () => ({ module: {}, instance: { exports: fakeWasm } });
  globalThis.fetch = async (url) => {
    const href = String(url);
    if (href.endsWith(".wasm")) return new Response(new Uint8Array(0), { status: 200 });
    fetched.push(href);
    const body = data(0, 4);
    return new Response(body, {
      status: 206,
      headers: {
        ETag: '"spec-v1"',
        "Content-Range": "bytes 0-3/100",
        "Content-Length": "4",
      },
    });
  };
  t.after(() => {
    globalThis.self = prevSelf;
    globalThis.indexedDB = prevIDB;
    globalThis.IDBKeyRange = prevRange;
    globalThis.fetch = prevFetch;
    globalThis.requestAnimationFrame = prevRAF;
    WebAssembly.instantiateStreaming = prevInstantiate;
    if (ownImageData) delete globalThis.ImageData;
  });
  // The 2D present path needs the ImageData constructor (Node has none).
  const ownImageData = typeof globalThis.ImageData !== "function";
  if (ownImageData) globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };

  const workerUrl = new URL("../host/worker.js", import.meta.url);
  await import(`${workerUrl}?cache-optout=${Math.random()}`);
  const send = (msg) => scope.onmessage({ data: msg });

  // Init worker in 2D patches mode with diskCache: "idb"
  await send({
    type: "init",
    canvas: {
      width: 4,
      height: 4,
      getContext: (kind) => (kind === "2d" ? {
        fillRect() {},
        clearRect() {},
        drawImage() {},
        putImageData() {},
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
      } : null),
      addEventListener() {},
    },
    diskCache: "idb",
    diskCacheBytes: 64 << 20,
  });
  assert.ok(events.some((e) => e.type === "ready"), `expected ready, got: ${JSON.stringify(events)}`);

  // Render with duplicate bindings to the same physical source where binding 0 sets cache: "off"
  // and binding 1 leaves cache unspecified (conservative combination must keep source opted out).
  await send({
    type: "viewport3857",
    sources: ["https://tiles.example.test/optout.tif", "https://tiles.example.test/optout.tif"],
    inputs: [
      { url: "https://tiles.example.test/optout.tif", band: 0, cache: "off" },
      { url: "https://tiles.example.test/optout.tif", band: 1 },
    ],
    irBytes: new Uint8Array([0]),
    bounds: [0, 0, 4, 4],
    width: 4,
    height: 4,
    arenaBytes: 1 << 20,
    bandRows: 4,
    vmin: 0,
    vmax: 1,
    rampKind: 0,
    slowMo: "off",
    sliceMs: 5000,
  });
  assert.ok(events.some((e) => e.type === "done"), `expected done, got: ${JSON.stringify(events)}`);

  const optOutId = sourcesByKey.get("https://tiles.example.test/optout.tif\0null");
  assert.ok(optOutId > 0);

  // Cache-only inspectSeries({ fetch: false }) on the same URL with cache unspecified must NOT
  // overwrite sourceMeta.cacheOff for the active render or subsequent background speculative fetches.
  await send({
    type: "inspectSeries",
    seq: 55,
    x: 1,
    y: 1,
    level: 0,
    fetch: false,
    scenes: [{ url: "https://tiles.example.test/optout.tif" }],
    irBytes: new Uint8Array([0]),
  });
  assert.ok(events.some((e) => e.type === "inspectedSeries" && e.seq === 55),
    `expected inspectedSeries, got: ${JSON.stringify(events)}`);

  // Enqueue a speculative background fetch for the opted-out source and trigger pumpBackground()
  idbTxCount = 0;
  pollQueue.push({ code: 1, fetchId: 101n, source: optOutId, offset: 0n, len: 4n, speculative: true });
  await send({ type: "prefetchPolicy", enabled: true });

  // Wait for the background speculative fetch to complete
  for (let i = 0; i < 50 && !endedFetches.includes(101n); i++) {
    await new Promise((r) => setTimeout(r, 10));
  }
  assert.ok(endedFetches.includes(101n), "speculative fetch should have completed");
  assert.equal(fetched.length, 1);
  assert.equal(idbOpenCount, 0, "opted-out source must never even open L2 IDB during background speculative fetch");
  assert.equal(idbTxCount, 0, "opted-out source must perform zero L2 IDB reads/writes during background speculative fetch");

  // Control: render a cache-enabled source, trigger background speculative fetch, and verify L2 IS used
  await send({
    type: "viewport3857",
    sources: ["https://tiles.example.test/cached.tif"],
    inputs: [{ url: "https://tiles.example.test/cached.tif", band: 0 }],
    irBytes: new Uint8Array([0]),
    bounds: [0, 0, 4, 4],
    width: 4,
    height: 4,
    arenaBytes: 1 << 20,
    bandRows: 4,
    vmin: 0,
    vmax: 1,
    rampKind: 0,
    slowMo: "off",
    sliceMs: 5000,
  });
  const cachedId = sourcesByKey.get("https://tiles.example.test/cached.tif\0null");
  pollQueue.push({ code: 1, fetchId: 102n, source: cachedId, offset: 0n, len: 4n, speculative: true });
  await send({ type: "prefetchPolicy", enabled: true });
  for (let i = 0; i < 50 && !endedFetches.includes(102n); i++) {
    await new Promise((r) => setTimeout(r, 10));
  }
  assert.ok(endedFetches.includes(102n));
  assert.ok(idbTxCount > 0, "control cache-enabled source should consult L2 during background speculative fetch");

  // Also verify worker clearDiskCache propagates IDB meta failure back as an error message
  env.faults.fullStore = "meta";
  await send({ type: "clearDiskCache", seq: 77 });
  const clearReply = events.find((e) => e.type === "diskCacheCleared" && e.seq === 77);
  assert.ok(clearReply?.error, "worker must report error on diskCacheCleared when persistent clear fails");
  env.faults.fullStore = null;
});

test("stalled storage.estimate() in capacity() does not hang flush() or clear()", async () => {
  const env = environment();
  // storage.estimate() never resolves.
  env.navigator.storage.estimate = () => new Promise(() => {});
  const c = createByteCache({ mode: "idb", opTimeoutMs: 15 }, env);
  await put(c, 0, 4);
  const t0 = performance.now();
  // flush() calls seal() -> capacity() -> storage.estimate(), which must time out and fall back to maxBytes.
  await c.flush();
  await c.clear();
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 500, `stalled storage.estimate() must not hang flush()/clear(), took ${elapsed.toFixed(1)}ms`);
  assert.deepEqual(env.rows("spans"), []);
});

test("clear() rejects within opTimeoutMs when queued behind a stalled flush on tail", async () => {
  const env = environment();
  const c = createByteCache({ mode: "idb", opTimeoutMs: 15 }, env);
  await put(c, 0, 4);
  // Stall db.reserveSegment indirectly by hanging the next IDB transaction during seal().
  await c.flush();
  await put(c, 4, 8);
  const origOpen = env.indexedDB.open.bind(env.indexedDB);
  const req = origOpen("rastergeist-byte-cache", 1);
  await new Promise((r) => { req.onsuccess = r; });
  const dbInst = req.result;
  const origTx = dbInst.transaction.bind(dbInst);
  let releaseHang;
  dbInst.transaction = (...args) => {
    const tx = origTx(...args);
    // Stall the first transaction (during flush/seal) forever until released.
    if (!releaseHang) {
      return {
        oncomplete: null,
        onabort: null,
        abort() {},
        objectStore: () => ({
          get: () => ({}),
          getAll: () => ({}),
          put: () => ({}),
          clear: () => ({}),
          delete: () => ({}),
        }),
      };
    }
    return tx;
  };
  releaseHang = false;
  const stalledFlush = c.flush();
  const t0 = performance.now();
  await assert.rejects(c.clear(), /byte cache timeout/);
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 500, `clear() behind stalled tail must time out promptly, took ${elapsed.toFixed(1)}ms`);
  await stalledFlush;
});

test("stalled reserveSegment in seal() times out and frees tail for subsequent flush()", async () => {
  const env = environment();
  const c = createByteCache({ mode: "idb", opTimeoutMs: 15 }, env);
  await put(c, 0, 4);
  await c.flush();

  // Stall the next IDB transaction during seal()'s reserveSegment().
  const origOpen = env.indexedDB.open.bind(env.indexedDB);
  const req = origOpen("rastergeist-byte-cache", 1);
  await new Promise((r) => { req.onsuccess = r; });
  const dbInst = req.result;
  const origTx = dbInst.transaction.bind(dbInst);
  let stall = false;
  dbInst.transaction = (...args) => {
    if (stall) {
      return {
        oncomplete: null,
        onabort: null,
        abort() {},
        objectStore: () => ({
          get: () => ({}),
          getAll: () => ({}),
          put: () => ({}),
          clear: () => ({}),
          delete: () => ({}),
        }),
      };
    }
    return origTx(...args);
  };

  await put(c, 4, 8);
  stall = true;
  const t0 = performance.now();
  await c.flush();
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 500, `stalled seal() must time out promptly, took ${elapsed.toFixed(1)}ms`);
  assert.ok(c.stats().l2WriteDrops >= 1, "timed-out seal() must record dropped write");

  // Un-stall IDB: a subsequent put + flush() must resolve cleanly because tail was freed!
  stall = false;
  await put(c, 8, 12);
  await c.flush();
  await hit(c, 8, 12, "exact");
});

// ---- Sweep #5: explicit init FSM and publish/cancel OPFS safety ---------------------------------

async function initSettled(cache) {
  for (let i = 0; i < 500 && cache.initState().state === "opening"; i++) await new Promise(r => setTimeout(r, 1));
  return cache.initState();
}

test("init FSM: an open timeout fails with bounded backoff, is not retried early, and recovers", async () => {
  const env = environment();
  const realOpen = env.indexedDB.open.bind(env.indexedDB);
  let opens = 0, stall = true;
  // A cold profile: the open request never answers within the timeout.
  env.indexedDB.open = (...args) => { opens++; return stall ? {} : realOpen(...args); };
  let clock = 1000;
  const c = createByteCache({ opTimeoutMs: 20, initRetryMs: 100, initRetryMaxMs: 250, now: () => clock }, env);
  assert.deepEqual(c.initState(), { state: "uninit", failures: 0, retryAt: 0 });

  // Concurrent callers share one open attempt.
  const pending = Promise.all([c.lookup(range(0, 4)), c.begin(input(0, 4))]);
  assert.equal(c.initState().state, "opening");
  assert.deepEqual(await pending, [null, null]);
  assert.deepEqual(await initSettled(c), { state: "failed", failures: 1, retryAt: 1100 });
  assert.equal(opens, 1);
  assert.equal(c.stats().backend, "off");

  // Inside the backoff window nothing reopens, however often the cache is asked.
  clock = 1099;
  for (let i = 0; i < 3; i++) assert.equal(await c.lookup(range(0, 4)), null);
  assert.equal(opens, 1);

  // Each further failure doubles the delay up to initRetryMaxMs.
  for (const [at, failures, retryAt] of [[1100, 2, 1300], [1300, 3, 1550], [1550, 4, 1800]]) {
    clock = at;
    assert.equal(await c.lookup(range(0, 4)), null);
    assert.deepEqual(await initSettled(c), { state: "failed", failures, retryAt });
  }
  assert.equal(opens, 4);

  // The profile warms up: no attempt before retryAt, then one open reaches Ready for good.
  stall = false;
  clock = 1799;
  assert.equal(await c.begin(input(0, 4)), null);
  assert.equal(opens, 4);
  clock = 1800;
  await put(c, 0, 4);
  await c.flush();
  assert.deepEqual(c.initState(), { state: "ready", failures: 0, retryAt: 0 });
  assert.equal(opens, 5);
  assert.equal(c.stats().backend, "opfs");
  await hit(c, 0, 4, "exact");
  assert.equal(opens, 5, "Ready is not reopened");
});

test("init FSM: a stalled startup sweep fails the open, closes its connection and the retry succeeds", async () => {
  const env = environment();
  await openByteCacheDB(env); // create the schema before stalling its transactions
  const req = env.indexedDB.open("rastergeist-byte-cache", 1);
  await new Promise(r => { req.onsuccess = r; });
  const dbInst = req.result;
  const origTx = dbInst.transaction.bind(dbInst);
  let stall = true, closed = 0;
  dbInst.close = () => { closed++; };
  dbInst.transaction = (...args) => stall
    ? { abort() {}, objectStore: () => ({ get: () => ({}), getAll: () => ({}), put: () => ({}), index: () => ({ getAll: () => ({}) }) }) }
    : origTx(...args);
  let clock = 0;
  const c = createByteCache({ opTimeoutMs: 20, initRetryMs: 50, now: () => clock }, env);
  assert.equal(await c.lookup(range(0, 4)), null);
  assert.equal((await initSettled(c)).state, "failed");
  assert.equal(closed, 1, "the failed attempt's connection is closed");
  stall = false;
  clock = 50;
  await put(c, 0, 4);
  await c.flush();
  assert.equal(c.initState().state, "ready");
  await hit(c, 0, 4, "exact");
});

test("cancelReservation reports the observed segment state", async () => {
  const env = environment(), db = await openByteCacheDB(env);
  assert.equal(await db.cancelReservation("nope", "t"), "missing");
  const a = await db.reserveSegment("a", 4, 1000, 100);
  assert.equal(await db.cancelReservation("a", "wrong"), "reserved");
  assert.equal((await db.getBudget()).reservedBytes, 4, "a foreign token cancels nothing");
  assert.equal(await db.cancelReservation("a", a.token), "cancelled");
  assert.equal((await db.getBudget()).reservedBytes, 0);
  assert.equal(await db.cancelReservation("a", a.token), "retiring");
  await db.finishRemoval("a");
  assert.equal(await db.cancelReservation("a", a.token), "missing");
  const b = await db.reserveSegment("b", 4, 1000, 100);
  assert.equal(await db.publishSegment("b", b.token, [], "opfs"), true);
  assert.equal(await db.cancelReservation("b", b.token), "published");
  const budget = await db.getBudget();
  assert.deepEqual([budget.committedBytes, budget.reservedBytes], [4, 0], "a published segment keeps its bytes");
  assert.equal(env.rows("segments")[0].state, "published");
});

const segmentsRemoved = env => env.removed.filter(id => !id.startsWith("probe-"));

// Delay the commit notification of the chosen all-store write transactions (1-based, counted
// from now) past opTimeoutMs: the data commits, the caller's promise times out first.
async function delayWrites(env, which, ms) {
  const req = env.indexedDB.open("rastergeist-byte-cache", 1);
  await new Promise(r => { req.onsuccess = r; });
  const dbInst = req.result, origTx = dbInst.transaction.bind(dbInst);
  let writes = 0;
  const late = [];
  dbInst.transaction = (names, ...rest) => {
    const tx = origTx(names, ...rest);
    if (names.length === 5 && which.includes(++writes)) {
      let complete;
      Object.defineProperty(tx, "oncomplete", {
        set(fn) { complete = fn; },
        get: () => () => late.push(new Promise(r => setTimeout(() => { complete?.(); r(); }, ms))),
      });
    }
    return tx;
  };
  return { settle: () => Promise.all(late), restore() { dbInst.transaction = origTx; } };
}

for (const backend of ["opfs", "idb"]) {
  test(`publish timeout after the IDB commit keeps the published ${backend} segment and its file`, async () => {
    const env = environment(), c = createByteCache({ opTimeoutMs: 25, mode: backend === "idb" ? "idb" : "auto" }, env);
    await put(c, 0, 4);
    // Write 1 reserves, write 2 publishes (commits, reported late), write 3 cancels.
    const delayed = await delayWrites(env, [2], 80);
    await c.flush();
    const [segment] = env.rows("segments");
    assert.equal(segment.state, "published");
    assert.deepEqual(segmentsRemoved(env), [], "no file is deleted underneath a published segment");
    if (backend === "opfs") assert.ok(env.files.has(segment.segmentId));
    else assert.equal(env.rows("blobs").length, 1);
    assert.equal(env.rows("spans").length, 1);
    assert.equal(c.stats().l2WriteDrops, 0, "the write landed: it is not a drop");
    assert.equal(c.stats().l2SegmentsRemoved, 0);
    const meta = env.rows("meta")[0];
    assert.deepEqual([meta.committedBytes, meta.reservedBytes], [4, 0]);
    await delayed.settle();
    delayed.restore();
    assert.equal((await hit(c, 0, 4, "exact")).backend, backend);
    assert.equal(c.stats().l2Corruptions, 0);
  });
}

test("publish and cancel both timing out leaves the OPFS file alone (unknown outcome)", async () => {
  const env = environment(), c = createByteCache({ opTimeoutMs: 25 }, env);
  await put(c, 0, 4);
  const delayed = await delayWrites(env, [2, 3], 80);
  await c.flush();
  assert.deepEqual(segmentsRemoved(env), []);
  assert.equal(env.files.size, 1);
  assert.equal(c.stats().l2WriteDrops, 1, "an unconfirmed write is reported as dropped");
  await delayed.settle();
  delayed.restore();
  await hit(c, 0, 4, "exact");
});

test("a publish the IDB refused still cancels the reservation and deletes its OPFS file", async () => {
  const env = environment(), c = createByteCache({}, env), db = await openByteCacheDB(env);
  await put(c, 0, 4);
  // Refuse the publish only: the reservation passes, then the object's version moves on.
  const original = env.navigator.storage.getDirectory;
  let bumped = false;
  env.navigator.storage.getDirectory = async () => {
    const root = await original();
    return { async getDirectoryHandle(name, options) {
      const dir = await root.getDirectoryHandle(name, options);
      return { ...dir, async getFileHandle(id, opts) {
        if (opts?.create && !id.startsWith("probe-") && !bumped) {
          bumped = true;
          const [{ objectKey }] = env.rows("objects");
          await db.recordObjectVersion(objectKey, { validator: '"moved"', strong: true, versionKey: 'etag:"moved"', completeLength: 1000n, freshUntil: 0 });
        }
        return dir.getFileHandle(id, opts);
      } };
    } };
  };
  const writer = createByteCache({}, env);
  await put(writer, 4, 8);
  await writer.flush();
  assert.equal(bumped, true);
  assert.equal(writer.stats().l2WriteDrops, 1);
  assert.equal(env.files.size, 0, "the cancelled reservation's file is removed");
  assert.equal(segmentsRemoved(env).length, 1);
  assert.deepEqual(env.rows("segments"), []);
  assert.equal(env.rows("meta")[0].reservedBytes, 0);
});

test("timed-out OPFS write removes its file once the delayed write finishes instead of orphaning it", async () => {
  const env = environment();
  const original = env.navigator.storage.getDirectory;
  let releaseWrite, writeStarted;
  const startedP = new Promise(r => { writeStarted = r; });
  env.navigator.storage.getDirectory = async () => {
    const root = await original();
    return {
      async getDirectoryHandle(name, options) {
        const dir = await root.getDirectoryHandle(name, options);
        return {
          ...dir,
          async getFileHandle(id, opts) {
            if (opts?.create && !id.startsWith("probe-")) {
              writeStarted(id);
              await new Promise(r => { releaseWrite = r; });
            }
            return dir.getFileHandle(id, opts);
          },
        };
      },
    };
  };
  const c = createByteCache({ opTimeoutMs: 25 }, env);
  await put(c, 0, 4);
  await c.flush();
  const segId = await startedP;
  assert.equal(c.stats().l2WriteDrops, 1);
  assert.equal(env.files.size, 0, "delayed write has not created the file yet");
  assert.equal(env.rows("meta")[0].reservedBytes, 0, "reservation was cancelled");

  // Now let the delayed OPFS write finish creating the file: it must be deleted immediately.
  releaseWrite();
  for (let i = 0; i < 100 && (env.files.has(segId) || env.rows("segments").length > 0); i++) {
    await new Promise(r => setTimeout(r, 5));
  }
  assert.equal(env.files.has(segId), false, "delayed write must not leave an orphaned OPFS file");
  assert.equal(env.files.size, 0);
  assert.deepEqual(env.rows("segments"), []);
  assert.ok(segmentsRemoved(env).includes(segId));
});

test("init FSM: onversionchange and onclose reset ready -> uninit and reopen cleanly on next access", async () => {
  const env = environment();
  const origOpen = env.indexedDB.open.bind(env.indexedDB);
  const conns = [];
  env.indexedDB.open = (...args) => {
    const inner = origOpen(...args);
    const req = {};
    inner.onupgradeneeded = () => {
      req.result = inner.result;
      req.onupgradeneeded?.();
    };
    inner.onsuccess = () => {
      const base = inner.result;
      let closed = false;
      const conn = {
        onversionchange: null,
        onclose: null,
        close() { closed = true; },
        transaction(...txArgs) {
          if (closed) throw new DOMException("connection closing", "InvalidStateError");
          return base.transaction(...txArgs);
        },
        get closed() { return closed; },
      };
      conns.push(conn);
      req.result = conn;
      req.onsuccess?.();
    };
    inner.onerror = () => { req.error = inner.error; req.onerror?.(); };
    return req;
  };

  const c = createByteCache({}, env);
  await put(c, 0, 4);
  await c.flush();
  assert.equal(c.initState().state, "ready");
  assert.equal(conns.length, 1);

  // 1. onversionchange closes connection #1 and resets init FSM back to uninit.
  conns[0].onversionchange?.();
  assert.equal(conns[0].closed, true);
  assert.deepEqual(c.initState(), { state: "uninit", failures: 0, retryAt: 0 });
  assert.equal(c.stats().backend, "off");

  // Next access reopens a fresh connection and serves persisted data.
  await hit(c, 0, 4, "exact");
  assert.equal(c.initState().state, "ready");
  assert.equal(conns.length, 2);

  // 2. Unexpected onclose also resets init FSM back to uninit and reopens cleanly.
  conns[1].close();
  conns[1].onclose?.();
  assert.deepEqual(c.initState(), { state: "uninit", failures: 0, retryAt: 0 });
  await put(c, 4, 8);
  await c.flush();
  assert.equal(c.initState().state, "ready");
  assert.equal(conns.length, 3);
  await hit(c, 4, 8, "exact");
});

test("unvalidated header freshness: imagery ranges never resurrect no-cache, no-store expires prior v1, and Age subtracts from max-age", async () => {
  // 1. no-cache header (start=0) + subsequent imagery range (start=2) must NOT resurrect freshness.
  {
    const env = environment();
    let clock = 100_000;
    const c = createByteCache({ mode: "idb", now: () => clock }, env);
    await put(c, 0, 2, '"v1"', {
      headers: new Headers({ ETag: '"v1"', "Cache-Control": "no-cache" }),
      responseHeaders: { validator: '"v1"', completeLength: 1000n },
    });
    await c.flush();
    assert.equal(await c.lookup({ url, start: 0n, end: 2n, validator: null, allowUnvalidated: true }), null);

    // Imagery range (start=2) with no Cache-Control must NOT resurrect header freshness!
    await put(c, 2, 4, '"v1"', {
      headers: new Headers({ ETag: '"v1"' }),
      responseHeaders: { validator: '"v1"', completeLength: 1000n },
    });
    await c.flush();
    assert.equal(
      await c.lookup({ url, start: 0n, end: 2n, validator: null, allowUnvalidated: true }),
      null,
      "imagery range write must not resurrect no-cache header freshness",
    );
  }

  // 2. Fresh v1 header + subsequent no-store v2 response expires v1 so unvalidated lookup misses.
  {
    const env = environment();
    let clock = 100_000;
    const c = createByteCache({ mode: "idb", now: () => clock }, env);
    await put(c, 0, 4, '"v1"', {
      headers: new Headers({ ETag: '"v1"', "Cache-Control": "public, max-age=3600" }),
      responseHeaders: { validator: '"v1"', completeLength: 1000n },
    });
    await c.flush();
    const h1 = await c.lookup({ url, start: 0n, end: 4n, validator: null, allowUnvalidated: true });
    assert.equal(h1?.headers?.validator, '"v1"');

    // v2 arrives with Cache-Control: no-store -> begin returns null AND expires v1.
    const w = await c.begin({
      ...input(0, 4, '"v2"'),
      headers: new Headers({ ETag: '"v2"', "Cache-Control": "no-store" }),
      responseHeaders: { validator: '"v2"', completeLength: 1000n },
    });
    assert.equal(w, null);
    assert.equal(
      await c.lookup({ url, start: 0n, end: 4n, validator: null, allowUnvalidated: true }),
      null,
      "no-store v2 must expire previously fresh v1 header",
    );
  }

  // 3. Age header subtracts from max-age; max-age=60 + Age:60 and quoted max-age="0" are immediately stale.
  {
    const env = environment();
    let clock = 100_000;
    const c = createByteCache({ mode: "idb", now: () => clock }, env);

    await put(c, 0, 4, '"v1"', {
      headers: new Headers({ ETag: '"v1"', "Cache-Control": 'max-age="0"' }),
      responseHeaders: { validator: '"v1"', completeLength: 1000n },
    });
    await c.flush();
    assert.equal(
      await c.lookup({ url, start: 0n, end: 4n, validator: null, allowUnvalidated: true }),
      null,
      'quoted max-age="0" must not be fresh',
    );

    await put(c, 0, 4, '"v2"', {
      headers: new Headers({ ETag: '"v2"', "Cache-Control": "public, max-age=60", Age: "60" }),
      responseHeaders: { validator: '"v2"', completeLength: 1000n },
    });
    await c.flush();
    assert.equal(
      await c.lookup({ url, start: 0n, end: 4n, validator: null, allowUnvalidated: true }),
      null,
      "max-age=60 with Age: 60 must not be fresh",
    );

    await put(c, 0, 4, '"v3"', {
      headers: new Headers({ ETag: '"v3"', "Cache-Control": "public, max-age=60", Age: "20" }),
      responseHeaders: { validator: '"v3"', completeLength: 1000n },
    });
    await c.flush();
    clock += 39_000;
    const fresh = await c.lookup({ url, start: 0n, end: 4n, validator: null, allowUnvalidated: true });
    assert.equal(fresh?.headers?.validator, '"v3"', "max-age=60 with Age: 20 should be fresh at +39s");
    clock += 2_000;
    assert.equal(
      await c.lookup({ url, start: 0n, end: 4n, validator: null, allowUnvalidated: true }),
      null,
      "max-age=60 with Age: 20 must expire at +41s",
    );
  }
});

// ---------------------------------------------------------------------------------------------
// Access scopes (#264): protected defaults and opt-in partitions, under OPFS and IDB separately
// ---------------------------------------------------------------------------------------------

function instrumented(env) {
  const counts = { opens: 0, dirs: 0 };
  const open = env.indexedDB.open.bind(env.indexedDB);
  env.indexedDB = { open(...args) { counts.opens++; return open(...args); } };
  const getDirectory = env.navigator.storage.getDirectory;
  env.navigator.storage.getDirectory = async () => { counts.dirs++; return getDirectory(); };
  return counts;
}
const scopeOf = (scopeId, partition = null, logical = url) =>
  ({ access: "protected", scopeId, routeId: "tenant", logicalUrl: logical, partition });
const other = (a, b) => Uint8Array.from({ length: b - a }, (_, i) => 255 - ((i + a) & 255));
async function putBytes(cache, q, bytes) {
  const writer = await cache.begin(q);
  assert.ok(writer, "a live partitioned response is admitted");
  writer.append(bytes);
  await writer.commit();
}

for (const mode of ["opfs", "idb"]) {
  test(`protected default under ${mode}: zero L2 reads and writes, header included, even with a validator`, async () => {
    const env = environment();
    const counts = instrumented(env);
    const c = createByteCache({ mode: mode === "opfs" ? "auto" : "idb" }, env);
    const scope = scopeOf("account-a");
    for (const start of [0, 10]) {
      const q = { ...input(start, start + 20), scope };
      assert.equal(await c.begin(q), null);
      assert.equal(await c.begin({ ...q, responseHeaders: new Headers({ "Cache-Control": "no-store" }) }), null);
      assert.equal(await c.lookup({ ...range(start, start + 20), scope }), null);
      assert.equal(await c.lookup({ ...range(start, start + 20, null), validator: undefined, allowUnvalidated: true, scope }), null);
      await c.expire({ url, scope });
    }
    assert.equal(c.pin({ scope, validator: tag, completeLength: 1000n }), false);
    await c.flush();
    assert.deepEqual(counts, { opens: 0, dirs: 0 }, "neither IndexedDB nor OPFS is touched");
    assert.equal(env.files.size, 0);
    assert.equal(env.reads.length, 0);
    assert.equal(c.stats().backend, "off");
  });

  test(`cachePartition under ${mode}: live pin required, partitions isolated, vetoes respected`, async () => {
    const env = environment();
    const counts = instrumented(env);
    const c = createByteCache({ mode: mode === "opfs" ? "auto" : "idb" }, env);
    const a = scopeOf("session-a", "acct-a"), b = scopeOf("session-b", "acct-b");
    // No live pin: a read never opens storage (and an unvalidated offset-0 read never bootstraps).
    assert.equal(await c.lookup({ ...range(0, 40), scope: a }), null);
    assert.equal(await c.lookup({ ...range(0, 40, null), validator: undefined, allowUnvalidated: true, scope: a }), null);
    assert.deepEqual(counts, { opens: 0, dirs: 0 });
    // Weak or Last-Modified validators and an unknown length cannot pin or write.
    assert.equal(await c.begin({ ...input(0, 40, lm), scope: a }), null);
    assert.equal(await c.begin({ ...input(0, 40, 'W/"weak"'), scope: a }), null);
    assert.equal(await c.begin({ ...range(0, 40), headers: { validator: tag }, scope: a }), null);
    // Every existing veto still holds for partitioned writes.
    for (const extra of [{ responseHeaders: new Headers({ "Cache-Control": "private" }) },
      { responseHeaders: new Headers({ "Cache-Control": "no-store" }) },
      { responseHeaders: new Headers({ Vary: "Cookie" }) }, { responseHeaders: new Headers({ Vary: "*" }) },
      { url: "https://user:pass@example.org/a.tif" }, { url: url + "?x-amz-request-payer=requester" },
      { noStore: true }, { bypass: true }, { coldReload: true }])
      assert.equal(await c.begin({ ...input(0, 40), scope: a, ...extra }), null, json(extra));
    // Account A writes over a live response: the write pins it and A reads its bytes back.
    await putBytes(c, { ...input(0, 40), scope: a }, data(0, 40));
    // Account B: same URL, ETag and length, different bytes. Without its own pin it sees nothing.
    assert.equal(await c.lookup({ ...range(0, 40), scope: b }), null);
    await putBytes(c, { ...input(0, 40), scope: b }, other(0, 40));
    await c.flush();
    assert.deepEqual((await c.lookup({ ...range(0, 40), scope: a })).bytes, data(0, 40));
    assert.deepEqual((await c.lookup({ ...range(0, 40), scope: b })).bytes, other(0, 40));
    // A public read of the same URL never sees partitioned bytes.
    assert.equal(await c.lookup(range(0, 40)), null);
    // A new session of account A needs its own live pin, matching ETag and length.
    const a2 = scopeOf("session-a2", "acct-a");
    assert.equal(await c.lookup({ ...range(0, 40), scope: a2 }), null);
    assert.equal(c.pin({ scope: a2, validator: tag, completeLength: 999n }), true);
    assert.equal(await c.lookup({ ...range(0, 40), scope: a2 }), null, "length mismatch");
    assert.equal(c.pin({ scope: a2, validator: '"v2"', completeLength: 1000n }), true);
    assert.equal(await c.lookup({ ...range(0, 40), scope: a2 }), null, "pin ETag must equal the request validator");
    assert.equal(c.pin({ scope: a2, validator: tag, completeLength: 1000n }), true);
    assert.deepEqual((await c.lookup({ ...range(0, 40), scope: a2 })).bytes, data(0, 40));
    // A pin carried from the planner (same worker tree) is honoured by a decoder's cache.
    const decoder = createByteCache({ mode: mode === "opfs" ? "auto" : "idb" }, env);
    assert.equal(await decoder.lookup({ ...range(0, 40), scope: a2 }), null);
    assert.deepEqual((await decoder.lookup({ ...range(0, 40),
      scope: { ...a2, pin: { etag: tag, completeLength: 1000n } } })).bytes, data(0, 40));
    // Closing a scope drops its pins and refuses its later reads and writes.
    c.closeScope("session-a2");
    assert.equal(await c.lookup({ ...range(0, 40), scope: a2 }), null);
    assert.equal(await c.begin({ ...input(0, 40), scope: a2 }), null);
    if (mode === "opfs") assert.ok(env.files.size > 0 && [...env.files.keys()].every(id => !id.includes("acct") && !id.includes("example")));
    else assert.equal(c.stats().backend, "idb");
  });

  test(`closing a scope during an in-progress flush under ${mode} never publishes its sealed batch`, async () => {
    const env = environment();
    const c = createByteCache({ mode: mode === "opfs" ? "auto" : "idb" }, env);
    const a = scopeOf("session-a", "acct-a");
    await putBytes(c, { ...input(0, 40), scope: a }, data(0, 40));
    let release;
    env.navigator.storage.estimate = () => new Promise((resolve) => { release = () => resolve({ quota: 1 << 30, usage: 0 }); });
    const drops = c.stats().l2WriteDrops;
    const flushing = c.flush();
    for (let i = 0; i < 50 && !release; i++) await new Promise((r) => setTimeout(r, 1));
    assert.ok(release, "flush() is waiting on storage.estimate()");
    c.closeScope("session-a");
    release();
    await flushing;
    assert.equal(c.stats().l2WriteDrops, drops + 1, "the closed scope's sealed record is dropped");
    assert.equal(env.files.size, 0, "no segment file is written");
    const a2 = scopeOf("session-a2", "acct-a");
    assert.equal(c.pin({ scope: a2, validator: tag, completeLength: 1000n }), true);
    assert.equal(await c.lookup({ ...range(0, 40), scope: a2 }), null, "nothing was published");
  });
}

test("managed signature rotation keeps a partitioned key; a new versionId separates it", async () => {
  const { logicalUrl } = await import("../host/redact.js");
  const env = environment(), c = createByteCache({}, env);
  const wire = (sig, version) => `${url}?X-Amz-Signature=${sig}&X-Amz-Date=2026${sig}&versionId=${version}`;
  const scopeFor = wireUrl => scopeOf("session", "acct", logicalUrl(wireUrl));
  assert.equal(logicalUrl(wire("one", 1)), logicalUrl(wire("two", 1)));
  assert.notEqual(logicalUrl(wire("one", 1)), logicalUrl(wire("one", 2)));
  await putBytes(c, { ...input(0, 20), url: wire("one", 1), scope: scopeFor(wire("one", 1)) }, data(0, 20));
  await c.flush();
  const rotated = await c.lookup({ ...range(0, 20), url: wire("two", 1), scope: scopeFor(wire("two", 1)) });
  assert.deepEqual(rotated.bytes, data(0, 20), "a rotated signature reads the same warm block");
  const v2 = scopeFor(wire("one", 2));
  assert.equal(c.pin({ scope: v2, validator: tag, completeLength: 1000n }), true);
  assert.equal(await c.lookup({ ...range(0, 20), url: wire("one", 2), scope: v2 }), null, "another version is another object");
  // Unrouted signed inputs keep the public veto.
  assert.equal(await c.begin({ ...input(0, 20), url: wire("one", 1) }), null);
});

const json = value => JSON.stringify(value, (_, v) => typeof v === "bigint" ? String(v) : v instanceof Headers ? [...v] : v);

// ---- Storage fallback and diagnostics (#268) ----

// Wrap every OPFS file handle so a test can deny one writer kind independently.
function denyWriters(env) {
  const getDirectory = env.navigator.storage.getDirectory;
  const deny = { createWritable: null, createSyncAccessHandle: null };
  env.navigator.storage.getDirectory = async () => {
    const root = await getDirectory();
    return {
      async getDirectoryHandle(name, o) {
        const dir = await root.getDirectoryHandle(name, o);
        return Object.assign(Object.create(dir), {
          async getFileHandle(id, opts) {
            const handle = await dir.getFileHandle(id, opts);
            for (const method of Object.keys(deny)) {
              const real = handle[method];
              handle[method] = async (...args) => {
                if (deny[method]) throw deny[method];
                return real.apply(handle, args);
              };
            }
            return handle;
          },
        });
      },
    };
  };
  return deny;
}

test("diagnostics name the planner createWritable and decoder createSyncAccessHandle writers", async () => {
  const env = environment();
  const planner = createByteCache({ writerMode: "async" }, env);
  const decoder = createByteCache({ writerMode: "sync" }, env);
  assert.equal(planner.diagnostics().writer, null);
  assert.equal(planner.diagnostics().init, "uninit");
  await put(planner, 0, 4);
  await put(decoder, 4, 8);
  await planner.flush();
  await decoder.flush();
  await hit(planner, 4, 8, "exact");
  await hit(decoder, 0, 4, "exact");
  const p = planner.diagnostics(), d = decoder.diagnostics();
  assert.deepEqual([p.backend, p.writer, p.writerMode, p.fallbackReason, p.init], ["opfs", "createWritable", "async", null, "ready"]);
  assert.deepEqual([d.backend, d.writer, d.writerMode, d.fallbackReason], ["opfs", "createSyncAccessHandle", "sync", null]);
  assert.equal(p.l2Hits, 1);
  assert.equal(p.l2WriteDrops, 0);
  assert.equal(p.estimate, "missing", "the mock storage has no estimate()");
  assert.equal(createByteCache({ mode: "off" }, env).diagnostics().fallbackReason, "mode-off");
});

for (const [denied, survivor] of [["createWritable", "createSyncAccessHandle"], ["createSyncAccessHandle", "createWritable"]]) {
  test(`a denied ${denied} writer degrades only its own cache to IndexedDB and still reads OPFS`, async () => {
    const env = environment();
    const deny = denyWriters(env);
    deny[denied] = new DOMException("The request is not allowed", "NotAllowedError");
    const mode = (w) => (w === "createWritable" ? "async" : "sync");
    const broken = createByteCache({ writerMode: mode(denied) }, env);
    const working = createByteCache({ writerMode: mode(survivor) }, env);
    await put(working, 0, 4);
    await working.flush();
    await put(broken, 4, 8);
    await broken.flush();
    const b = broken.diagnostics(), w = working.diagnostics();
    assert.deepEqual([b.backend, b.writer, b.fallbackReason, b.opfsReadable], ["idb", "idb", "opfs-probe-failed", true]);
    assert.match(b.opfsError, /NotAllowedError/);
    assert.deepEqual([w.backend, w.writer, w.fallbackReason], ["opfs", survivor, null]);
    assert.equal(b.l2WriteDrops, 0, "the denied writer's segment landed in IndexedDB");
    assert.equal(env.rows("blobs").length, 1);
    // Each reads the other's segment: OPFS file and IndexedDB blob.
    assert.equal((await hit(broken, 0, 4, "exact")).backend, "opfs");
    assert.equal((await hit(working, 4, 8, "exact")).backend, "idb");
  });
}

test("an OPFS writer that starts failing after its probe is retired for IndexedDB, keeping OPFS reads", async () => {
  const env = environment();
  const deny = denyWriters(env);
  const c = createByteCache({ writerMode: "async" }, env);
  await put(c, 0, 4);
  await c.flush();
  deny.createWritable = new DOMException("permission revoked", "NotAllowedError");
  await put(c, 4, 8);
  await c.flush();
  let d = c.diagnostics();
  assert.equal(d.l2WriteDrops, 1, "the batch in flight is dropped, not retried forever");
  assert.deepEqual([d.backend, d.writer, d.fallbackReason], ["idb", "idb", "opfs-writer-failed"]);
  assert.match(d.lastWriteError, /NotAllowedError/);
  assert.equal(env.rows("meta")[0].reservedBytes, 0, "the failed reservation is released");
  await put(c, 4, 8);
  await c.flush();
  assert.equal((await hit(c, 0, 4, "exact")).backend, "opfs");
  assert.equal((await hit(c, 4, 8, "exact")).backend, "idb");
  d = c.diagnostics();
  assert.equal(d.l2WriteDrops, 1);
  assert.equal(d.l2Hits, 2);
});

test("a blocked IndexedDB open is reported as idb-blocked, backs off and recovers", async () => {
  const env = environment();
  const realOpen = env.indexedDB.open.bind(env.indexedDB);
  let blocked = true, opens = 0, clock = 0;
  env.indexedDB.open = (...args) => {
    opens++;
    if (!blocked) return realOpen(...args);
    const req = {};
    queueMicrotask(() => req.onblocked?.());
    return req;
  };
  const c = createByteCache({ opTimeoutMs: 20, initRetryMs: 100, now: () => clock }, env);
  assert.equal(await c.lookup(range(0, 4)), null);
  await initSettled(c);
  let d = c.diagnostics();
  assert.deepEqual([d.init, d.backend, d.writer, d.fallbackReason], ["failed", "off", null, "idb-blocked"]);
  assert.match(d.idbError, /IndexedDB open blocked/);
  assert.equal(d.retryAt, 100);
  assert.equal(await c.begin(input(0, 4)), null);
  assert.equal(opens, 1, "no reopen inside the backoff");
  blocked = false;
  clock = 100;
  await put(c, 0, 4);
  await c.flush();
  d = c.diagnostics();
  assert.deepEqual([d.init, d.backend, d.fallbackReason, d.idbError], ["ready", "opfs", null, null]);
  await hit(c, 0, 4, "exact");
});

test("no IndexedDB at all (private browsing) keeps the cache off with an explicit reason", async () => {
  const env = environment();
  delete env.indexedDB;
  const c = createByteCache({}, env);
  assert.equal(await c.begin(input(0, 4)), null);
  assert.equal(await c.lookup(range(0, 4)), null);
  await initSettled(c);
  const d = c.diagnostics();
  assert.deepEqual([d.backend, d.fallbackReason, d.init], ["off", "idb-unavailable", "failed"]);
  assert.match(d.idbError, /IndexedDB is unavailable/);
  await c.clear(); // nothing persisted, nothing to clear: resolves truthfully
});

test("estimate(): missing, stalled and failing degrade to maxBytes with a bounded backoff", async () => {
  // Missing.
  const missing = environment();
  const m = createByteCache({}, missing);
  await put(m, 0, 4);
  await m.flush();
  assert.equal(m.diagnostics().estimate, "missing");
  await hit(m, 0, 4, "exact");
  // Stalled, then failing: asked once per backoff window, writes keep landing.
  for (const [kind, estimate] of [
    ["stalled", () => new Promise(() => {})],
    ["error", async () => { throw new DOMException("denied", "SecurityError"); }],
  ]) {
    const env = environment();
    let calls = 0, clock = 0;
    env.navigator.storage.estimate = () => { calls++; return estimate(); };
    const c = createByteCache({ opTimeoutMs: 15, initRetryMs: 100, initRetryMaxMs: 400, maxSegmentRecords: 1, now: () => clock }, env);
    await put(c, 0, 4);
    assert.equal(calls, 1);
    assert.equal(c.diagnostics().estimate, kind);
    assert.equal(c.diagnostics().estimateRetryAt, 100);
    await put(c, 4, 8);
    assert.equal(calls, 1, "not asked again inside the backoff window");
    clock = 100;
    await put(c, 8, 12);
    assert.equal(calls, 2);
    assert.equal(c.diagnostics().estimateRetryAt, 300, "the backoff doubles");
    await hit(c, 0, 12, "reconstructed");
    assert.equal(c.diagnostics().l2WriteDrops, 0);
    env.navigator.storage.estimate = async () => { calls++; return { quota: 1 << 30, usage: 0 }; };
    clock = 300;
    await put(c, 12, 16);
    assert.equal(c.diagnostics().estimate, "ok");
  }
});

for (const writerMode of ["sync", "async"]) {
  test(`${writerMode} repeated QuotaExceededError backs off admission without retiring the writer`, async () => {
    const env = environment();
    let clock = 0;
    const c = createByteCache({ writerMode, initRetryMs: 100, now: () => clock }, env);
    await put(c, 0, 4);
    await c.flush();
    env.full = true;
    for (const [a, b] of [[4, 8], [8, 12]]) {
      await put(c, a, b);
      await c.flush();
    }
    let d = c.diagnostics();
    assert.equal(d.l2QuotaDrops, 2);
    assert.equal(d.l2WriteDrops, 2);
    assert.match(d.lastWriteError, /QuotaExceededError/);
    assert.equal(d.quotaRetryAt, 100);
    assert.deepEqual([d.backend, d.fallbackReason], ["opfs", null], "quota is not a writer failure");
    assert.equal(env.rows("meta")[0].reservedBytes, 0);
    assert.equal(env.locks.size, 0);
    env.full = false;
    assert.equal(await c.begin(input(12, 16)), null, "admission waits out the backoff");
    assert.equal(c.diagnostics().l2WriteDrops, 3);
    clock = 100;
    await put(c, 12, 16);
    await c.flush();
    await hit(c, 12, 16, "exact");
    await hit(c, 0, 4, "exact");
    d = c.diagnostics();
    assert.equal(d.l2QuotaDrops, 2);
  });
}

test("quota backoff suppresses payload writes but never Cache-Control expiry or version tracking", async () => {
  const fresh = { "Cache-Control": "public, max-age=3600" };
  const header = (validator, cc) => ({
    ...input(0, 4, validator),
    headers: new Headers({ ETag: validator, ...(cc ? { "Cache-Control": cc } : {}) }),
    responseHeaders: { validator, completeLength: 1000n },
  });
  const unvalidated = (c) => c.lookup({ url, start: 0n, end: 4n, validator: null, allowUnvalidated: true });
  for (const [name, v2, cc] of [
    ["no-store", '"v2"', "no-store"],
    ["private", '"v2"', "private"],
    ["no-cache", '"v2"', "no-cache"],
    ["a plain new version", '"v2"', null],
  ]) {
    const env = environment();
    let clock = 100_000;
    const c = createByteCache({ initRetryMs: 1000, now: () => clock }, env);
    const w1 = await c.begin(header('"v1"', fresh["Cache-Control"]));
    w1.append(data(0, 4));
    await w1.commit();
    await c.flush();
    assert.equal((await unvalidated(c))?.headers?.validator, '"v1"', `${name}: v1 is fresh before the backoff`);
    // Two quota failures arm the admission backoff.
    env.full = true;
    for (const [a, b] of [[4, 8], [8, 12]]) {
      await put(c, a, b);
      await c.flush();
    }
    env.full = false;
    assert.ok(c.diagnostics().quotaRetryAt > clock, `${name}: quota backoff is armed`);
    const drops = c.diagnostics().l2WriteDrops;
    assert.equal(await c.begin(header(v2, cc)), null, `${name}: the v2 payload is not admitted`);
    const forbidden = cc === "no-store" || cc === "private";
    // A no-store/private response is refused by policy, not dropped; anything else is a drop.
    assert.equal(c.diagnostics().l2WriteDrops, drops + (forbidden ? 0 : 1));
    assert.equal(await unvalidated(c), null, `${name}: the stale v1 header is never served after v2 was seen`);
    if (!forbidden) {
      assert.equal(await c.lookup(range(0, 4, '"v1"')), null, `${name}: v1 spans are superseded by v2`);
    }
  }
});

test("a deleted backing file or blob is a counted miss that refetches and re-caches", async () => {
  const env = environment();
  const c = createByteCache({}, env);
  await put(c, 0, 4);
  await c.flush();
  env.files.clear(); // site data cleared underneath IndexedDB
  assert.equal(await c.lookup(range(0, 4)), null);
  let d = c.diagnostics();
  assert.equal(d.l2MissingSegments, 1);
  assert.equal(d.l2Misses, 1);
  assert.equal(env.rows("spans").length, 0, "the dangling span is dropped, not served");
  await put(c, 0, 4);
  await c.flush();
  await hit(c, 0, 4, "exact");

  const idbEnv = environment();
  const i = createByteCache({ mode: "idb" }, idbEnv);
  await put(i, 0, 4);
  await i.flush();
  idbEnv.rows("blobs")[0].bytes = null;
  assert.equal(await i.lookup(range(0, 4)), null);
  assert.equal(i.diagnostics().l2MissingSegments, 1);
  assert.equal(i.diagnostics().fallbackReason, "mode-idb");
});

test("clearDiskCache is truthful: retained in-use files are reported and removed by the next clear", async () => {
  const env = environment();
  const c = createByteCache({}, env);
  await put(c, 0, 4);
  await c.flush();
  const [segId] = env.files.keys();
  env.locks.add(segId);
  await c.clear();
  assert.deepEqual(c.diagnostics().lastClear, { segments: 1, removed: 0, retained: 1 });
  assert.equal(await c.lookup(range(0, 4)), null, "a retained file is never served");
  env.locks.delete(segId);
  await c.clear();
  assert.deepEqual(c.diagnostics().lastClear, { segments: 1, removed: 1, retained: 0 });
  assert.equal(env.files.size, 0);
  // A blocked/unavailable database makes clear() reject rather than claim success.
  const blocked = environment();
  blocked.indexedDB.open = () => ({});
  await assert.rejects(createByteCache({ opTimeoutMs: 20 }, blocked).clear(), /timed out|timeout/);
});

test("stalled storage bounds the bytes queued behind it, and admission recovers", async () => {
  const MiB = 1 << 20;
  const env = environment();
  const c = createByteCache({ opTimeoutMs: 5000 }, env);
  await put(c, 0, 4);
  await c.flush();
  const root = await env.navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle("rastergeist-byte-cache-v1");
  const getFileHandle = dir.getFileHandle;
  const gate = Promise.withResolvers();
  dir.getFileHandle = async (...args) => { await gate.promise; return getFileHandle(...args); };
  const chunk = new Uint8Array(MiB);
  const begin = (i) => c.begin({ url, start: BigInt(i * MiB), end: BigInt((i + 1) * MiB),
    headers: { validator: tag, completeLength: 1n << 40n } });
  let unsettled = 0;
  const commits = [];
  const commit = (w) => {
    w.append(chunk);
    const done = w.commit(); // like the workers, nobody awaits it
    if (done) { unsettled++; commits.push(done.then(() => { unsettled--; })); }
  };
  // Writers opened together all pass admission, so commit() checks again.
  const open = await Promise.all(Array.from({ length: 16 }, (_, i) => begin(i)));
  assert.ok(open.every(Boolean));
  const drops = c.stats().l2WriteDrops;
  open.forEach(commit);
  assert.equal(unsettled, 8, "two segments may queue");
  assert.equal(c.stats().l2WriteDrops - drops, 8, "the rest is dropped");
  let refused = 0;
  for (let i = 16; i < 48; i++) {
    const w = await begin(i);
    if (w) commit(w);
    else refused++;
    assert.ok(unsettled <= 8);
  }
  assert.ok(refused >= 16, `begin() refuses while the queue is full, refused ${refused}`);
  gate.resolve();
  await Promise.all(commits);
  const later = await begin(50);
  assert.ok(later, "a drained queue admits spans again");
  commit(later);
  await c.flush();
  assert.ok(await c.lookup(range(50 * MiB, 51 * MiB)), "and persists them");
});

const opfsDir = async env => (await env.navigator.storage.getDirectory()).getDirectoryHandle("rastergeist-byte-cache-v1");
for (const stall of ["write", "publish"]) {
  test(`a timed-out ${stall} keeps counting against the memory bound until storage settles`, async () => {
    const MiB = 1 << 20;
    const env = environment();
    const c = createByteCache({ opTimeoutMs: 25, mode: stall === "write" ? "auto" : "idb" }, env);
    await put(c, 0, 4);
    await c.flush();
    const gate = Promise.withResolvers();
    let stalled = 0, restore;
    if (stall === "write") {
      const dir = await opfsDir(env), { getFileHandle } = dir;
      dir.getFileHandle = async (...args) => { stalled++; await gate.promise; return getFileHandle(...args); };
      restore = () => { dir.getFileHandle = getFileHandle; };
    } else {
      // The transaction that stores the segment's bytes does not report completion in time.
      const { db } = env, { transaction } = db;
      db.transaction = (names, mode) => {
        const tx = transaction(names, mode), { objectStore } = tx;
        tx.objectStore = name => {
          const store = objectStore(name);
          return name !== "blobs" ? store : { ...store, put(row) {
            stalled++;
            const { oncomplete } = tx;
            tx.oncomplete = () => { gate.promise.then(oncomplete); };
            return store.put(row);
          } };
        };
        return tx;
      };
      restore = () => { db.transaction = transaction; };
    }
    const span = async (i) => {
      const w = await c.begin({ url, start: BigInt(i * MiB), end: BigInt((i + 1) * MiB),
        headers: { validator: tag, completeLength: 1n << 40n } });
      if (!w) return false;
      w.append(new Uint8Array(MiB));
      await w.commit();
      return true;
    };
    let admitted = 0;
    for (let i = 1; i <= 32; i++) {
      if (await span(i)) admitted++;
      if (i % 4 === 0) await c.flush();
    }
    assert.ok(stalled > 0, "storage stalled");
    assert.ok(admitted <= 12, `at most the queue bound plus one open segment is held, admitted ${admitted}`);
    restore();
    gate.resolve();
    for (let i = 0; i < 100 && !await span(40); i++) await new Promise((r) => setTimeout(r, 5));
    await c.flush();
    assert.ok(await c.lookup(range(40 * MiB, 41 * MiB)), "settled storage is admitted again");
  });
}

test("a timed-out write that creates its file after clear() looked for it leaves no orphan", async () => {
  const env = environment();
  const c = createByteCache({ opTimeoutMs: 40 }, env);
  await c.lookup(range(0, 4)); // open
  const dir = await opfsDir(env), { getFileHandle, removeEntry } = dir;
  const gate = Promise.withResolvers();
  let looked = 0;
  dir.getFileHandle = async (...args) => { await gate.promise; return getFileHandle(...args); };
  dir.removeEntry = async (id) => {
    looked++;
    try { return await removeEntry(id); } finally { gate.resolve(); } // the file appears right after it was found missing
  };
  const w = await c.begin(input(0, 4));
  w.append(data(0, 4));
  void w.commit();
  await c.flush(); // the write has timed out
  await c.clear();
  await new Promise((r) => setTimeout(r, 100));
  Object.assign(dir, { getFileHandle, removeEntry });
  const later = createByteCache({}, env);
  await later.lookup(range(0, 4));
  await later.clear();
  assert.ok(looked > 0);
  assert.equal(env.files.size, 0);
  assert.deepEqual(env.rows("segments"), []);
});

test("upgrade: entries of an earlier key version are never read, partitioned or public", async () => {
  const env = environment(), db = await openByteCacheDB(env);
  const scope = scopeOf("session", "acct");
  const seed = async (key, bytes) => {
    const objectKey = Buffer.from(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify(key)))).toString("hex");
    const versionKey = "etag:" + tag, completeLength = 1000n, id = JSON.stringify(key);
    const { generation, epoch } = await db.recordObjectVersion(objectKey, { validator: tag, strong: true, versionKey, completeLength });
    const record = { objectKey, versionKey, generation, epoch, completeLength, startHex: hex64(0), endHex: hex64(40),
      length: 40, crc: crc32(bytes), position: 0 };
    const { token } = await db.reserveSegment(id, 40, 60000, 1 << 20, Date.now(), [record]);
    assert.equal(await db.publishSegment(id, token, [record], "idb", bytes), true);
  };
  const live = { ...scope, pin: { etag: tag, completeLength: 1000n } };
  for (const [name, read, old, current] of [
    // v2 keyed `a.tif?item=A` by its path alone, which is also the identity of plain `a.tif`.
    ["partitioned", { scope: live }, ["rg-l2-v2", "scoped", "acct", "tenant", url, null], ["rg-l2-v3", "scoped", "acct", "tenant", url, null]],
    // The unversioned public key could name a protected child object of a public store.
    ["public", {}, [url, null], ["rg-l2-v3", "public", url, null]],
  ]) {
    await seed(old, other(0, 40));
    const c = createByteCache({ mode: "idb" }, env);
    assert.equal(await c.lookup({ ...range(0, 40), ...read }), null, `${name}: the old row is unreachable`);
    await putBytes(c, { ...input(0, 40), ...read }, data(0, 40));
    await c.flush();
    assert.deepEqual((await c.lookup({ ...range(0, 40), ...read })).bytes, data(0, 40));
    // Control: the same seeding under the current version is readable, so the miss is the version's.
    await seed(current, other(0, 40));
    assert.deepEqual((await createByteCache({ mode: "idb" }, env).lookup({ ...range(0, 40), ...read })).bytes, other(0, 40));
  }
});

test("objectUrl keeps the URL as sent without credentials and rotating signature metadata", async () => {
  const { objectUrl } = await import("../host/redact.js");
  const p = "https://h.test/a.tif";
  const is = (query, kept) => assert.equal(objectUrl(p + query), p + kept, query);
  for (const q of ["", "?", "?a+b", "?v=a+b", "?v=a%20b", "?b=1&b=2", "?b=2&b=1", "?a=1&&b=2&", "?%61=1", "?%zz=%",
    "?sr=1", "?se=2&sp=3", "?expires=9", "?st=CA&sv=2020-01-01", "?si=x&ske=y", "?x-id=GetObject",
    "?item=1&?X-Amz-Signature=A", "??token=A"]) is(q, q);
  is("#frag", "");
  assert.equal(objectUrl("https://u:S3CRET@h.test/a.tif"), p);
  assert.equal(objectUrl("http://["), null);
  // Credentials and AWS/Google metadata go by name, complete signature or not.
  is("?token=S&sr=1", "?sr=1");
  is("?%74oken=S&Expires=1&se=2", "?Expires=1&se=2");
  is("?item=A&X-Amz-Signature=S&X-Amz-Date=1", "?item=A");
  is(`?b=2&a=%7E+x&${sigV4("s")}&b=1&expires=7&sr=1`, "?b=2&a=%7E+x&b=1&expires=7&sr=1");
  is(`?${gcsV4("s")}&generation=4`, "?generation=4");
  // Other metadata goes only with its complete signature.
  is(`?${sigV2("s")}&versionId=2`, "?versionId=2");
  is(`?item=A&${sigV2Session("s")}&versionId=2`, "?item=A&versionId=2");
  is(`?${sigV2("s").replace("AWSAccessKeyId=AKIAIOSFODNN7EXAMPLE", "GoogleAccessId=reader%40p.iam.gserviceaccount.com")}`,
    "?GoogleAccessId=reader%40p.iam.gserviceaccount.com");
  is(`?${cloudFront("s")}&expires=mine`, "?expires=mine");
  is(`?${cloudFront("s", true)}&expires=mine`, "?expires=mine");
  is(`?${cloudCdn("s")}`, "?KeyName=key-1");
  is("?Signature=S&Expires=1", "?Expires=1");
  is(`?${sigV2("s")}&Expires=1`, "?Expires=1797379200&Expires=1");
  const sig = azureSig("s"), sas = "sv=2022-11-02&st=2026-12-16T00%3A00%3A00Z&se=2026-12-17T00%3A00%3A00Z&sp=r";
  is(`?${sas}&sr=b&${sig}&snapshot=3`, "?sv=2022-11-02&sp=r&sr=b&snapshot=3");
  is(`?${sas}&ss=b&srt=co&${sig}`, "?sv=2022-11-02&sp=r&ss=b&srt=co");
  is(`?sv=2022-11-02&si=readers&sr=c&${sig}`, "?sv=2022-11-02&si=readers&sr=c");
  const id = "0a1b2c3d-0000-4000-8000-000000000000";
  const user = `skoid=${id}&sktid=${id}&skt=2026-12-16&ske=2026-12-17&sks=b&skv=2022-11-02`;
  const full = `?${sas}&sr=b&${user}&${sig}`;
  is(full, "?sv=2022-11-02&sp=r&sr=b");
  for (const [good, bad] of [["&st=2026-12-16T00%3A00%3A00Z", "&st=CA"], ["&se=2026-12-17T00%3A00%3A00Z", "&se=NY"],
    ["&se=2026-12-17T00%3A00%3A00Z", ""], ["&sp=r", ""], ["sv=2022-11-02", "sv=x"], ["&sr=b", ""], ["&sr=b", "&sr=1"],
    ["&sr=b", "&ss=b"], ["&sks=b", "&sks=zoom"], [`&skoid=${id}`, ""]]) {
    assert.ok(full.includes(good));
    is(full.replace(good, bad), full.replace(good, bad).replace("&" + sig, ""));
  }
  // What an SDK adds beside the signature is part of the identity, whatever the service.
  for (const service of ["s3", "execute-api"]) {
    for (const extra of ["x-id=GetObject", "X-Amz-Content-Sha256=UNSIGNED-PAYLOAD", "x-amz-checksum-mode=ENABLED"])
      is(`?${sigV4("s", service)}&${extra}`, `?${extra}`);
  }
});

test("readsObject accepts exactly what a hook adds to sign", async () => {
  const { objectUrl, readsObject } = await import("../host/redact.js");
  const p = "https://h.test/a.tif", sas = azureSas("s");
  const reads = (logical, query) => readsObject({ url: p + query }, p + logical);
  for (const q of [sigV4Sdk("s"), `${sigV4("s")}&x-id=GetObject`, `${sigV4("s")}&X-Amz-Content-Sha256=${"0f".repeat(32)}`,
    sigV4("s", "execute-api"), gcsV4("s"), sigV2("s"), cloudFront("s"), cloudCdn("s"),
    sas, `${sas}&sip=10.0.0.1-10.0.0.9`, azureUserSas("s"), `sv=2022-11-02&si=readers&sr=c&${azureSig("s")}`]) {
    assert.equal(reads("", `?${q}`), true, q);
    assert.equal(reads("?item=A", `?item=A&${q}`), true, q);
    assert.equal(reads("", `?item=A&${q}`), false, q);
    assert.equal(reads("?item=A", `?item=B&${q}`), false, q);
  }
  // Outside a complete signature, for another service, or beside another value of the same name,
  // these names may select.
  for (const [logical, query] of [["", "?sr=b"], ["", "?spr=https"], ["", "?x-id=GetObject"], ["", "?X-Amz-Content-Sha256=UNSIGNED-PAYLOAD"],
    ["", `?${sigV4("s", "execute-api")}&x-id=GetObject`], ["", `?${sigV4("s", "execute-api")}&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD`],
    ["", `?${sigV4("s", "execute-api")}&x-amz-checksum-mode=ENABLED`], ["", `?X-Amz-Signature=S&x-id=GetObject`],
    ["?x-id=GetObject", `?${sigV4("s")}`], ["", `?${sigV4("s")}&x-id=GetObject&x-id=GetObject`],
    ["", `?${sigV4("s")}&x-id=B`], ["", `?${sigV4("s")}&sr=b`], ["", `?${sas}&spr=https`], ["", `?${sas.replace("spr=https", "spr=B")}`],
    ["", `?${sas}&sip=B`], ["", `?${sas}&snapshot=3`], ["?sr=1", `?sr=1&${sas}`], ["?spr=1", `?spr=1&${sas}`], ["?sr=c", `?${sas}`],
    ["", `?${sas.replace("&sp=r", "")}`]]) assert.equal(reads(logical, query), false, `${logical} ${query}`);
  // A source that carries its own SAS keeps the grant in its identity; signing it again changes nothing.
  const url = objectUrl(`${p}?${sas}`);
  assert.equal(url, `${p}?sv=2022-11-02&spr=https&sr=b&sp=r`);
  assert.equal(readsObject({ url: `${p}?${azureSas("t")}` }, url), true);
  assert.equal(readsObject({ url: `${p}?${azureSas("t").replace("sr=b", "sr=c")}` }, url), false);
});

test("only headers on the authorization allowlist leave the object unchanged", async () => {
  const { onlyAuthorizes } = await import("../host/redact.js");
  for (const ok of [null, {}, { Authorization: "a", "x-amz-date": "b", "X-Amz-Security-Token": "c", "X-Api-Key": "d" }])
    assert.equal(onlyAuthorizes(ok), true);
  for (const name of ["Policy", "Signature", "Token", "Credential", "Auth", "Secret", "Sig", "X-Item", "Accept"])
    assert.equal(onlyAuthorizes({ Authorization: "a", [name]: "b" }), false, name);
});
