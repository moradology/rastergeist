import { requesterPays } from "./prefetch.js";
import { update } from "./byte_cache_crc32.js";
import { openOPFS, openOPFSReader } from "./byte_cache_opfs.js";
import { hex64, openByteCacheDB } from "./byte_cache_idb.js";
import { SIGNED_PARAM as sensitive } from "./redact.js";

const strong = /^"[\x21\x23-\x7e\x80-\xff]*"$/;
// Request headers a cached range may vary on without changing its bytes. Any other `Vary`
// names an input this cache does not model, so the response is never stored.
const MODELLED_VARY = /^(origin|accept-encoding|access-control-request-method|access-control-request-headers)$/i;

function unmodelledVary(value) {
  if (value == null) return false;
  return String(value).split(",").map(v => v.trim()).filter(Boolean).some(v => v === "*" || !MODELLED_VARY.test(v));
}

// Access scope of a request (see request_context.js): `{ access, scopeId, routeId,
// logicalUrl, partition?, pin? }`, where `logicalUrl` identifies the object read (redact.js
// `objectUrl`: the URL as sent without its credentials). Public (or absent) scopes keep the
// unscoped L2 policy.
// Protected scopes never touch L2 unless the route opted into a `partition`; partitioned
// reads further need a live pin (strong ETag + complete length) seen in the same scope.
const isProtected = scope => scope?.access === "protected";
const pinKey = (scope, revision) =>
  JSON.stringify([scope.scopeId ?? null, scope.partition, scope.routeId, scope.logicalUrl, revision ?? null]);
function validPin(pin) {
  return Boolean(pin && typeof pin.etag === "string" && strong.test(pin.etag) &&
    pin.completeLength != null && BigInt(pin.completeLength) > 0n);
}

function version(value) {
  const tag = value?.trim();
  if (strong.test(tag)) return { validator: tag, strong: true, versionKey: "etag:" + tag };
  if (!tag || /^W\//i.test(tag)) return null;
  const time = Date.parse(tag);
  if (!Number.isFinite(time)) return null;
  const validator = new Date(time).toUTCString();
  return { validator, strong: false, versionKey: "lm:" + validator };
}

function veto(o) {
  return o?.cache === "off" || o?.coldReload || o?.noStore || o?.saveData;
}

const DEFAULT_HEADER_FRESH_MS = 24 * 60 * 60 * 1000;

function forbidsUnvalidated(cacheControl) {
  const cc = cacheControl ?? "";
  if (/\b(no-store|no-cache|must-revalidate)\b/i.test(cc)) return true;
  const maxAge = /\bmax-age\s*=\s*"?(\d+)"?/i.exec(cc);
  return Boolean(maxAge && Number(maxAge[1]) === 0);
}

function computeFreshUntil(cacheControl, ageHeader, nowMs, defaultFreshMs) {
  const cc = cacheControl ?? "";
  if (forbidsUnvalidated(cc)) return 0;
  const maxAge = /\bmax-age\s*=\s*"?(\d+)"?/i.exec(cc);
  if (maxAge) {
    let sec = Number(maxAge[1]);
    if (ageHeader != null) {
      const ageMatch = /^\s*(\d+)\s*$/.exec(String(ageHeader));
      if (ageMatch) sec -= Number(ageMatch[1]);
    }
    return sec > 0 ? nowMs + sec * 1000 : 0;
  }
  if (/\bimmutable\b/i.test(cc)) return nowMs + Math.max(defaultFreshMs, DEFAULT_HEADER_FRESH_MS);
  return defaultFreshMs > 0 ? nowMs + defaultFreshMs : 0;
}

function select(rows, start, end, canJoin) {
  const covers = rows.filter(r => r.startHex <= start && r.endHex >= end);
  if (covers.length) return [covers.sort((a, b) => a.length - b.length)[0]];
  if (!canJoin) return null;
  const parts = [];
  let cursor = start;
  while (cursor < end && parts.length < 4) {
    let best;
    for (const r of rows) {
      if (r.startHex <= cursor && r.endHex > cursor && (!best || r.endHex > best.endHex) &&
          (!parts.length || r.completeLength === parts[0].completeLength)) best = r;
    }
    if (!best) return null;
    parts.push(best);
    cursor = best.endHex;
  }
  return cursor >= end ? parts : null;
}

function asBytes(raw) {
  if (raw instanceof Uint8Array) return raw;
  if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
  if (ArrayBuffer.isView(raw)) return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  return new Uint8Array(raw);
}

async function withTimeout(promise, ms) {
  if (!(ms > 0)) return promise;
  let timer;
  const guarded = Promise.resolve(promise);
  guarded.catch(() => {});
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error("byte cache timeout")), ms);
    timer.unref?.();
  });
  try {
    return await Promise.race([guarded, timeout]);
  } finally {
    clearTimeout(timer);
  }
}

// Lifecycle of the persistent backend. A failed open (a blocked upgrade, a cold profile
// that misses the open timeout) is retried after a bounded exponential backoff:
//   uninit -> opening -> ready
//                     -> failed { retryAt } -> opening -> ...
export const BYTE_CACHE_INIT = Object.freeze({ UNINIT: "uninit", OPENING: "opening", READY: "ready", FAILED: "failed" });

// Segment states cancelReservation can observe after which no span refers to the file.
const RETIRED = new Set(["cancelled", "retiring", "missing"]);

const isQuota = (e) => e?.name === "QuotaExceededError" || e?.code === 22;
const isTimeout = (e) => e?.message === "byte cache timeout";
const describe = (e) => (e ? `${e.name ?? "Error"}: ${e.message ?? e}` : null);

// begin and lookup are async. append copies synchronously, await commit for
// backpressure and flush at idle to publish a partially filled segment.
export function createByteCache(options = {}, env = globalThis) {
  const { mode = "auto", maxBytes = 256 << 20, maxSpanBytes = 2 << 20,
    maxSegmentBytes = 4 << 20, maxSegmentRecords = 256, writerMode = "async",
    opTimeoutMs = 500, initRetryMs = 1000, initRetryMaxMs = 30000,
    headerFreshMs = DEFAULT_HEADER_FRESH_MS, now = Date.now } = options;
  const segmentCap = Math.min(maxSegmentBytes, maxBytes);
  // Committed spans waiting on the serial queue hold their bytes in memory, and callers do not
  // await commit(): beyond this, slow storage costs cache entries rather than memory.
  const maxQueuedBytes = Math.max(2 * segmentCap, 8 << 20);
  const counters = { backend: "off", l2Hits: 0, l2BytesServed: 0, l2CoveringHits: 0,
    l2ReconstructedHits: 0, l2Misses: 0, l2Corruptions: 0, l2WriteDrops: 0, l2SegmentsRemoved: 0,
    l2MissingSegments: 0, l2QuotaDrops: 0 };
  // What `diagnostics()` reports beyond the counters: why the backend is what it is.
  //   writer          "createWritable" (planner) | "createSyncAccessHandle" (decoders) | "idb" | null
  //   fallbackReason  why OPFS (or the whole cache) is not in use, else null
  //   estimate        navigator.storage.estimate(): "unknown" | "ok" | "missing" | "stalled" | "error"
  const diag = { writer: null, fallbackReason: mode === "off" ? "mode-off" : null, opfsError: null,
    idbError: null, estimate: "unknown", lastWriteError: null, lastClear: null };
  // An OPFS writer that fails (other than quota or a timeout) is retired for the session; new
  // segments go to IndexedDB blobs while published OPFS segments stay readable.
  let writerDemoted = false;
  // Repeated quota exhaustion and a stalled/failing estimate() back off (bounded, exponential).
  let quotaFailures = 0, quotaRetryAt = 0, estimateFailures = 0, estimateRetryAt = 0;
  const backoff = (n) => Math.min(initRetryMaxMs, initRetryMs * 2 ** Math.min(n, 30));
  const keys = new Map();
  // Live network pins of partitioned protected objects, per scope: pinKey -> { etag, completeLength }.
  const pins = new Map();
  const closedScopes = new Set();
  const pendingRemovals = new Set();
  let db, files, epoch = 0;
  let init = { state: BYTE_CACHE_INIT.UNINIT, failures: 0, retryAt: 0, opening: null };
  let pending = [], size = 0, queuedBytes = 0, tail = Promise.resolve();
  const crypto = env.crypto ?? globalThis.crypto;

  async function remove(ids, targetDb = db, opfs = files) {
    for (const id of ids) {
      try {
        if (opfs) await opfs.remove(id);
        else if (env.navigator?.storage?.getDirectory) {
          const root = await env.navigator.storage.getDirectory();
          try {
            const dir = await root.getDirectoryHandle("rastergeist-byte-cache-v1");
            await dir.removeEntry(id);
          } catch (e) { if (e.name !== "NotFoundError") throw e; }
        }
        pendingRemovals.delete(id);
        await targetDb?.finishRemoval(id);
        counters.l2SegmentsRemoved++;
      } catch {} // Retry retiring entries on the next sweep.
    }
  }

  async function open() {
    let opened, closedDuringOpen = false;
    const onClose = () => {
      closedDuringOpen = true;
      if (db !== opened) return;
      db = null;
      files = null;
      counters.backend = "off";
      if (init.state === BYTE_CACHE_INIT.READY) {
        init = { state: BYTE_CACHE_INIT.UNINIT, failures: 0, retryAt: 0, opening: null };
      }
    };
    if (!env?.indexedDB) throw new Error("IndexedDB is unavailable");
    opened = await openByteCacheDB(env, opTimeoutMs, onClose);
    let opfs, reader, expired, fallbackReason = null, opfsError = null;
    try {
      if (mode === "idb") fallbackReason = "mode-idb";
      else if (typeof env.navigator?.storage?.getDirectory !== "function") fallbackReason = "opfs-unavailable";
      else {
        try {
          opfs = await withTimeout(openOPFS(env.navigator.storage, writerMode, crypto.randomUUID()), opTimeoutMs);
        } catch (e) {
          fallbackReason = isTimeout(e) ? "opfs-open-timeout" : "opfs-probe-failed";
          opfsError = describe(e);
          // This writer is denied, others may not be: keep reading what they published.
          try {
            reader = await withTimeout(openOPFSReader(env.navigator.storage), opTimeoutMs);
          } catch {}
        }
      }
      expired = await withTimeout(opened.sweepExpiredReservations(), opTimeoutMs);
    } catch (error) {
      // A failed attempt leaves no handle behind: the retry opens its own.
      try { opened.close?.(); } catch {}
      throw error;
    }
    if (closedDuringOpen || opened.closed) {
      try { opened.close?.(); } catch {}
      throw new Error("byte cache database closed during open");
    }
    db = opened;
    files = opfs ?? reader ?? null;
    writerDemoted = !opfs;
    counters.backend = opfs ? "opfs" : "idb";
    Object.assign(diag, {
      writer: opfs ? (writerMode === "sync" ? "createSyncAccessHandle" : "createWritable") : "idb",
      fallbackReason, opfsError, idbError: null, opfsReadable: Boolean(files),
    });
    const toRemove = pendingRemovals.size ? [...new Set([...expired, ...pendingRemovals])] : expired;
    await withTimeout(remove(toRemove), opTimeoutMs).catch(() => {});
    if (closedDuringOpen || opened.closed) {
      db = null;
      files = null;
      counters.backend = "off";
      throw new Error("byte cache database closed during open");
    }
  }

  // Whether the backend is usable. Concurrent callers share one open; a failure answers
  // false until `retryAt`, then the next caller opens again.
  function ready() {
    const { UNINIT, OPENING, READY, FAILED } = BYTE_CACHE_INIT;
    if (init.state === READY) {
      if (db && !db.closed) return true;
      db = null;
      files = null;
      counters.backend = "off";
      init = { state: UNINIT, failures: 0, retryAt: 0, opening: null };
    }
    if (init.state === OPENING) return init.opening;
    if (init.state === FAILED && now() < init.retryAt) return false;
    const failures = init.failures;
    const opening = open().then(() => {
      init = { state: READY, failures: 0, retryAt: 0, opening: null };
      return true;
    }, (e) => {
      const delay = backoff(failures);
      init = { state: FAILED, failures: failures + 1, retryAt: now() + delay, opening: null };
      Object.assign(diag, { writer: null, idbError: describe(e),
        fallbackReason: /blocked/i.test(e?.message ?? "") ? "idb-blocked" : "idb-unavailable" });
      return false;
    });
    init = { state: OPENING, failures, retryAt: 0, opening };
    return opening;
  }

  // The live pin a partitioned read may trust: one this cache saw on the network in the
  // request's scope, or the planner's (same worker tree, same scope) carried on the request.
  function livePin(q) {
    const scope = q.scope;
    if (!scope?.scopeId || closedScopes.has(scope.scopeId)) return null;
    const own = pins.get(pinKey(scope, q.revision));
    if (validPin(own)) return { etag: own.etag, completeLength: BigInt(own.completeLength) };
    if (validPin(scope.pin)) return { etag: scope.pin.etag, completeLength: BigInt(scope.pin.completeLength) };
    return null;
  }

  // `need`: "read" requires a live pin, "write" a scope that is still open, "expire" neither.
  async function objectKey(q, need = "read") {
    if (mode === "off" || veto(options) || veto(q) || q.bypass === true || veto(q.bypass) ||
        env.navigator?.connection?.saveData || q.signal?.aborted) return null;
    const scope = q.scope;
    const scoped = isProtected(scope);
    if (scoped) {
      // Protected default: zero L2 reads and writes (no IDB open, no OPFS access).
      if (!scope.partition || !scope.routeId || !scope.logicalUrl || !scope.scopeId) return null;
      if (need !== "expire" && closedScopes.has(scope.scopeId)) return null;
      if (need === "read" && !livePin(q)) return null;
    }
    const url = new URL(q.url, env.location?.href);
    // A managed signature on a partitioned route is a wire credential outside the key: the
    // scope's object URL replaces it. Raw signed inputs (unrouted) are protected without a
    // partition and never reach this point; public requests keep the signed-input veto.
    if (!/^https?:$/.test(url.protocol) || url.username || url.password || requesterPays(url) ||
        (!scoped && [...url.searchParams.keys()].some(name => sensitive.test(name)))) return null;
    url.hash = "";
    if (!await ready()) return null;
    // Earlier keys are never read: they named query-selected and child objects by their path or store
    // alone, and a protected child of a public store by a public key.
    const key = scoped
      ? JSON.stringify(["rg-l2-v3", "scoped", scope.partition, scope.routeId, scope.logicalUrl, q.revision ?? null])
      : JSON.stringify(["rg-l2-v3", "public", url.href, q.revision ?? null]);
    if (!keys.has(key)) {
      if (keys.size >= 1024) keys.delete(keys.keys().next().value);
      keys.set(key, crypto.subtle.digest("SHA-256", new TextEncoder().encode(key))
        .then(hash => Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("")));
    }
    return keys.get(key);
  }

  // The admission cap: committed bytes plus a quarter of the origin's free quota. Without a
  // usable estimate() (missing, stalled, failing) the cap is `maxBytes`; a stalled or failing
  // estimate() is not asked again until its backoff expires.
  async function capacity() {
    const storage = env.navigator?.storage;
    if (typeof storage?.estimate !== "function") {
      diag.estimate = "missing";
      return maxBytes;
    }
    if (now() < estimateRetryAt) return maxBytes;
    let quota, usage;
    try {
      ({ quota, usage } = await withTimeout(storage.estimate(), opTimeoutMs));
      diag.estimate = "ok";
      estimateFailures = 0;
    } catch (e) {
      diag.estimate = isTimeout(e) ? "stalled" : "error";
      estimateRetryAt = now() + backoff(estimateFailures++);
      return maxBytes;
    }
    try {
      if (Number.isFinite(quota - usage)) {
        const { committedBytes } = await withTimeout(db.getBudget(), opTimeoutMs);
        return Math.min(maxBytes, committedBytes + Math.floor(Math.max(0, quota - usage) * 0.25));
      }
    } catch {}
    return maxBytes;
  }

  function writeFailed(error, opfsWriteError, opfs) {
    diag.lastWriteError = describe(error);
    if (isQuota(error)) {
      counters.l2QuotaDrops++;
      // One exhausted write may be a burst; a second in a row backs admission off.
      if (++quotaFailures >= 2) quotaRetryAt = now() + backoff(quotaFailures - 2);
      return;
    }
    if (opfsWriteError && !isTimeout(opfsWriteError) && opfs && opfs === files && !writerDemoted) {
      writerDemoted = true;
      counters.backend = "idb";
      Object.assign(diag, { writer: "idb", fallbackReason: "opfs-writer-failed", opfsError: describe(opfsWriteError) });
    }
  }

  async function seal() {
    if (!pending.length) return;
    let batch = pending, bytes = size;
    pending = [];
    size = 0;
    // A scope may close while this sealed batch awaits storage (estimate, reservation, write):
    // its records are dropped before reserving and the whole segment is cancelled before publish.
    const closedIn = (b) => b.some(({ scopeId }) => scopeId && closedScopes.has(scopeId));
    let id, reservation, writeP, writeSettled = false, publishCalled = false;
    // A timed-out operation still holds the segment's bytes: they count as queued until it settles.
    const bounded = async (operation) => {
      try {
        return await withTimeout(operation, opTimeoutMs);
      } catch (e) {
        if (isTimeout(e)) {
          const held = bytes, release = () => { queuedBytes -= held; };
          queuedBytes += held;
          operation.then(release, release);
        }
        throw e;
      }
    };
    let targetDb, opfs, error, opfsWriteError;
    try {
      if ((!db || db.closed) && !await ready()) throw new Error("cache not ready");
      const cap = await capacity();
      if (closedIn(batch)) {
        const live = batch.filter(({ scopeId }) => !(scopeId && closedScopes.has(scopeId)));
        counters.l2WriteDrops += batch.length - live.length;
        batch = live;
        bytes = live.reduce((n, { data }) => n + data.length, 0);
        if (!batch.length) return;
      }
      targetDb = db;
      opfs = writerDemoted ? null : files;
      id = crypto.randomUUID();
      const records = batch.map(({ record }) => record);
      reservation = await withTimeout(
        targetDb.reserveSegment(id, bytes, 60000, cap, Date.now(), records),
        opTimeoutMs
      );
      if (!reservation) throw new Error("cache full");
      if (closedIn(batch)) throw new Error("access scope closed");
      await withTimeout(remove(reservation.retired, targetDb, opfs), opTimeoutMs);
      const payload = new Uint8Array(bytes);
      let position = 0;
      for (const { record, data } of batch) {
        record.position = position;
        payload.set(data, position);
        position += data.length;
      }
      if (opfs) {
        writeP = Promise.resolve(opfs.write(id, payload));
        writeP.then(() => { writeSettled = true; }, () => { writeSettled = true; });
        try {
          await bounded(writeP);
        } catch (e) {
          opfsWriteError = e;
          throw e;
        }
      }
      if (closedIn(batch)) throw new Error("access scope closed");
      publishCalled = true;
      if (await bounded(targetDb.publishSegment(id, reservation.token, records, opfs ? "opfs" : "idb", payload))) {
        quotaFailures = 0;
        return;
      }
    } catch (e) {
      error = e;
    }
    if (reservation) {
      // The publish may have timed out here and still committed. The cancel runs after it in
      // IndexedDB's transaction order and reports what the segment became: its file is deleted
      // only once the segment is retired. If publish was never called (e.g. the OPFS write
      // timed out), the segment can never become published, so its file is always safe to
      // remove even if cancelReservation fails or times out.
      let outcome = null;
      try { outcome = await withTimeout(targetDb.cancelReservation(id, reservation.token), opTimeoutMs); } catch {}
      if (outcome === "published") return;
      if (!publishCalled || RETIRED.has(outcome)) {
        if (writeP && !writeSettled) {
          // The write timed out while still in flight: remove the file once it finishes
          // creating it so the delayed write cannot leave an orphan on disk.
          const cleanup = () => {
            pendingRemovals.add(id);
            remove([id], targetDb, opfs).catch(() => {});
          };
          writeP.then(cleanup, cleanup);
        } else if (writeP || RETIRED.has(outcome)) {
          if (writeP) pendingRemovals.add(id);
          await withTimeout(remove([id], targetDb, opfs), opTimeoutMs).catch(() => {});
        }
      }
    }
    counters.l2WriteDrops += batch.length;
    if (error) writeFailed(error, opfsWriteError, opfs);
  }

  function enqueue(work, propagate = false) {
    const next = tail.then(work);
    tail = next.catch(() => { if (!propagate) counters.l2WriteDrops++; });
    return propagate ? next : tail;
  }

  async function beginImpl(q) {
    const localEpoch = epoch;
    const { start, end } = q;
    const length = Number(end - start);
    if (!(length > 0 && length <= Math.min(maxSpanBytes, segmentCap))) return null;
    // Cache coherence (Cache-Control expiry, object version tracking) runs before write
    // admission: a quota backoff only suppresses the payload, never the invalidation, so a
    // response that changes or forbids reuse of an object still retires what is cached for it.
    // Accept the parsed range contract and the original Fetch Headers.
    const parsedResponse = q.responseHeaders && ("validator" in q.responseHeaders ||
      "crStart" in q.responseHeaders || "completeLength" in q.responseHeaders);
    const h = (parsedResponse ? q.responseHeaders : q.headers) ?? {};
    const raw = parsedResponse ? q.headers : q.responseHeaders ?? q.headers;
    const get = name => raw?.get?.(name) ?? raw?.[name] ?? raw?.[name.toLowerCase()];
    const cc = get("Cache-Control") ?? "";
    if (/\b(no-store|private)\b/i.test(cc)) {
      // Expire any previously fresh cached header for this URL without opening IDB on a cold/vetoed cache.
      if (db && !db.closed && !veto(q) && q.bypass !== true) {
        const key = await objectKey({ url: q.url, revision: q.revision, signal: q.signal, scope: q.scope }, "expire");
        if (key && epoch === localEpoch) await db.expireObject(key);
      }
      return null;
    }
    if ((h.status != null && h.status !== 206) || (h.len != null && BigInt(h.len) !== end - start) ||
        (h.crStart != null && BigInt(h.crStart) !== start) ||
        (h.crEnd != null && BigInt(h.crEnd) !== end - 1n)) return null;
    if (unmodelledVary(get("Vary"))) return null;
    const v = version(h.validator ?? get("ETag")) ?? version(get("Last-Modified"));
    const completeLength = h.completeLength == null ? null : BigInt(h.completeLength);
    if (!v || (completeLength != null && completeLength < end)) return null;
    if (isProtected(q.scope)) {
      // A partitioned write is itself a live network read in this scope: it must carry a
      // strong ETag and the object's length, which pin the object for later reads.
      if (!v.strong || completeLength == null) return null;
      if (!notePin(q.scope, q.revision, v.validator, completeLength)) return null;
    }
    const startHex = hex64(start), endHex = hex64(end);
    const object = await objectKey(q, "write");
    if (!object || epoch !== localEpoch) return null;
    // Only header writes (start === 0n) establish or refresh unvalidated freshness;
    // imagery range writes (start > 0n) only expire freshness if Cache-Control forbids reuse.
    const freshUntil = start === 0n
      ? computeFreshUntil(cc, get("Age"), now(), headerFreshMs)
      : (forbidsUnvalidated(cc) ? 0 : undefined);
    const { generation, epoch: cacheEpoch } = await db.recordObjectVersion(object, { ...v, completeLength, freshUntil });
    if (now() < quotaRetryAt || queuedBytes + length > maxQueuedBytes) {
      counters.l2WriteDrops++;
      return null;
    }
    const record = { objectKey: object, versionKey: v.versionKey, generation, epoch: cacheEpoch, completeLength,
      startHex, endHex, length, crc: 0 };
    const scopeId = isProtected(q.scope) ? q.scope.scopeId : null;
    let data = new Uint8Array(length), at = 0;
    return {
      append(chunk) {
        if (!data) return;
        if (!(chunk instanceof Uint8Array) || at + chunk.length > length) {
          data = null;
          counters.l2WriteDrops++;
          return;
        }
        data.set(chunk, at);
        record.crc = update(record.crc, chunk);
        at += chunk.length;
      },
      abort() { data = null; },
      commit() {
        if (!data) return;
        const copy = data;
        data = null;
        // Writers admitted together may exceed the queue bound only now.
        if (at !== length || queuedBytes + length > maxQueuedBytes) { counters.l2WriteDrops++; return; }
        queuedBytes += length;
        return enqueue(async () => {
          if (epoch !== localEpoch) return;
          // A version change can occur before the idle flush, even with
          // outstanding writers committing in reverse order.
          if (pending.some(p => p.record.objectKey === object && p.record.generation > generation)) {
            counters.l2WriteDrops++;
            return;
          }
          pending = pending.filter(p => {
            if (p.record.objectKey !== object || p.record.generation === generation) return true;
            size -= p.record.length;
            counters.l2WriteDrops++;
            return false;
          });
          if (scopeId && closedScopes.has(scopeId)) { counters.l2WriteDrops++; return; }
          if (size + length > segmentCap) await seal();
          pending.push({ record, data: copy, scopeId });
          size += length;
          if (size >= segmentCap || pending.length >= maxSegmentRecords) await seal();
        }).finally(() => { queuedBytes -= length; });
      },
    };
  }

  async function begin(q) {
    try {
      return await withTimeout(beginImpl(q), opTimeoutMs);
    } catch { counters.l2WriteDrops++; return null; }
  }

  async function read(r, blobCache) {
    let bytes;
    try {
      if (r.backend === "opfs") {
        if (!files) return null;
        bytes = await files.read(r.segmentId, r.position, r.length);
      } else {
        let seg = blobCache.get(r.segmentId);
        if (seg === undefined) {
          const blob = await db.readBlob(r.segmentId);
          seg = blob?.bytes != null ? asBytes(blob.bytes) : null;
          blobCache.set(r.segmentId, seg);
        }
        if (seg) bytes = seg.subarray(r.position, r.position + r.length);
      }
      if (bytes?.length === r.length && update(0, bytes) === r.crc) return bytes;
      if (r.backend !== "opfs" && !bytes) counters.l2MissingSegments++;
    } catch (e) {
      if (e.name !== "NotFoundError") return null;
      // The segment's backing file is gone (cleared site data, an evicted OPFS entry).
      counters.l2MissingSegments++;
    }
    counters.l2Corruptions++;
    await db.invalidateSpan([r.objectKey, r.versionKey, r.startHex, r.endHex], r.segmentId, r.position);
    return null;
  }

  function notePin(scope, revision, etag, completeLength) {
    if (!scope?.scopeId || !scope.partition || closedScopes.has(scope.scopeId)) return false;
    const pin = { etag, completeLength: BigInt(completeLength) };
    if (!validPin(pin)) return false;
    const k = pinKey(scope, revision);
    pins.delete(k);
    if (pins.size >= 4096) pins.delete(pins.keys().next().value);
    pins.set(k, pin);
    return true;
  }

  async function find(q) {
    const { start, end, signal } = q;
    const v = version(q.validator);
    const scoped = isProtected(q.scope);
    // Partitioned protected reads never bootstrap from an unvalidated offset-0 entry.
    const unvalidated = !scoped && !v && q.validator == null && Boolean(q.allowUnvalidated);
    if ((!v && !unvalidated) || end <= start || end - start > 4n * BigInt(maxSpanBytes)) return null;
    let pin = null;
    if (scoped) {
      pin = livePin(q);
      if (!v?.strong || !pin || pin.etag !== v.validator) return null;
    }
    const key = await objectKey(q);
    if (!key || signal?.aborted) return null;
    const lo = hex64(start);
    let targetEnd = end;
    let hi = hex64(targetEnd);
    const lower = start - BigInt(maxSpanBytes);
    const lookbackHex = hex64(lower < 0n ? 0n : lower);
    let rows, validator, isStrong;
    if (v) {
      rows = await db.lookupCandidates(key, v.versionKey, lo, lookbackHex, hi);
      if (pin) rows = rows.filter(r => r.completeLength != null && BigInt(r.completeLength) === pin.completeLength);
      validator = v.validator;
      isStrong = v.strong;
      const cl = rows.find(r => r.completeLength != null)?.completeLength;
      if (cl != null && cl > start && targetEnd > cl &&
          rows.every(r => r.completeLength == null || r.completeLength === cl)) {
        targetEnd = cl;
        hi = hex64(targetEnd);
      }
    } else {
      const fresh = await db.lookupFreshCandidates(key, lo, lookbackHex, hi, now());
      if (!fresh) return null;
      if (fresh.completeLength != null && fresh.completeLength > start && targetEnd > fresh.completeLength) {
        targetEnd = fresh.completeLength;
        hi = hex64(targetEnd);
      }
      rows = fresh.rows;
      validator = fresh.validator;
      isStrong = fresh.strong;
    }
    const parts = select(rows, lo, hi, isStrong);
    if (!parts) return null;
    const first = parts[0];
    const hitKind = parts.length > 1 ? "reconstructed" :
      first.startHex === lo && first.endHex === hi ? "exact" : "covering";
    const bytes = new Uint8Array(Number(targetEnd - start));
    const blobCache = new Map();
    let cursor = start;
    for (const r of parts) {
      const data = await read(r, blobCache);
      if (!data || signal?.aborted) return null;
      const offset = BigInt("0x" + r.startHex), stop = BigInt("0x" + r.endHex);
      const next = stop < targetEnd ? stop : targetEnd;
      bytes.set(data.subarray(Number(cursor - offset), Number(next - offset)), Number(cursor - start));
      cursor = next;
    }
    counters.l2Hits++;
    counters.l2BytesServed += bytes.length;
    if (hitKind === "covering") counters.l2CoveringHits++;
    if (hitKind === "reconstructed") counters.l2ReconstructedHits++;
    return { bytes, backend: first.backend, hitKind, headers: { status: 206, crStart: start,
      crEnd: targetEnd - 1n, completeLength: first.completeLength, len: targetEnd - start, validator } };
  }

  return {
    begin,
    async lookup(q) {
      try {
        const result = await withTimeout(find(q), opTimeoutMs);
        if (result) return result;
      } catch {}
      counters.l2Misses++;
      return null;
    },
    async expire(q) {
      try {
        const key = await withTimeout(objectKey(q), opTimeoutMs);
        if (key) await withTimeout(db.expireObject(key), opTimeoutMs);
      } catch {}
    },
    flush: () => enqueue(seal),
    /**
     * Record a live network response for a partitioned protected request: a strong ETag and
     * the object's complete length pin it for later reads in the same scope. Returns false
     * (and drops any older pin) when the response cannot pin.
     */
    pin(q) {
      if (!isProtected(q?.scope) || !q.scope.partition) return false;
      const v = version(q.validator);
      if (!v?.strong || q.completeLength == null || !notePin(q.scope, q.revision, v.validator, q.completeLength)) {
        if (q.scope.scopeId) pins.delete(pinKey(q.scope, q.revision));
        return false;
      }
      return true;
    },
    /** Forget a scope: its pins are dropped and its later reads and writes are refused. */
    closeScope(scopeId) {
      if (!scopeId) return;
      closedScopes.add(scopeId);
      for (const k of [...pins.keys()]) if (JSON.parse(k)[0] === scopeId) pins.delete(k);
      // Buffered records of the closed scope never reach disk.
      pending = pending.filter(p => {
        if (p.scopeId !== scopeId) return true;
        size -= p.record.length;
        counters.l2WriteDrops++;
        return false;
      });
    },
    stats: () => ({ ...counters }),
    /**
     * Structured state for tests and support: the counters, the active backend and writer
     * (`createWritable` on the planner, `createSyncAccessHandle` on decoders), why OPFS or the
     * cache is not in use, and the storage-estimate, quota and last write/clear outcomes.
     */
    diagnostics: () => ({
      mode, writerMode, ...counters, ...diag, init: init.state, initFailures: init.failures,
      retryAt: init.retryAt, quotaRetryAt, estimateRetryAt,
    }),
    /** The backend lifecycle state (BYTE_CACHE_INIT) and, when failed, the earliest retry time. */
    initState: () => ({ state: init.state, failures: init.failures, retryAt: init.retryAt }),
    clear() {
      epoch++;
      const run = enqueue(async () => {
        pending = [];
        size = 0;
        if (!env?.indexedDB) return;
        const runClear = async () => {
          let targetDb = db;
          let temporary = false;
          if (!targetDb) {
            targetDb = await openByteCacheDB(env, opTimeoutMs);
            temporary = true;
          }
          try {
            const ids = await targetDb.clearAll();
            const toRemove = pendingRemovals.size ? [...new Set([...(ids ?? []), ...pendingRemovals])] : ids;
            const before = counters.l2SegmentsRemoved;
            if (toRemove?.length) await remove(toRemove, targetDb);
            // Removal of a file still in use (a decoder's open handle) is retried on a later
            // open; its spans are gone, so nothing can be served from it.
            const removed = counters.l2SegmentsRemoved - before;
            diag.lastClear = { segments: toRemove?.length ?? 0, removed, retained: (toRemove?.length ?? 0) - removed };
            quotaFailures = 0;
            quotaRetryAt = 0;
          } finally {
            if (temporary) {
              try { targetDb.close?.(); } catch {}
            }
          }
        };
        await withTimeout(runClear(), opTimeoutMs);
      }, true);
      return withTimeout(run, opTimeoutMs);
    },
  };
}
