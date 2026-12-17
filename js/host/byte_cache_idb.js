const stores = ["objects", "spans", "segments", "blobs", "meta"];
const spanKey = ["objectKey", "versionKey", "startHex", "endHex"];

export function hex64(n) {
  n = BigInt(n);
  if (n < 0n || n > 0xffffffffffffffffn) throw new RangeError("invalid u64");
  return n.toString(16).padStart(16, "0");
}

function request(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function budget(meta) {
  const b = await request(meta.get("budget"));
  return b ? { epoch: 1, ...b } : { key: "budget", committedBytes: 0, reservedBytes: 0, sequence: 0, epoch: 1 };
}

async function recordsCurrent(db, b, records) {
  const versions = new Map();
  for (const r of records) {
    if (r.epoch !== b.epoch) return false;
    if (!versions.has(r.objectKey))
      versions.set(r.objectKey, await request(db.objects.get(r.objectKey)));
    const current = versions.get(r.objectKey);
    if (!current || current.generation !== r.generation || current.versionKey !== r.versionKey ||
        current.completeLength !== r.completeLength)
      return false;
  }
  return true;
}

async function retire(db, segment) {
  const { segmentId } = segment;
  const keys = await request(db.spans.index("bySegment").getAllKeys(segmentId));
  for (const key of keys) db.spans.delete(key);
  db.blobs.delete(segmentId);
  db.segments.put({ ...segment, state: "retiring", expiresAt: 0 });
}

export async function openByteCacheDB(env = globalThis, openTimeoutMs = 500, onClose = null) {
  const open = env.indexedDB.open("rastergeist-byte-cache", 1);
  open.onupgradeneeded = () => {
    const db = open.result;
    db.createObjectStore("objects", { keyPath: "objectKey" });
    const spans = db.createObjectStore("spans", { keyPath: spanKey });
    spans.createIndex("bySegment", "segmentId");
    const segments = db.createObjectStore("segments", { keyPath: "segmentId" });
    segments.createIndex("byAge", ["state", "sequence"]);
    segments.createIndex("byExpiry", ["state", "expiresAt"]);
    db.createObjectStore("blobs", { keyPath: "segmentId" });
    db.createObjectStore("meta", { keyPath: "key" });
  };
  const db = await new Promise((resolve, reject) => {
    let settled = false;
    let timer = null;
    // Another connection holding an older version (a second tab mid-upgrade) blocks the open.
    let blocked = false;
    const done = (fn, val) => {
      if (settled) {
        if (fn === resolve && val) try { val.close?.(); } catch {}
        return;
      }
      settled = true;
      if (timer != null) clearTimeout(timer);
      fn(val);
    };
    if (openTimeoutMs > 0) {
      timer = setTimeout(() => done(reject, new Error(blocked ? "IndexedDB open blocked" : "IndexedDB open timed out")),
        openTimeoutMs);
      timer.unref?.();
    }
    open.onsuccess = () => done(resolve, open.result);
    open.onerror = () => done(reject, open.error ?? new Error("IndexedDB open failed"));
    open.onblocked = () => {
      blocked = true;
      if (!(openTimeoutMs > 0)) done(reject, new Error("IndexedDB open blocked"));
    };
  });
  let closed = false;
  const markClosed = () => {
    if (closed) return;
    closed = true;
    onClose?.();
  };
  db.onversionchange = () => {
    try { db.close?.(); } finally { markClosed(); }
  };
  db.onclose = markClosed;
  const range = env.IDBKeyRange ?? globalThis.IDBKeyRange;
  const uuid = () => (env.crypto ?? globalThis.crypto).randomUUID();

  // Only await IDB requests inside work. Resolve after commit, including queued puts.
  async function run(names, mode, work) {
    const tx = db.transaction(names, mode);
    const done = new Promise((resolve, reject) => {
      tx.oncomplete = resolve;
      tx.onabort = () => reject(tx.error ?? new Error("cache transaction aborted"));
    });
    try {
      const result = await work(Object.fromEntries(names.map(n => [n, tx.objectStore(n)])));
      await done;
      return result;
    } catch (error) {
      try { tx.abort(); } catch {}
      await done.catch(() => {});
      throw error;
    }
  }
  const write = work => run(stores, "readwrite", work);

  async function scanSpans(spans, current, objectKey, startHex, lookbackHex, endHex, limit) {
    const prefix = [objectKey, current.versionKey];
    const key = offset => [...prefix, offset];
    const exact = await request(spans.get([...key(startHex), endHex]));
    if (exact?.generation === current.generation) return [exact];
    // Walk backwards from the requested start. A forward scan from the
    // lookback boundary can spend its entire limit on unrelated old tiles.
    const rows = [];
    const split = [...key(startHex), "ffffffffffffffff"];
    const before = range.bound(key(lookbackHex), split);
    await new Promise((resolve, reject) => {
      const cursor = spans.openCursor(before, "prev");
      let scanned = 0;
      cursor.onerror = () => reject(cursor.error);
      cursor.onsuccess = () => {
        const entry = cursor.result;
        if (!entry) return resolve();
        const r = entry.value;
        if (r.generation === current.generation && r.endHex > startHex) rows.push(r);
        if (++scanned >= limit) resolve();
        else entry.continue();
      };
    });
    if (!current.strong || !rows.length || rows.some(r => r.endHex >= endHex) || rows.length >= limit)
      return rows;
    const after = range.bound(split, key(endHex), true);
    const next = await request(spans.getAll(after, limit - rows.length));
    return rows.concat(next.filter(r => r.generation === current.generation));
  }

  return {
    get closed() { return closed; },
    close: () => { try { db.close?.(); } finally { markClosed(); } },
    getBudget: () => run(["meta"], "readonly", db => budget(db.meta)),
    readBlob: id => run(["blobs"], "readonly", db => request(db.blobs.get(id))),
    recordObjectVersion(objectKey, meta) {
      return run(["objects", "meta"], "readwrite", async ({ objects, meta: metaStore }) => {
        const b = await budget(metaStore);
        const old = await request(objects.get(objectKey));
        const same = old?.validator === meta.validator && old?.completeLength === meta.completeLength;
        const generation = same ? old.generation : (old?.generation ?? 0) + 1;
        const freshUntil = meta.freshUntil !== undefined
          ? meta.freshUntil
          : (same ? (old?.freshUntil ?? 0) : 0);
        objects.put({ ...meta, objectKey, generation, freshUntil });
        return { generation, epoch: b.epoch };
      });
    },
    reserveSegment(segmentId, bytes, ttlMs, effectiveCap, now = Date.now(), records = null) {
      return write(async db => {
        const b = await budget(db.meta);
        if (records && !(await recordsCurrent(db, b, records))) return null;
        const retired = [];
        if (b.committedBytes + b.reservedBytes + bytes > effectiveCap) {
          const expired = await request(db.segments.index("byExpiry").getAll(
            range.bound(["reserved", 0], ["reserved", now])));
          for (const s of expired) {
            b.reservedBytes -= s.bytes;
            await retire(db, s);
            retired.push(s.segmentId);
          }
        }
        if (bytes + b.reservedBytes > effectiveCap) {
          if (retired.length) db.meta.put(b);
          return null;
        }
        const oldest = db.segments.index("byAge");
        const published = range.bound(["published", 0], ["published", Infinity]);
        while (b.committedBytes + b.reservedBytes + bytes > effectiveCap) {
          const victim = await request(oldest.get(published));
          if (!victim) throw new Error("inconsistent cache budget");
          await retire(db, victim);
          retired.push(victim.segmentId);
          b.committedBytes -= victim.bytes;
        }
        const token = uuid();
        db.segments.add({ segmentId, bytes, token, state: "reserved", expiresAt: now + ttlMs });
        b.reservedBytes += bytes;
        db.meta.put(b);
        return { token, retired };
      });
    },
    publishSegment(segmentId, token, records, backend, payload) {
      return write(async db => {
        const segment = await request(db.segments.get(segmentId));
        if (segment?.state !== "reserved" || segment.token !== token || segment.expiresAt <= Date.now())
          return false;
        const b = await budget(db.meta);
        if (!(await recordsCurrent(db, b, records))) return false;
        if (backend === "idb") db.blobs.put({ segmentId, bytes: payload });
        for (const r of records) db.spans.put({ ...r, segmentId, backend });
        db.segments.put({ segmentId, bytes: segment.bytes, backend, state: "published", sequence: ++b.sequence });
        b.reservedBytes -= segment.bytes;
        b.committedBytes += segment.bytes;
        db.meta.put(b);
        return true;
      });
    },
    lookupCandidates(objectKey, versionKey, startHex, lookbackHex, endHex, limit = 64) {
      return run(["objects", "spans"], "readonly", async ({ objects, spans }) => {
        const current = await request(objects.get(objectKey));
        if (current?.versionKey !== versionKey) return [];
        return scanSpans(spans, current, objectKey, startHex, lookbackHex, endHex, limit);
      });
    },
    lookupFreshCandidates(objectKey, startHex, lookbackHex, endHex, now = Date.now(), limit = 64) {
      return run(["objects", "spans"], "readonly", async ({ objects, spans }) => {
        const current = await request(objects.get(objectKey));
        if (!current || !(current.freshUntil > now)) return null;
        let targetEndHex = endHex;
        if (current.completeLength != null) {
          const eofHex = hex64(current.completeLength);
          if (startHex >= eofHex) return null;
          if (targetEndHex > eofHex) targetEndHex = eofHex;
        }
        const rows = await scanSpans(spans, current, objectKey, startHex, lookbackHex, targetEndHex, limit);
        return {
          rows,
          validator: current.validator,
          strong: Boolean(current.strong),
          completeLength: current.completeLength ?? null,
        };
      });
    },
    expireObject(objectKey) {
      return run(["objects"], "readwrite", async ({ objects }) => {
        const current = await request(objects.get(objectKey));
        if (current && current.freshUntil > 0) objects.put({ ...current, freshUntil: 0 });
      });
    },
    invalidateSpan(key, segmentId, position) {
      return run(["spans"], "readwrite", async ({ spans }) => {
        const r = await request(spans.get(key));
        if (r?.segmentId === segmentId && r.position === position) spans.delete(key);
      });
    },
    // Retire a reservation this caller still owns and report what the segment was observed as:
    //   "cancelled"  reserved under `token`, now retiring (its bytes left the budget)
    //   "retiring"   already retired by a sweep or a clear; its file awaits removal
    //   "missing"    no such segment: nothing refers to its file
    //   "published"  the publish committed: spans refer to its file, which must stay
    //   "reserved"   reserved under another token: not this caller's to touch
    cancelReservation(id, token) {
      return write(async db => {
        const s = await request(db.segments.get(id));
        if (!s) return "missing";
        if (s.state !== "reserved") return s.state;
        if (s.token !== token) return "reserved";
        const b = await budget(db.meta);
        b.reservedBytes -= s.bytes;
        db.meta.put(b);
        await retire(db, s);
        return "cancelled";
      });
    },
    sweepExpiredReservations(now = Date.now()) {
      return write(async db => {
        const b = await budget(db.meta);
        const due = state => request(db.segments.index("byExpiry").getAll(
          range.bound([state, 0], [state, now])));
        const retired = await due("retiring");
        for (const s of await due("reserved")) {
          b.reservedBytes -= s.bytes;
          await retire(db, s);
          retired.push(s);
        }
        db.meta.put(b);
        return retired.map(s => s.segmentId);
      });
    },
    finishRemoval(id) {
      return run(["segments"], "readwrite", async ({ segments }) => {
        if ((await request(segments.get(id)))?.state === "retiring") segments.delete(id);
      });
    },
    clearAll() {
      return write(async db => {
        const b = await budget(db.meta);
        const allSegments = await request(db.segments.getAll());
        const ids = [];
        for (const s of allSegments) {
          db.segments.put({ ...s, state: "retiring", expiresAt: 0 });
          ids.push(s.segmentId);
        }
        db.objects.clear();
        db.spans.clear();
        db.blobs.clear();
        b.committedBytes = 0;
        b.reservedBytes = 0;
        b.epoch = (b.epoch ?? 1) + 1;
        db.meta.put(b);
        return ids;
      });
    },
  };
}
