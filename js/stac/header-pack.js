// Collection header packs are opt-in. A single prefix usually contains the whole directory.
import { catalogFailure, classifyResponse, identityKey } from "../host/redact.js";

const PREFIX = 16 * 1024, MAX_PAGE = 64 * 1024 * 1024, MAX_TABLE = 16 * 1024 * 1024;
// Verified pages kept for another session to install; the least recently used go first.
const PAGE_CACHE_BYTES = 32 * 1024 * 1024;
const table = Uint32Array.from({ length: 256 }, (_, byte) => {
  let crc = byte;
  for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0x82f63b78 : 0);
  return crc >>> 0;
});
function crc32c(bytes) {
  let crc = -1;
  for (const b of bytes) crc = (crc >>> 8) ^ table[(crc ^ b) & 255];
  return (~crc) >>> 0;
}
const view = bytes => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
function check(ok) { if (!ok) throw new Error("Invalid or changed header pack"); }

// The key a packed entry claims sources by: the path plus its version selectors (S3
// `versionId`, Azure `versionid`/`snapshot`, GCS `generation`), never a signature. Two
// versions of one path therefore never claim each other's packed metadata. Mirrors the
// engine's `identity_key`.
export function urlKey(href) { return identityKey(href); }

function closedError() {
  const err = new Error("RequestContext is closed");
  err.name = "RequestContextClosedError";
  return err;
}

/** `signal` joined with a bound access scope's signal (aborted when the scope closes). */
export function scopedSignal(signal, requests) {
  const scope = requests?.signal;
  if (!scope) return signal;
  if (!signal) return scope;
  return AbortSignal.any([signal, scope]);
}

export function discoverHeaderPack(option, collection) {
  const configured = typeof option === "function" ? option(collection) : option;
  const href = configured ?? collection?.links?.find(link => link.rel === "rastergeist:header-pack")?.href;
  if (!href) return undefined;
  const base = collection?.links?.find(link => link.rel === "self")?.href;
  return base ? new URL(href, base).href : href;
}

function intersects(a, b) {
  if (a[1] > b[3] || a[3] < b[1]) return false;
  const spans = r => r[0] <= r[2] ? [[r[0], r[2]]] : [[-180, r[2]], [r[0], 180]];
  return spans(a).some(([w,e]) => spans(b).some(([l,r]) => w <= r && l <= e));
}
function timeRange(datetime) {
  if (!datetime) return [-Infinity, Infinity];
  const [start, end = start] = datetime.split("/");
  const a = Date.parse(start), b = Date.parse(end);
  return [Number.isFinite(a) ? a : -Infinity, Number.isFinite(b) ? b : Infinity];
}

// Assemble one self-contained file for the Rust parser. Page-relative offsets and CRCs
// remain unchanged. The original pack revision accompanies every installed page.
function singlePage(header, record, page) {
  const result = new Uint8Array(192 + page.length);
  result.set(header.subarray(0, 128)); result.set(record, 128); result.set(page, 192);
  const dv = view(result);
  dv.setUint32(12, 1, true);
  dv.setBigUint64(16, BigInt(dv.getUint32(176, true)), true);
  dv.setBigUint64(24, 128n, true); dv.setBigUint64(32, 64n, true);
  dv.setBigUint64(160, 192n, true);
  dv.setUint32(124, crc32c(result.subarray(0, 124)), true);
  return result;
}

function packRevHex(header) {
  let out = "";
  for (let i = 48; i < 64; i++) out += header[i].toString(16).padStart(2, "0");
  return out;
}

function abortError(message = "Aborted") {
  const err = new Error(message);
  err.name = "AbortError";
  return err;
}

function abortReason(signal) {
  return signal.reason !== undefined ? signal.reason : abortError();
}

function createSharedOp(run) {
  const controller = new AbortController();
  const op = { controller, waiters: 0, settled: false, promise: null };
  op.promise = run(controller.signal).then(
    (value) => {
      op.settled = true;
      return value;
    },
    (error) => {
      op.settled = true;
      throw error;
    },
  );
  op.promise.catch(() => {});
  return op;
}

function waitSharedOp(op, signal, onAbandoned) {
  if (signal?.aborted) return Promise.reject(abortReason(signal));
  op.waiters++;
  if (!signal) {
    op.promise.then(
      () => { op.waiters--; },
      () => { op.waiters--; },
    );
    return op.promise;
  }
  return new Promise((resolve, reject) => {
    let done = false;
    const onAbort = () => {
      if (done) return;
      done = true;
      op.waiters--;
      reject(abortReason(signal));
      if (op.waiters === 0 && !op.settled) {
        onAbandoned?.();
        op.controller.abort(abortError("Header pack operation abandoned by every caller"));
      }
    };
    signal.addEventListener("abort", onAbort, { once: true });
    op.promise.then(
      (value) => {
        if (done) return;
        done = true;
        op.waiters--;
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error) => {
        if (done) return;
        done = true;
        op.waiters--;
        signal.removeEventListener("abort", onAbort);
        reject(error);
      },
    );
  });
}

export class HeaderPackClient {
  constructor(url, {fetchImpl = fetch, install, trust = "verified", revision, session, requests} = {}) {
    if (requests?.closed) throw closedError();
    this.url = url;
    // A bound access scope: closing it invalidates every cached directory and page, aborts
    // in-flight reads and refuses later ones. Packs install with the scope's id so a worker of
    // another scope refuses them.
    this.requests = requests ?? null;
    this._requestsOff = requests?.onClose?.(() => this.invalidate()) ?? null;
    // A protected pack gets its route's headers, credentials and signatures from the scope.
    this.fetchImpl = requests?.fetcher ? requests.fetcher("header-pack", fetchImpl) : fetchImpl;
    this.install = install;
    this.trust = trust;
    this.revision = revision;
    this.session = session;
    this.pageCache = new Map();
    this._pageBytes = 0;
    this._pageBudget = PAGE_CACHE_BYTES;
    this._cachedRev = null;
    this._generation = 0;
    this._dirRevToken = 0;
    this._dirLoadSeq = 0;
    this._dirCommittedSeq = 0;
    this._directoryCache = new Map();
    this._directoryInFlight = new Map();
    this._pageInFlight = new Map();
    this._sessionInstalledObj = new WeakMap();
    this._sessionInstalledKey = new Map();
  }

  _clearPages() {
    this.pageCache.clear();
    this._pageBytes = 0;
  }

  _cachePage(key, page) {
    if (page.byteLength > this._pageBudget) return;
    this.pageCache.set(key, page);
    this._pageBytes += page.byteLength;
    for (const [oldest, {byteLength}] of this.pageCache) {
      if (this._pageBytes <= this._pageBudget) break;
      this.pageCache.delete(oldest);
      this._pageBytes -= byteLength;
    }
  }

  invalidate() {
    this._generation++;
    this._dirRevToken++;
    this._dirCommittedSeq = ++this._dirLoadSeq;
    this._directoryCache.delete(this.url);
    this._directoryInFlight.clear();
    this._clearPages();
    this._pageInFlight.clear();
    this._cachedRev = null;
    this._sessionInstalledObj = new WeakMap();
    this._sessionInstalledKey.clear();
  }

  _installedFor(session) {
    if (session !== null && (typeof session === "object" || typeof session === "function")) {
      let state = this._sessionInstalledObj.get(session);
      if (!state) {
        state = { revKey: null, pages: new Map() };
        this._sessionInstalledObj.set(session, state);
      }
      return state;
    }
    let state = this._sessionInstalledKey.get(session);
    if (!state) {
      state = { revKey: null, pages: new Map() };
      this._sessionInstalledKey.set(session, state);
    }
    return state;
  }

  async range(start, length, signal, pin) {
    const end = start + BigInt(length) - 1n;
    const noStore = Boolean(this.requests?.isProtected?.(this.url));
    let response;
    try {
      response = await this.fetchImpl(this.url, { headers: { Range: `bytes=${start}-${end}` }, signal,
        ...(noStore ? { cache: "no-store" } : {}) });
    } catch (error) {
      throw catalogFailure(error, { kind: "header-pack", method: "GET" });
    }
    // A readable 401/403/429/503 is an access or availability failure, never a changed pack.
    const denied = classifyResponse(response);
    if (denied) {
      await response.body?.cancel().catch(() => {});
      throw catalogFailure(denied, { kind: "header-pack", method: "GET" });
    }
    const reader = response.body?.getReader();
    check(reader);
    try {
      const h = response.headers;
      const partial = response.status === 206;
      const match = /^bytes (\d+)-(\d+)\/(\d+)$/i.exec(h.get("Content-Range") ?? "");
      check(partial ? match && BigInt(match[1]) === start : response.status === 200 && start === 0n);
      const total = partial ? BigInt(match[3]) : BigInt(h.get("Content-Length") ?? -1);
      const last = partial ? BigInt(match[2]) : total - 1n;
      check(total > 0n && last === (end < total ? end : total - 1n) && last >= start);
      const etag = h.get("ETag"), modified = h.get("Last-Modified");
      const validator = etag && !etag.startsWith("W/") ? etag : modified;
      check(!pin || (validator && validator === pin.validator && total === pin.total));
      const size = Number(last - start + 1n);
      const bytes = new Uint8Array(size);
      let at = 0;
      while (at < size) {
        const {value, done} = await reader.read();
        check(!done && value.length <= size - at);
        bytes.set(value, at); at += value.length;
      }
      check((await reader.read()).done);
      return {bytes, total, validator};
    } finally {
      await reader.cancel().catch(() => {});
    }
  }

  async _loadDirectory({signal, revision, forceRefresh}) {
    signal?.throwIfAborted();
    const cached = this._directoryCache.get(this.url);
    const cacheHit = !forceRefresh && revision != null && cached && (
      cached.revision === revision ||
      (cached.validator != null && cached.validator === revision) ||
      cached.rev === revision
    );
    if (cacheHit) return cached;

    const inflightKey = revision ?? "";
    if (!forceRefresh) {
      const inflight = this._directoryInFlight.get(inflightKey);
      if (inflight) {
        return waitSharedOp(inflight, signal, () => {
          if (this._directoryInFlight.get(inflightKey) === inflight) this._directoryInFlight.delete(inflightKey);
        });
      }
    }

    const gen = this._generation;
    const loadSeq = ++this._dirLoadSeq;
    const op = createSharedOp(async (opSignal) => {
      const prefix = await this.range(0n, PREFIX, opSignal);
      opSignal.throwIfAborted();
      const bytes = prefix.bytes, dv = view(bytes);
      check(bytes.length >= 128 && dv.getUint32(0, true) === 0x4b504752 && dv.getUint16(4, true) === 1 &&
        dv.getUint32(8, true) === 128 && dv.getUint32(64, true) === 4326 &&
        dv.getUint32(124, true) === crc32c(bytes.subarray(0, 124)));
      const n = dv.getUint32(12, true), off = dv.getBigUint64(24, true), len = n * 64;
      check(len <= MAX_TABLE && dv.getBigUint64(32, true) === BigInt(len) &&
        off >= 128n && off % 8n === 0n && off + BigInt(len) <= prefix.total);
      const directory = off + BigInt(len) <= BigInt(bytes.length)
        ? bytes.subarray(Number(off), Number(off) + len)
        : (await this.range(off, len, opSignal, prefix)).bytes;
      opSignal.throwIfAborted();
      const records = view(directory);
      const entries = [];
      let entriesCount = 0n, previousEnd = off + BigInt(len);
      for (let i = 0; i < len; i += 64) {
        const pageOffset = records.getBigUint64(i + 32, true), pageLen = records.getBigUint64(i + 40, true);
        const count = records.getUint32(i + 48, true);
        check(pageLen <= MAX_PAGE && pageLen >= BigInt(count) * 80n && pageOffset >= previousEnd &&
          pageOffset % 8n === 0n && pageOffset + pageLen <= prefix.total);
        entriesCount += BigInt(count); previousEnd = pageOffset + pageLen;
        entries.push({
          index: i / 64,
          recordOffset: i,
          hull: [0, 4, 8, 12].map(k => records.getFloat32(i + k, true)),
          minTime: Number(records.getBigInt64(i + 16, true)),
          maxTime: records.getBigInt64(i + 24, true),
          pageOffset,
          pageLen: Number(pageLen),
          crc: records.getUint32(i + 52, true),
        });
      }
      check(entriesCount === dv.getBigUint64(16, true));
      const rev = packRevHex(bytes);
      const revIdentity = `${prefix.validator ?? ""}:${rev}`;
      const dir = {
        url: this.url,
        revision: revision ?? prefix.validator ?? rev,
        validator: prefix.validator,
        total: prefix.total,
        rev,
        revIdentity,
        prefixBytes: bytes,
        directory,
        entries,
        dirRevToken: -1,
      };
      if (gen === this._generation && !opSignal.aborted && loadSeq >= this._dirCommittedSeq) {
        this._dirCommittedSeq = loadSeq;
        if (this._cachedRev !== null && this._cachedRev !== revIdentity) {
          this._dirRevToken++;
          this._clearPages();
          this._pageInFlight.clear();
        }
        this._cachedRev = revIdentity;
        dir.dirRevToken = this._dirRevToken;
        this._directoryCache.set(this.url, dir);
      }
      return dir;
    });
    if (!forceRefresh) this._directoryInFlight.set(inflightKey, op);
    op.promise.finally(() => {
      if (this._directoryInFlight.get(inflightKey) === op) this._directoryInFlight.delete(inflightKey);
    }).catch(() => {});
    return waitSharedOp(op, signal, () => {
      if (this._directoryInFlight.get(inflightKey) === op) this._directoryInFlight.delete(inflightKey);
    });
  }

  async read(bbox, {datetime, signal, install = this.install, revision = this.revision, session = this.session, forceRefresh = false} = {}) {
    if (!install) throw new TypeError("A header pack install callback is required");
    if (this.requests?.closed) throw closedError();
    signal = scopedSignal(signal, this.requests);
    signal?.throwIfAborted();
    const scopeMeta = this.requests ? { scopeId: this.requests.scopeId } : undefined;
    const gen = this._generation;
    const dir = await this._loadDirectory({signal, revision, forceRefresh});
    signal?.throwIfAborted();
    const dirToken = dir.dirRevToken;
    if (gen !== this._generation || dirToken !== this._dirRevToken) return 0;
    const [from, to] = timeRange(datetime);
    const selected = [];
    for (const entry of dir.entries) {
      if (intersects(entry.hull, bbox) && entry.minTime <= to &&
          (entry.maxTime === -(1n << 63n) || Number(entry.maxTime) >= from)) {
        selected.push(entry);
      }
    }
    const readPage = async (offset, size, opSignal) => {
      if (offset + BigInt(size) <= BigInt(dir.prefixBytes.length)) {
        return dir.prefixBytes.subarray(Number(offset), Number(offset) + size);
      }
      try {
        return (await this.range(offset, size, opSignal, dir)).bytes;
      } catch (error) {
        if (!opSignal?.aborted && this._directoryCache.get(this.url) === dir) {
          this._directoryCache.delete(this.url);
        }
        throw error;
      }
    };
    const destSession = session ?? install;
    const sessionState = this._installedFor(destSession);
    const revKey = `${dir.revIdentity}:${this.trust}:${dirToken}`;
    if (sessionState.revKey !== revKey) {
      sessionState.revKey = revKey;
      sessionState.pages = new Map();
    }
    const installed = sessionState.pages;
    const fetchPage = (entry, cacheKey, waiterSignal) => {
      waiterSignal?.throwIfAborted();
      const cachedPage = this.pageCache.get(cacheKey);
      if (cachedPage) {
        this.pageCache.delete(cacheKey);
        this.pageCache.set(cacheKey, cachedPage);
        return Promise.resolve(cachedPage);
      }
      let op = this._pageInFlight.get(cacheKey);
      if (!op) {
        op = createSharedOp(async (opSignal) => {
          const page = await readPage(entry.pageOffset, entry.pageLen, opSignal);
          opSignal.throwIfAborted();
          check(crc32c(page) === entry.crc);
          if (gen === this._generation && dirToken === this._dirRevToken && !opSignal.aborted) {
            this._cachePage(cacheKey, page);
          }
          return page;
        });
        this._pageInFlight.set(cacheKey, op);
        op.promise.finally(() => {
          if (this._pageInFlight.get(cacheKey) === op) this._pageInFlight.delete(cacheKey);
        }).catch(() => {});
      }
      return waitSharedOp(op, waiterSignal, () => {
        if (this._pageInFlight.get(cacheKey) === op) this._pageInFlight.delete(cacheKey);
      });
    };
    let cursor = 0;
    const next = async () => {
      while (cursor < selected.length) {
        signal?.throwIfAborted();
        if (gen !== this._generation || dirToken !== this._dirRevToken) return;
        const entry = selected[cursor++];
        const cacheKey = `${dir.revIdentity}:${entry.index}`;
        const pageKey = entry.index;
        const existing = installed.get(pageKey);
        if (existing === true) continue;
        if (existing) {
          await waitSharedOp(existing, signal, () => {
            if (!existing.installing && installed.get(pageKey) === existing) installed.delete(pageKey);
          });
          continue;
        }
        const op = createSharedOp(async (opSignal) => {
          const page = await fetchPage(entry, cacheKey, opSignal);
          opSignal.throwIfAborted();
          if (gen !== this._generation || dirToken !== this._dirRevToken) return false;
          op.installing = true;
          if (this.requests?.closed) return false;
          const ok = await install(
            singlePage(dir.prefixBytes, dir.directory.subarray(entry.recordOffset, entry.recordOffset + 64), page),
            this.trust,
            ...(scopeMeta ? [scopeMeta] : []),
          );
          return ok !== false;
        });
        installed.set(pageKey, op);
        op.promise.then(
          (ok) => {
            if (installed.get(pageKey) !== op) return;
            if (ok && gen === this._generation && dirToken === this._dirRevToken) installed.set(pageKey, true);
            else installed.delete(pageKey);
          },
          () => {
            if (installed.get(pageKey) === op) installed.delete(pageKey);
          },
        );
        await waitSharedOp(op, signal, () => {
          if (!op.installing && installed.get(pageKey) === op) installed.delete(pageKey);
        });
      }
    };
    await Promise.all(Array.from({length: Math.min(4, selected.length)}, next));
    return gen === this._generation && dirToken === this._dirRevToken ? selected.length : 0;
  }
}

// An embedded value is either a self-contained RGPK, or uncompressed PR1 payload
// sections accompanied by the original asset's size and validator. The partition's
// ETag describes the catalog, so it must never be used to validate an asset.
export function embeddedHeaderPack(item, assetKey, value) {
  const asset = item.assets?.[assetKey];
  if (typeof asset?.href !== "string" || !asset.href || !value) return undefined;
  let raw = value.payload ?? value;
  if (raw instanceof ArrayBuffer) raw = new Uint8Array(raw);
  if (!(raw instanceof Uint8Array) || raw.byteLength < 8 || raw.byteLength > MAX_PAGE) return undefined;
  if (view(raw).getUint32(0, true) === 0x4b504752) return raw;

  const size = value.size ?? asset["file:size"];
  if (!Number.isSafeInteger(size) || size < 1) return undefined;
  const validator = value.validator ?? asset["file:etag"] ?? "";
  if (typeof validator !== "string") return undefined;
  const modified = value.lastModified ?? asset["file:last_modified"];
  const seconds = Math.floor(Date.parse(modified) / 1000);
  const encoder = new TextEncoder();
  const strings = [urlKey(asset.href), validator, item.id, assetKey].map(s => encoder.encode(s));
  if (strings.some(s => s.length > 65535)) return undefined;
  const payloadOffset = 8 * Math.ceil((80 + strings.reduce((n, s) => n + s.length, 0)) / 8);
  const pageLength = payloadOffset + raw.length;
  if (pageLength > MAX_PAGE) return undefined;
  const pack = new Uint8Array(192 + pageLength), v = view(pack);
  pack.set([82, 71, 80, 75]);
  v.setUint16(4, 1, true); v.setUint32(8, 128, true); v.setUint32(12, 1, true);
  v.setBigUint64(16, 1n, true); v.setBigUint64(24, 128n, true); v.setBigUint64(32, 64n, true);
  v.setUint32(64, 4326, true);
  for (const pos of [128, 192]) {
    [-180, -90, 180, 90].forEach((n, i) => v.setFloat32(pos + 4*i, n, true));
    v.setBigInt64(pos + 16, -(1n << 63n), true);
    v.setBigInt64(pos + 24, (1n << 63n) - 1n, true);
  }
  v.setBigUint64(160, 192n, true); v.setBigUint64(168, BigInt(pageLength), true);
  v.setUint32(176, 1, true);
  const e = 192;
  v.setBigUint64(e + 32, BigInt(size), true);
  if (Number.isSafeInteger(seconds)) v.setBigInt64(e + 40, BigInt(seconds), true);
  v.setUint32(e + 48, 80, true);
  let nextString = e + 80;
  [52, 54, 68, 74].forEach((offset, i) => {
    v.setUint16(e + offset, strings[i].length, true);
    pack.set(strings[i], nextString); nextString += strings[i].length;
  });
  v.setUint32(e + 56, payloadOffset, true); v.setUint32(e + 60, raw.length, true);
  v.setUint32(e + 64, raw.length, true); pack[e + 70] = 1;
  pack[e + 72] = validator ? (validator.startsWith("W/") ? 2 : 1) : 0;
  const payloadView = view(raw);
  for (let i = 0; i < raw.length;) {
    if (i + 8 > raw.length) return undefined;
    if (raw[i] === 2) pack[e + 73] = 1;
    i += 8 + 8 * Math.ceil(payloadView.getUint32(i + 4, true) / 8);
    if (i > raw.length) return undefined;
  }
  v.setUint32(e + 76, crc32c(raw), true); pack.set(raw, e + payloadOffset);
  const checksum = crc32c(pack.subarray(e));
  v.setUint32(180, checksum, true); v.setUint32(48, checksum, true);
  v.setUint32(124, crc32c(pack.subarray(0,124)), true);
  return pack;
}
