// Collection header packs are opt-in. A single prefix usually contains the whole directory.
const PREFIX = 16 * 1024, MAX_PAGE = 64 * 1024 * 1024, MAX_TABLE = 16 * 1024 * 1024;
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

export function urlKey(href) { return String(href).split(/[?#]/, 1)[0]; }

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

export class HeaderPackClient {
  constructor(url, {fetchImpl = fetch, install, trust = "verified", revision, session} = {}) {
    this.url = url;
    this.fetchImpl = fetchImpl;
    this.install = install;
    this.trust = trust;
    this.revision = revision;
    this.session = session;
    this.pageCache = new Map();
    this._cachedRev = null;
    this._generation = 0;
    this._directoryCache = new Map();
    this._directoryInFlight = new Map();
    this._pageInFlight = new Map();
    this._sessionInstalledObj = new WeakMap();
    this._sessionInstalledKey = new Map();
  }

  invalidate() {
    this._generation++;
    this._directoryCache.delete(this.url);
    this._directoryInFlight.clear();
    this.pageCache.clear();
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
    const response = await this.fetchImpl(this.url, { headers: { Range: `bytes=${start}-${end}` }, signal });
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
        const dir = await inflight;
        signal?.throwIfAborted();
        return dir;
      }
    }

    const gen = this._generation;
    const load = (async () => {
      const prefix = await this.range(0n, PREFIX, signal);
      const bytes = prefix.bytes, dv = view(bytes);
      check(bytes.length >= 128 && dv.getUint32(0, true) === 0x4b504752 && dv.getUint16(4, true) === 1 &&
        dv.getUint32(8, true) === 128 && dv.getUint32(64, true) === 4326 &&
        dv.getUint32(124, true) === crc32c(bytes.subarray(0, 124)));
      const n = dv.getUint32(12, true), off = dv.getBigUint64(24, true), len = n * 64;
      check(len <= MAX_TABLE && dv.getBigUint64(32, true) === BigInt(len) &&
        off >= 128n && off % 8n === 0n && off + BigInt(len) <= prefix.total);
      const directory = off + BigInt(len) <= BigInt(bytes.length)
        ? bytes.subarray(Number(off), Number(off) + len)
        : (await this.range(off, len, signal, prefix)).bytes;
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
      };
      if (gen === this._generation) {
        if (this._cachedRev !== null && this._cachedRev !== revIdentity) {
          this.pageCache.clear();
          this._pageInFlight.clear();
        }
        this._cachedRev = revIdentity;
        this._directoryCache.set(this.url, dir);
      }
      return dir;
    })();
    if (!forceRefresh) this._directoryInFlight.set(inflightKey, load);
    try {
      return await load;
    } finally {
      if (this._directoryInFlight.get(inflightKey) === load) this._directoryInFlight.delete(inflightKey);
    }
  }

  async read(bbox, {datetime, signal, install = this.install, revision = this.revision, session = this.session, forceRefresh = false} = {}) {
    if (!install) throw new TypeError("A header pack install callback is required");
    const dir = await this._loadDirectory({signal, revision, forceRefresh});
    const [from, to] = timeRange(datetime);
    const selected = [];
    for (const entry of dir.entries) {
      if (intersects(entry.hull, bbox) && entry.minTime <= to &&
          (entry.maxTime === -(1n << 63n) || Number(entry.maxTime) >= from)) {
        selected.push(entry);
      }
    }
    const readPage = async (offset, size) => {
      if (offset + BigInt(size) <= BigInt(dir.prefixBytes.length)) {
        return dir.prefixBytes.subarray(Number(offset), Number(offset) + size);
      }
      try {
        return (await this.range(offset, size, signal, dir)).bytes;
      } catch (error) {
        if (this._directoryCache.get(this.url) === dir) this._directoryCache.delete(this.url);
        throw error;
      }
    };
    const destSession = session ?? install;
    const sessionState = this._installedFor(destSession);
    const revKey = `${dir.revIdentity}:${this.trust}`;
    if (sessionState.revKey !== revKey) {
      sessionState.revKey = revKey;
      sessionState.pages = new Map();
    }
    const installed = sessionState.pages;
    const gen = this._generation;
    const fetchPage = (entry, cacheKey) => {
      const cachedPage = this.pageCache.get(cacheKey);
      if (cachedPage) return Promise.resolve(cachedPage);
      const inflight = this._pageInFlight.get(cacheKey);
      if (inflight) return inflight;
      const promise = (async () => {
        const page = await readPage(entry.pageOffset, entry.pageLen);
        check(crc32c(page) === entry.crc);
        if (gen === this._generation) this.pageCache.set(cacheKey, page);
        return page;
      })();
      this._pageInFlight.set(cacheKey, promise);
      promise.finally(() => {
        if (this._pageInFlight.get(cacheKey) === promise) this._pageInFlight.delete(cacheKey);
      }).catch(() => {});
      return promise;
    };
    let cursor = 0;
    const next = async () => {
      while (cursor < selected.length) {
        signal?.throwIfAborted();
        const entry = selected[cursor++];
        const cacheKey = `${dir.revIdentity}:${entry.index}`;
        const pageKey = entry.index;
        const existing = installed.get(pageKey);
        if (existing === true) continue;
        if (existing) {
          await existing;
          signal?.throwIfAborted();
          continue;
        }
        const pending = (async () => {
          const page = await fetchPage(entry, cacheKey);
          signal?.throwIfAborted();
          await install(
            singlePage(dir.prefixBytes, dir.directory.subarray(entry.recordOffset, entry.recordOffset + 64), page),
            this.trust,
          );
        })();
        installed.set(pageKey, pending);
        try {
          await pending;
          if (installed.get(pageKey) === pending) installed.set(pageKey, true);
        } catch (error) {
          if (installed.get(pageKey) === pending) installed.delete(pageKey);
          throw error;
        }
      }
    };
    await Promise.all(Array.from({length: Math.min(4, selected.length)}, next));
    return selected.length;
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
