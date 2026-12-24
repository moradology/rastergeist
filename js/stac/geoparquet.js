// A Parquet reader supplies decoded footer statistics and row windows. The backend owns
// snapshot identity, I/O and STAC semantics so injected readers obey the same search contract.
import { parseDatetimeInterval, stacRowMatcher } from "./mosaic.js";
import { embeddedHeaderPack, scopedSignal } from "./header-pack.js";
import { catalogFailure, classifyResponse, diagnosticUrl, httpFailure } from "../host/redact.js";

// Auth denials and route rejections stop a search: falling back to another backend would retry
// the same private data anonymously or through a different route.
const DENIALS = new Set(["RequestAuthError", "RequestRejectedError", "RequestContextClosedError"]);
const isDenial = (error) => DENIALS.has(error?.name);

const baseColumns = new Set(["id", "collection", "bbox", "geometry", "datetime", "start_datetime",
  "end_datetime", "eo:cloud_cover", "assets", "raster:bands", "grid:code", "s2:nodata_pixel_percentage"]);
const finite = Number.isFinite;
const natural = n => Number.isSafeInteger(n) && n >= 0;
const millis = v => v instanceof Date ? v.getTime() : typeof v === "string" ? Date.parse(v) : v;
const lonSpans = b => b[0] <= b[2] ? [[b[0], b[2]]] : [[b[0], 180], [-180, b[2]]];

function intersects(a, b) {
  return a[1] <= b[3] && b[1] <= a[3] && lonSpans(a).some(([w, e]) =>
    lonSpans(b).some(([x, y]) => w <= y && x <= e));
}

function partitionMatches(partition, bbox, time) {
  if (typeof partition?.url !== "string" || !partition.url) throw new Error("Missing Parquet partition URL");
  if (partition.bbox && (!Array.isArray(partition.bbox) || partition.bbox.length !== 4 ||
      !partition.bbox.every(finite) || partition.bbox[1] > partition.bbox[3])) {
    throw new Error("Invalid Parquet partition bbox");
  }
  if (bbox && partition.bbox && !intersects(partition.bbox, bbox)) return false;
  if (!time || !partition.datetime) return true;
  const [start, end] = partition.datetime.map(millis);
  return !(finite(start) && start > time[1] || finite(end) && end < time[0]);
}

// Stats are optional proofs of disjointness. In particular a null datetime can denote
// a STAC interval. Its start/end columns may extend outside the non-null datetime range.
function statsMatch(stats = {}, bbox, time, cap, columns, partitionBBox) {
  if (finite(cap) && finite(stats["eo:cloud_cover"]?.min) && stats["eo:cloud_cover"].min > cap) return false;
  if (time && stats.datetime) {
    const d = stats.datetime;
    const intervalColumns = columns.includes("start_datetime") || columns.includes("end_datetime");
    if (!intervalColumns || d.nullCount === 0) {
      const lo = millis(d.min), hi = millis(d.max);
      if (finite(lo) && lo > time[1] || finite(hi) && hi < time[0]) return false;
    }
  }
  if (bbox) {
    const south = stats["bbox.ymin"]?.min, north = stats["bbox.ymax"]?.max;
    if (finite(south) && south > bbox[3] || finite(north) && north < bbox[1]) return false;
    const w = stats["bbox.xmin"], e = stats["bbox.xmax"];
    // When wrapped boxes might be mixed into a group, its min-west / max-east
    // are not a longitude hull. Such a group still benefits from latitude pruning.
    const unwrappedHull = partitionBBox && partitionBBox[0] <= partitionBBox[2] &&
      (partitionBBox[0] > -180 || partitionBBox[2] < 180);
    if (finite(w?.min) && finite(e?.max) &&
        (unwrappedHull || finite(w.max) && finite(e.min) && w.max <= e.min) &&
        lonSpans(bbox).every(([x, y]) => w.min > y || e.max < x)) return false;
  }
  return true;
}

// Preserve sub-millisecond digits in RFC 3339 strings across UTC offsets.
function timeKey(value) {
  const ms = millis(value);
  if (!Number.isSafeInteger(ms)) return null;
  const fraction = typeof value === "string" && value.match(/\.(\d+)(?:Z|[+-]\d\d:\d\d)$/i);
  const tail = fraction ? fraction[1].slice(3, 9).padEnd(6, "0") : "0";
  return BigInt(ms) * 1000000n + BigInt(tail);
}

// STAC properties are flattened into Parquet columns. Project sort keys even
// when they are absent from the query, then order the deduplicated result once.
function ordering(sortby = []) {
  const columns = new Set();
  const keys = sortby.map(({ field, direction }) => {
    if (!field || !["asc", "desc"].includes(direction)) throw new RangeError("Invalid STAC sort key");
    const path = field.split(".");
    const property = path[0] === "properties";
    if (property) path.shift();
    if (!path.length || path.some(part => !part)) throw new RangeError("Invalid STAC sort field");
    const top = !property && ["type", "id", "collection", "geometry", "bbox", "assets"].includes(path[0]);
    columns.add(path[0]);
    const time = !top && path.length === 1 && ["datetime", "start_datetime", "end_datetime", "created", "updated"].includes(path[0]);
    const read = row => {
      let value = top || Object.hasOwn(row, path[0]) ? row : row.properties;
      for (const part of path) value = value != null && Object.hasOwn(value, part) ? value[part] : undefined;
      return time && value != null ? timeKey(value) : value;
    };
    return { read, sign: direction === "asc" ? 1 : -1 };
  });
  // Preserve typed INT64 keys before stacValue converts them to JSON strings.
  const values = new WeakMap();
  const remember = (item, row) => values.set(item, keys.map(k => k.read(row)));
  const compare = (a, b) => {
    const left = values.get(a), right = values.get(b);
    for (const [i, { sign }] of keys.entries()) {
      const x = left[i], y = right[i];
      // Missing values sort last in both directions. Preserve file order on ties.
      if (x == null && y == null) continue;
      if (x == null) return 1;
      if (y == null) return -1;
      if (x < y) return -sign;
      if (x > y) return sign;
    }
    return 0;
  };
  return { columns, remember, compare: keys.length ? compare : null };
}

function queryPredicate(query) {
  const ops = {
    eq: (a, b) => a === b, neq: (a, b) => a !== b,
    lt: (a, b) => a < b, lte: (a, b) => a <= b, gt: (a, b) => a > b, gte: (a, b) => a >= b,
    in: (a, b) => Array.isArray(b) && b.includes(a),
  };
  const tests = [];
  for (const [key, conditions] of Object.entries(query ?? {})) {
    for (const [op, target] of Object.entries(conditions)) {
      if (!Object.hasOwn(ops, op)) throw new RangeError("Unsupported STAC query operator " + op);
      tests.push(item => item.properties[key] != null && ops[op](item.properties[key], target));
    }
  }
  return item => tests.every(test => test(item));
}

// Arrow INT64 fields arrive as bigint (including proj:epsg and file:size).
// Preserve JSON interoperability and exact integers too large for a JS number.
function stacValue(value) {
  if (typeof value === "bigint") {
    const number = Number(value);
    return Number.isSafeInteger(number) ? number : value.toString();
  }
  if (value instanceof Date) return value.toISOString();
  if (Array.isArray(value) || (ArrayBuffer.isView(value) && !(value instanceof DataView))) return Array.from(value, stacValue);
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, v]) => [key, stacValue(v)]));
  }
  return value;
}

function feature(row) {
  const { id, collection, bbox, geometry, assets, properties, type, "rg:headers": headers, ...flat } = row;
  if (typeof id !== "string" || !id) throw new TypeError("Invalid STAC row id");
  const props = stacValue({ ...properties, ...flat });
  return { type: "Feature", id, collection, bbox: bbox && !Array.isArray(bbox)
    ? [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax] : bbox, geometry, assets: stacValue(assets ?? {}), properties: props };
}

// A file is scoped to one search. All concurrently requested overlapping or adjacent
// slices are satisfied by a single absolute HTTP range; readers retain an AsyncBuffer API.
class PartitionFile {
  constructor(partition, fetchImpl, signal, requests) {
    this.url = partition.url;
    // Errors name a partition by origin + path at most, and a protected one not at all.
    this.label = diagnosticUrl(partition.url, requests?.isProtected?.(partition.url) ? "protected" : "public");
    this.noStore = Boolean(requests?.isProtected?.(partition.url));
    this.byteLength = partition.size;
    this.validator = partition.validator;
    this.fetchImpl = fetchImpl;
    this.signal = signal;
    this.queue = [];
  }
  slice(start, end = this.byteLength) {
    if (!natural(start) || !natural(end) || end < start || end > this.byteLength) {
      return Promise.reject(new RangeError("Parquet slice outside partition"));
    }
    if (start === end) return Promise.resolve(new ArrayBuffer(0));
    return new Promise((resolve, reject) => {
      if (!this.queue.length) queueMicrotask(() => this.flush());
      this.queue.push({ start, end, resolve, reject });
    });
  }
  flush() {
    const requests = this.queue.sort((a, b) => a.start - b.start);
    this.queue = [];
    let span;
    for (const request of requests) {
      if (!span || request.start > span.end) {
        if (span) this.read(span);
        span = { start: request.start, end: request.end, requests: [] };
      }
      span.end = Math.max(span.end, request.end);
      span.requests.push(request);
    }
    if (span) this.read(span);
  }
  async read({ start, end, requests }) {
    try {
      let response;
      try {
        response = await this.fetchImpl(this.url, { signal: this.signal, headers: { Range: `bytes=${start}-${end-1}` },
          ...(this.noStore ? { cache: "no-store" } : {}) });
      } catch (error) {
        throw catalogFailure(error, { kind: "parquet-range", method: "GET" });
      }
      const denied = classifyResponse(response);
      if (denied) {
        await response.body?.cancel().catch(() => {});
        throw catalogFailure(denied, { kind: "parquet-range", method: "GET" });
      }
      const expected = `bytes ${start}-${end-1}/${this.byteLength}`;
      if (!(response.status === 206 && response.headers.get("Content-Range") === expected ||
            response.status === 200 && start === 0 && end === this.byteLength)) {
        await response.body?.cancel().catch(() => {});
        throw new Error("Unexpected Parquet Content-Range on " + this.label);
      }
      const etag = response.headers.get("ETag"), modified = response.headers.get("Last-Modified");
      const validator = etag && !etag.startsWith("W/") ? etag : modified;
      if (this.validator && this.validator !== etag && this.validator !== modified) {
        await response.body?.cancel().catch(() => {});
        throw new Error("Parquet partition validator changed for " + this.label);
      }
      this.validator ??= validator;
      const bytes = await response.arrayBuffer();
      if (bytes.byteLength !== end - start) throw new Error("Truncated Parquet range");
      for (const req of requests) req.resolve(req.start === start && req.end === end
        ? bytes : bytes.slice(req.start - start, req.end - start));
    } catch (error) {
      for (const req of requests) req.reject(error);
    }
  }
}

function checkFooter(footer) {
  if (!Array.isArray(footer?.columns) || !footer.columns.includes("id") || !Array.isArray(footer.rowGroups)) {
    throw new Error("Invalid STAC Parquet footer");
  }
  let last = 0;
  for (const { rowStart, rowEnd } of footer.rowGroups) {
    if (!natural(rowEnd) || rowStart !== last || rowEnd < rowStart) throw new Error("Invalid Parquet row groups");
    last = rowEnd;
  }
}

function windows(group, pages, matches) {
  let cursor = group.rowStart;
  const keep = [];
  for (const page of pages ?? [group]) {
    if (page.rowStart !== cursor || !natural(page.rowEnd) || page.rowEnd < cursor || page.rowEnd > group.rowEnd) {
      throw new Error("Invalid Parquet page index");
    }
    cursor = page.rowEnd;
    if (page.rowEnd > page.rowStart && matches(page.stats)) {
      if (keep.at(-1)?.rowEnd === page.rowStart) keep.at(-1).rowEnd = page.rowEnd;
      else keep.push({ rowStart: page.rowStart, rowEnd: page.rowEnd });
    }
  }
  if (cursor !== group.rowEnd) throw new Error("Incomplete Parquet page index");
  return keep;
}

const DEFAULT_FOOTER_TAIL_BYTES = 64 * 1024;
const DEFAULT_CONCURRENCY = 4;

function abortReason(signal) {
  return signal?.reason !== undefined
    ? signal.reason
    : Object.assign(new Error("The operation was aborted."), { name: "AbortError" });
}

function raceAbort(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) {
    Promise.resolve(promise).catch(() => {});
    return Promise.reject(abortReason(signal));
  }
  let onAbort;
  const aborted = new Promise((_, reject) => {
    onAbort = () => reject(abortReason(signal));
    signal.addEventListener("abort", onAbort, { once: true });
  });
  return Promise.race([Promise.resolve(promise), aborted]).finally(() => {
    signal.removeEventListener("abort", onAbort);
  });
}

export class GeoParquetBackend {
  constructor({
    manifest,
    reader,
    fetchImpl = fetch,
    fallbackBackend,
    installHeaderPack,
    packTrust = "verified",
    footerTailBytes = DEFAULT_FOOTER_TAIL_BYTES,
    concurrency = DEFAULT_CONCURRENCY,
    requests,
  }) {
    if (requests?.closed) throw Object.assign(new Error("RequestContext is closed"), { name: "RequestContextClosedError" });
    // A bound access scope: closing it clears the footer cache, aborts searches and refuses new ones.
    this.requests = requests ?? null;
    this._requestsOff = requests?.onClose?.(() => this.footers.clear()) ?? null;
    this.manifest = manifest;
    this.reader = reader;
    // Protected manifests and partitions get their route's headers, credentials and signatures
    // (and the shared 401/403 refresh) from the scope; any other URL goes to `fetchImpl` as is.
    this.fetchImpl = requests?.fetcher ? requests.fetcher("parquet-range", fetchImpl) : fetchImpl;
    this.manifestFetch = requests?.fetcher ? requests.fetcher("parquet-manifest", fetchImpl) : fetchImpl;
    this.fallbackBackend = fallbackBackend;
    this.install = installHeaderPack;
    this.trust = packTrust;
    this.footerTailBytes = Number.isSafeInteger(footerTailBytes) && footerTailBytes >= 8
      ? footerTailBytes : DEFAULT_FOOTER_TAIL_BYTES;
    this.concurrency = Number.isSafeInteger(concurrency) && concurrency >= 1
      ? concurrency : DEFAULT_CONCURRENCY;
    this.footers = new Map();
  }

  async partitions(signal) {
    signal?.throwIfAborted();
    if (typeof this.manifest !== "string") return this.manifest.partitions;
    const noStore = Boolean(this.requests?.isProtected?.(this.manifest));
    let response;
    try {
      response = await raceAbort(this.manifestFetch(this.manifest, { signal, ...(noStore ? { cache: "no-store" } : {}) }), signal);
    } catch (error) {
      throw catalogFailure(error, { kind: "parquet-manifest", method: "GET" });
    }
    signal?.throwIfAborted();
    if (!response.ok) {
      throw httpFailure("Cannot load partition manifest: HTTP " + response.status, response.status, { kind: "parquet-manifest", method: "GET" });
    }
    const base = response.url || new URL(this.manifest, globalThis.location?.href).href;
    const { partitions } = await raceAbort(response.json(), signal);
    signal?.throwIfAborted();
    return partitions.map(p => ({ ...p, url: new URL(p.url, base).href }));
  }

  async footer(file, reader, signal = file.signal) {
    signal?.throwIfAborted();
    const cached = this.footers.get(file.url);
    const hit = () => file.validator && cached?.validator === file.validator && cached.size === file.byteLength;
    if (hit()) return cached.footer;
    // When a cached entry exists without a manifest validator, recheck only the 8-byte trailer
    // to confirm the ETag/Last-Modified before downloading a larger tail window.
    const revalidating = Boolean(cached && cached.size === file.byteLength && !file.validator);
    const tailStart = revalidating
      ? file.byteLength - 8
      : Math.max(4, file.byteLength - this.footerTailBytes);
    const tail = new Uint8Array(await raceAbort(file.slice(tailStart, file.byteLength), signal));
    signal?.throwIfAborted();
    const view = new DataView(tail.buffer, tail.byteOffset + tail.byteLength - 8, 8);
    const length = view.getUint32(0, true);
    if (view.getUint32(4, true) !== 0x31524150 || !length || length > file.byteLength - 12 || length > 64 * 1024 * 1024) {
      throw new Error("Invalid Parquet footer trailer");
    }
    if (hit()) return cached.footer;
    const footerStart = file.byteLength - length - 8;
    let footerBytes;
    if (footerStart >= tailStart) {
      footerBytes = tail.slice(footerStart - tailStart);
    } else {
      const prefix = new Uint8Array(await raceAbort(file.slice(footerStart, tailStart), signal));
      signal?.throwIfAborted();
      footerBytes = new Uint8Array(length + 8);
      footerBytes.set(prefix, 0);
      footerBytes.set(tail, prefix.byteLength);
    }
    const footer = await raceAbort(reader.readFooter(footerBytes), signal);
    signal?.throwIfAborted();
    checkFooter(footer);
    signal?.throwIfAborted();
    if (file.validator && !this.requests?.closed) this.footers.set(file.url, { validator: file.validator, size: file.byteLength, footer });
    return footer;
  }

  async readPartition(part, reader, req, time, cap, local, predicate, sort, wantHeaders, signal) {
    signal?.throwIfAborted();
    const file = new PartitionFile(part, this.fetchImpl, signal, this.requests);
    if (!natural(part.size) || part.size < 12) throw new RangeError("Invalid Parquet partition size");
    const footer = await this.footer(file, reader, signal);
    signal?.throwIfAborted();
    const columns = footer.columns.filter(name => baseColumns.has(name) || sort.columns.has(name) || name.startsWith("proj:") ||
      Object.hasOwn(req.query ?? {}, name) || (name === "rg:headers" && wantHeaders));
    const matches = stats => statsMatch(stats, req.bbox, time, cap, footer.columns, part.bbox);
    const indexColumns = [...(req.bbox ? ["bbox.xmin", "bbox.ymin", "bbox.xmax", "bbox.ymax"] : []),
      ...(time ? ["datetime"] : []), ...(finite(cap) ? ["eo:cloud_cover"] : [])];
    const matched = [];
    for (const group of footer.rowGroups) {
      signal?.throwIfAborted();
      if (!matches(group.stats)) continue;
      const pages = indexColumns.length && reader.readPageIndex
        ? await raceAbort(reader.readPageIndex(file, footer, group, indexColumns), signal)
        : undefined;
      signal?.throwIfAborted();
      for (const window of windows(group, pages, matches)) {
        signal?.throwIfAborted();
        const rows = await raceAbort(reader.readRows(file, footer, window, columns), signal);
        signal?.throwIfAborted();
        if (!Array.isArray(rows) || rows.length !== window.rowEnd - window.rowStart) {
          throw new Error("Incomplete Parquet row window");
        }
        for (const row of rows) {
          const item = feature(row);
          if (req.ids && !req.ids.includes(item.id) || req.collections?.length && !req.collections.includes(item.collection) ||
              !local(item) || !predicate(item)) continue;
          matched.push({ key: JSON.stringify([item.collection, item.id]), item, row });
        }
      }
    }
    return matched;
  }

  async search(req, opts = {}) {
    if (this.requests?.closed) throw Object.assign(new Error("RequestContext is closed"), { name: "RequestContextClosedError" });
    const signal = scopedSignal(opts.timeoutMs > 0 && Number.isFinite(opts.timeoutMs)
      ? AbortSignal.any([...(opts.signal ? [opts.signal] : []), AbortSignal.timeout(opts.timeoutMs)]) : opts.signal, this.requests);
    signal?.throwIfAborted();
    const scopeMeta = this.requests ? [{ scopeId: this.requests.scopeId }] : [];
    if (req.intersects) {
      if (this.fallbackBackend) return this.fallbackBackend.search(req, { ...opts, signal });
      throw new RangeError("GeoParquet searches support bbox spatial queries");
    }
    // Partition and row-group times are whole milliseconds; `local` compares the rest.
    const time = req.datetime ? parseDatetimeInterval(req.datetime)?.map(Math.floor) : null;
    const cap = req.query?.["eo:cloud_cover"]?.lte;
    const local = stacRowMatcher(req.bbox, req.datetime, finite(cap) ? cap : undefined);
    const predicate = queryPredicate(req.query);
    const sort = ordering(req.sortby);
    const items = new Map(), headers = [];
    const install = opts.installHeaderPack ?? this.install;
    try {
      const matchedPartitions = (await this.partitions(signal)).filter(part => partitionMatches(part, req.bbox, time));
      if (matchedPartitions.length) {
        const reader = this.reader ??= await raceAbort(hyparquetReader(), signal);
        signal?.throwIfAborted();
        const results = new Array(matchedPartitions.length);
        const searchAbort = new AbortController();
        const workerSignal = signal ? AbortSignal.any([signal, searchAbort.signal]) : searchAbort.signal;
        let nextIdx = 0;
        const worker = async () => {
          try {
            while (nextIdx < matchedPartitions.length) {
              workerSignal.throwIfAborted();
              const idx = nextIdx++;
              results[idx] = await this.readPartition(
                matchedPartitions[idx], reader, req, time, cap, local, predicate, sort, Boolean(install), workerSignal,
              );
            }
          } catch (error) {
            if (!searchAbort.signal.aborted) searchAbort.abort(error);
            throw error;
          }
        };
        const workerCount = Math.min(this.concurrency, matchedPartitions.length);
        await Promise.all(Array.from({ length: workerCount }, worker));
        for (const partMatches of results) {
          for (const { key, item, row } of partMatches) {
            if (items.has(key)) continue;
            if (sort.compare) sort.remember(item, row);
            items.set(key, item);
            if (install && row["rg:headers"]) headers.push([item, row["rg:headers"]]);
          }
        }
      }
    } catch (error) {
      signal?.throwIfAborted();
      if (this.fallbackBackend && !isDenial(error)) return this.fallbackBackend.search(req, { ...opts, signal });
      throw error;
    }
    signal?.throwIfAborted();
    for (const [item, payloads] of headers) {
      signal?.throwIfAborted();
      for (const [assetKey, value] of Object.entries(payloads)) {
        signal?.throwIfAborted();
        const bytes = embeddedHeaderPack(item, assetKey, value);
        if (bytes) {
          await raceAbort(install(bytes, opts.packTrust ?? this.trust, ...scopeMeta), signal);
          signal?.throwIfAborted();
        }
      }
    }
    signal?.throwIfAborted();
    const features = Array.from(items.values());
    if (sort.compare) features.sort(sort.compare);
    return { type: "FeatureCollection", features, complete: true, numberMatched: features.length, numberReturned: features.length };
  }
}

async function hyparquetReader() {
  const { parquetMetadata, parquetSchema, parquetReadObjects, readColumnIndex, readOffsetIndex } = await import("hyparquet");
  return {
    readFooter(bytes) {
      const metadata = parquetMetadata(bytes);
      const leaves = metadata.schema.filter(s => s.type);
      const fields = parquetSchema(metadata).children.map(child => child.element);
      const geometry = fields.find(field => field.name === "geometry");
      // STAC-GeoParquet encodes geometry as WKB. Some writers omit the optional
      // GeoParquet schema key, leaving only the BYTE_ARRAY physical type.
      if (geometry?.type === "BYTE_ARRAY" && !geometry.logical_type && !geometry.converted_type) {
        geometry.logical_type = { type: "GEOMETRY" };
      }
      const columns = fields.map(field => field.name);
      let rowEnd = 0;
      const rowGroups = metadata.row_groups.map(group => {
        const rowStart = rowEnd;
        rowEnd += Number(group.num_rows);
        const stats = {}, chunks = new Map();
        for (const [i, chunk] of group.columns.entries()) {
          if (chunk.file_path || !chunk.meta_data) throw new Error("Unsupported external or encrypted Parquet column");
          const name = chunk.meta_data.path_in_schema.join(".");
          const raw = chunk.meta_data.statistics;
          if (raw) stats[name] = { min: raw.min_value ?? raw.min, max: raw.max_value ?? raw.max,
            nullCount: raw.null_count === undefined ? undefined : Number(raw.null_count) };
          chunks.set(name, { chunk, leaf: leaves[i] });
        }
        return { rowStart, rowEnd, stats, chunks };
      });
      return { metadata, columns, rowGroups };
    },
    async readPageIndex(file, footer, group, names) {
      const read = async (offset, length) => ({ view: new DataView(await file.slice(Number(offset), Number(offset) + length)), offset: 0 });
      const indexes = await Promise.all(names.map(async name => {
        const info = group.chunks.get(name);
        if (!info?.chunk.column_index_length || !info.chunk.offset_index_length) return undefined;
        const { chunk, leaf } = info;
        const [ci, oi] = await Promise.all([read(chunk.column_index_offset, chunk.column_index_length),
          read(chunk.offset_index_offset, chunk.offset_index_length)]);
        const column = readColumnIndex(ci, leaf);
        const starts = readOffsetIndex(oi).page_locations.map(p => group.rowStart + Number(p.first_row_index));
        if (!starts.length || starts[0] !== group.rowStart || column.min_values.length !== starts.length ||
            column.max_values.length !== starts.length || starts.some((s, i) => !natural(s) ||
              s >= group.rowEnd || (i && s <= starts[i-1]))) throw new Error("Invalid Parquet page offsets");
        return { name, starts, column, i: 0 };
      }));
      const active = indexes.filter(Boolean);
      if (!active.length) return undefined;
      // Different columns generally split at different rows. Partition at the union of
      // page boundaries, and use only statistics known to cover the entire row window.
      const bounds = [...new Set([...active.flatMap(index => index.starts), group.rowEnd])].sort((a,b) => a-b);
      return bounds.slice(0,-1).map((rowStart, i) => {
        const stats = {};
        for (const index of active) {
          if (index.starts[index.i + 1] === rowStart) index.i++;
          const j = index.i, c = index.column;
          if (!c.null_pages[j]) stats[index.name] = { min: c.min_values[j], max: c.max_values[j],
            nullCount: c.null_counts ? Number(c.null_counts[j]) : undefined };
        }
        return { rowStart, rowEnd: bounds[i+1], stats };
      });
    },
    readRows(file, footer, { rowStart, rowEnd }, columns) {
      return parquetReadObjects({ file, metadata: footer.metadata, columns, rowStart, rowEnd, utf8: false, useOffsetIndex: true });
    },
  };
}
