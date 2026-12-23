// Host side of the rg-wasm ABI (see crates/rg-wasm/src/lib.rs and crates/rg-session/src/wire.rs).
//
// Control plane: every command is one `rg_command` call carrying a little-endian binary
// `Cmd`; every poll is one `rg_poll` call returning a tagged binary `PollRecord`.
// Data plane (called directly on the exports): rg_alloc / rg_free, rg_engine_new / free,
// rg_ingest_bytes, rg_release_frag, rg_fragment_ptr / len, rg_view_ptr / len.
//
// Resident analytics: a `residentAnalytics` (8) record asks for rows of a committed native
// texture (`record.request = [tile, firstRow, rows, width]`) when the submit opted in with
// `residentAnalytics: true`; answer with `abi.supplyResidentAnalytics(query, tile, y, words)`.
//
// Fragment ownership: an `emit` (2) or `strip` (7) record hands out one pooled buffer named
// by `record.token`. Read it with `abi.fragmentPtr(token)` (length: `record.len`) and call `abi.releaseFrag(token)`
// exactly once (also on upload errors and for records of superseded queries); an unreleased
// fragment stays pinned in the engine until the engine is freed.

import {mercator3857ToLonLat} from "../geo/mercator.js";

export const ABI_VERSION = 6;
export const POLL = {
  analysisDone: 24, fetchWhole: 25,
  idle: 0, fetch: 1, emit: 2, done: 3, yield: 4, cancel: 5, view: 6, strip: 7,
  readCredit: 21, seriesSample: 20, provisionalStretch: 19, decodeFetch: 16, externalDecode: 17, extendDecode: 18,
  overviewBegin: 23, overviewBatchReady: 22, residentAnalytics: 8, gpuLayer: 9, nativeBandStrip: 10, failed: -1, gridMismatch: -2, gpuBudget: -5,
};

const OUT_CAP = 1 << 16;
const enc = new TextEncoder();
const dec = new TextDecoder();

export class AbiError extends Error {
  constructor(message, code) {
    super(message);
    this.name = "AbiError";
    this.code = code;
  }
}

/** Growable little-endian writer for command bytes. */
class Writer {
  constructor() {
    this.buf = new Uint8Array(256);
    this.dv = new DataView(this.buf.buffer);
    this.at = 0;
  }
  need(n) {
    if (this.at + n <= this.buf.length) return;
    const next = new Uint8Array(Math.max(this.buf.length * 2, this.at + n));
    next.set(this.buf);
    this.buf = next;
    this.dv = new DataView(next.buffer);
  }
  u32(v) { this.need(4); this.dv.setUint32(this.at, v >>> 0, true); this.at += 4; return this; }
  u64(v) { this.need(8); this.dv.setBigUint64(this.at, BigInt(v), true); this.at += 8; return this; }
  f32(v) { this.need(4); this.dv.setFloat32(this.at, v, true); this.at += 4; return this; }
  f64(v) { this.need(8); this.dv.setFloat64(this.at, v, true); this.at += 8; return this; }
  bool(v) { return this.u32(v ? 1 : 0); }
  bytes(v) {
    const b = v instanceof Uint8Array ? v : new Uint8Array(v.buffer ?? v, v.byteOffset ?? 0, v.byteLength);
    this.u32(b.length);
    this.need(b.length);
    this.buf.set(b, this.at);
    this.at += b.length;
    return this;
  }
  str(s) { return this.bytes(enc.encode(s)); }
  words(a) { this.u32(a.length); for (const w of a) this.u32(w); return this; }
  /** Count-prefixed words copied in bulk (WebAssembly memory is little-endian, as are typed arrays here). */
  wordArray(a) {
    this.u32(a.length);
    this.need(4 * a.length);
    this.buf.set(new Uint8Array(a.buffer, a.byteOffset, 4 * a.length), this.at);
    this.at += 4 * a.length;
    return this;
  }
  optWords(a) { return a ? this.bool(true).words(a) : this.bool(false); }
  pairs(flat) { this.u32(flat.length / 2); for (const w of flat) this.u32(w); return this; }
  f64s(a) { for (const v of a) this.f64(v); return this; }
  u32s(a) { for (const v of a) this.u32(v); return this; }
  out() { return this.buf.subarray(0, this.at); }
}

const cmd = (op) => new Writer().u32(op);

// Submit payloads by kind (field order = `decode_submit` in wire.rs). `bindings` is a flat
// [source, band, source, band, ...] array. Native submits carry no resident-tile list: Rust's
// residency ledger is the single source of truth for what the renderer holds.
export const SUBMIT = {
  singleBand: (w, a) => w.u32(0).u32(a.source).u32(a.ifd).u32(a.band).u32s(a.window)
    .f32(a.vmin).f32(a.vmax).u32(a.ramp),
  ir: (w, a) => w.u32(1).optWords(a.sources ?? null).u32(a.numInputs).u32(a.ifd).u32s(a.window)
    .f32(a.vmin).f32(a.vmax).u32(a.ramp).bytes(a.ir),
  ndvi: (w, a) => w.u32(2).u32(a.srcA).u32(a.srcB).u32(a.ifd).u32s(a.window)
    .f32(a.vmin).f32(a.vmax).u32(a.ramp),
  viewport: (w, a) => w.u32(3).words(a.sources).optWords(a.bands ?? null).f64s(a.bounds)
    .u32(a.width).u32(a.height).u32(a.resample).f32(a.vmin).f32(a.vmax).u32(a.ramp).bytes(a.ir),
  xyzTile: (w, a) => w.u32(4).words(a.sources).u32(a.z).u32(a.x).u32(a.y).bool(a.tmsFlip)
    .u32(a.tileSize).u32(a.resample).f32(a.vmin).f32(a.vmax).u32(a.ramp).bytes(a.ir),
  viewportRgb: (w, a) => w.u32(5).pairs(a.bindings).f64s(a.bounds).u32(a.width).u32(a.height)
    .u32(a.resample).bytes(a.ir[0]).bytes(a.ir[1]).bytes(a.ir[2])
    .f32(a.vmin).f32(a.vmax).f32(a.gamma),
  nativeCamera: (w, a) => w.u32(6).pairs(a.bindings).f64s(a.bounds).u32(a.width).u32(a.height)
    .bytes(a.ir),
  nativeCameraRgb: (w, a) => w.u32(7).pairs(a.bindings).f64s(a.bounds).u32(a.width).u32(a.height)
    .bytes(a.ir[0]).bytes(a.ir[1]).bytes(a.ir[2]).f32(a.vmin).f32(a.vmax).f32(a.gamma),
  pixelCamera: (w, a) => w.u32(14).pairs(a.bindings).f64s(a.bounds).u32(a.width).u32(a.height)
    .bytes(a.ir),
  nativeMosaic: (w, a) => mosaicSubmit(w,a,false),
  nativeMosaicRgb: (w, a) => mosaicSubmit(w,a,true),
  analysis: (w, a) => {
    w.u32(13).pairs(a.bindings).bytes(a.ir);
    if (a.operation && a.operation !== "zonal") {
      const tag = ["zonal","contours","isobands","polygonize"].indexOf(a.operation);
      if (tag < 1) throw new RangeError("Unknown vector operation");
      const levels = a.levels ?? a.breaks ?? [];
      w.u32(1).f64s(a.bounds).u32(a.width).u32(a.height).u32(a.resample)
        .u32(tag).u32(levels.length).f64s(levels);
      return a.output === "mvt"
        ? w.u32(1).str(a.layer ?? (tag === 3 ? "classes" : a.operation))
          .f64s(a.tileBounds ?? a.bounds).u32(a.extent ?? 4096).u32(a.buffer ?? 64)
        : w.u32(0);
    }
    return w.u32(0).u32(a.ifd).u32(0).u32(a.crs).u32(a.weighting)
    .words(a.polygonEnds).words(a.ringEnds).u32(a.coordinates.length).f64s(a.coordinates)
    .u32(a.quantiles.length).f64s(a.quantiles);
  },
  pointSeries: (w,a) => w.u32(11).pairs(a.bindings).optWords(a.counts).u32(a.nScenes)
    .f64(a.x).f64(a.y).u32(a.level).bytes(a.ir),
  composite: (w,a) => {
    mosaicSubmit(w,a,false,12);
    w.u32(a.op);
    if (a.op === 7) w.f32(a.q);
    w.bool(!!a.keyIr);
    if (a.keyIr) w.bytes(a.keyIr);
    w.bool(a.maximize ?? true).u32(a.grid ?? 0);
  },
  probe: (w, a) => w.u32(9).words(a.sources),
};

function mosaicSubmit(w,a,rgb,kind = rgb ? 10 : 8) {
    w.u32(kind).pairs(a.bindings).optWords(a.counts ?? null).u32(a.nScenes);
    if (a.envelopes) w.bool(true).u32(a.envelopes.length / 4).f64s(a.envelopes);
    else w.bool(false);
    w.f64s(a.bounds).u32(a.width).u32(a.height);
    return rgb ? w.bytes(a.ir[0]).bytes(a.ir[1]).bytes(a.ir[2]).f32(a.vmin).f32(a.vmax).f32(a.gamma) : w.bytes(a.ir);
}

/** Event records `{ tag, view }` from a reply buffer (`view` is a DataView over the body). */
function parseEvents(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const events = [];
  for (let at = 0; at < u8.length;) {
    const tag = dv.getUint32(at, true), len = dv.getUint32(at + 4, true);
    events.push({ tag, view: new DataView(u8.buffer, u8.byteOffset + at + 8, len), len });
    at += 8 + len;
  }
  return events;
}

const EV = {
  submitted: 1, terminal: 2, inspected: 3, source: 16, origin: 17, url: 18, limits: 19,
  sourceBounds: 20, nativeStats: 21, arena: 22, completedTiles: 23, sketchSummary: 24,
  sketchRebin: 25, rampLut: 26, foregroundBytes: 27, earlyStop: 28, timeline: 29,
  residentStats: 30, manifestAck: 33, pagePoolStats: 34, readCredit: 35, prefetchStats: 37,
};

const OUTCOMES = ["done", "failed", "superseded", "cancelled"];

/** `Event::Terminal` body: query, kind (0 render, 1 probe, 2 analysis), outcome, `by`, error code. */
export function decodeTerminal(view) {
  const u32 = (i) => view.getUint32(4 * i, true);
  return { query: u32(0), kind: ["render", "probe", "analysis"][u32(1)], outcome: OUTCOMES[u32(2)], by: u32(3) || null, code: u32(4) };
}

/** rg_inspect_timeseries payload, also embedded in the terminal poll record. */
export function decodeSeries(view, at = 0) {
  const count = view.getUint32(at, true);
  if (count > 1024 || view.getUint32(at + 4, true) !== 0 || at + 8 + 64 * count > view.byteLength) {
    throw new RangeError("Malformed series reply");
  }
  const statuses = ["ok", "nodata", "outside", "sparse", "not-resident", "error"];
  return Array.from({length: count}, (_, i) => {
    const field = j => view.getFloat64(at + 8 + i * 64 + j * 8, true);
    return { scene:field(0), valid:!!field(1), value:field(2), raw:field(3),
      ifd:field(4), srcX:field(5), srcY:field(6), status:statuses[field(7)] };
  });
}

// Counts and cumulative end offsets precede packed EPSG:3857 XY pairs.
// Each feature groups every part of one threshold, interval or class.
function decodeGeometry(dv) {
  const invalid = () => { throw new RangeError("Invalid analysis geometry"); };
  let pos = 88;
  const word = () => { pos += 4; return dv.getUint32(pos - 4, true); };
  const number = () => {
    pos += 8;
    const n = dv.getFloat64(pos - 8, true);
    if (!Number.isFinite(n)) invalid();
    return n;
  };
  const tag = word(), count = word(), parts = word(), rings = word(), points = word();
  if (tag < 1 || tag > 3 || count > parts || parts > rings || rings > points || points > 250000 ||
      pos + count * (tag === 2 ? 16 : 8) + (count + parts + rings) * 4 + points * 16 !== dv.byteLength) invalid();
  const properties = Array.from({length:count}, () => {
    if (tag === 1) return {level:number()};
    if (tag === 2) return {lower:number(),upper:number()};
    const value = Number(dv.getBigInt64(pos, true));
    pos += 8;
    if (!Number.isSafeInteger(value)) throw new RangeError("Class exceeds safe JS integer range");
    return {class:value};
  });
  const offsets = (size, total) => {
    let prev = 0;
    const ends = Array.from({length:size}, () => {
      const end = word();
      if (end <= prev || end > total) invalid();
      return prev = end;
    });
    if (prev !== total) invalid();
    return ends;
  };
  const featureEnds = offsets(count, parts), partEnds = offsets(parts, rings), ringEnds = offsets(rings, points);
  let part = 0, ring = 0, point = 0;
  const features = properties.map((props, i) => {
    const coordinates = [];
    while (part < featureEnds[i]) {
      const paths = [];
      while (ring < partEnds[part]) {
        const line = [];
        while (point < ringEnds[ring]) {
          line.push(mercator3857ToLonLat(number(), number()));
          point++;
        }
        if (line.length < (tag === 1 ? 2 : 4)) invalid();
        paths.push(line);
        ring++;
      }
      if (tag === 1 && paths.length !== 1) invalid();
      coordinates.push(tag === 1 ? paths[0] : paths);
      part++;
    }
    const type = tag === 1 ? "MultiLineString" : "MultiPolygon";
    return {type:"Feature", id:i+1, properties:props, geometry:{type, coordinates}};
  });
  return {type:"FeatureCollection", features};
}

/**
 * Message for a failed `rg_command`. Only `ERR_REJECTED` (-1), `ERR_BAD_COMMAND` (-2) and
 * `ERR_BAD_ARGS` (-4) write a NUL-terminated message; every other code (notably
 * `ERR_OUT_TOO_SMALL`, -3) leaves the reused output buffer untouched, so it is never decoded.
 */
export function commandErrorText(buf, code) {
  if (code === -3) return "ABI output buffer too small";
  if (code !== -1 && code !== -2 && code !== -4) return `ABI command failed (${code})`;
  const end = buf.indexOf(0);
  return dec.decode(end < 0 ? new Uint8Array(0) : buf.subarray(0, end));
}

/** Decode one binary `PollRecord` (layout in crates/rg-session/src/record.rs). */
export function decodePoll(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const code = dv.getInt32(0, true);
  const rec = { code, query: dv.getUint32(4, true) };
  const u32 = (o) => dv.getUint32(16 + o, true);
  const u64 = (o) => dv.getBigUint64(16 + o, true);
  const counters = () => ({
    bytesMeta: Number(u64(0)), bytesBlocks: Number(u64(8)), totalPlannedBytes: Number(u64(16)),
    firstEmitBlockBytes: Number(u64(24)), unitsEmitted: Number(u64(32)),
    blocksFetched: Number(u64(40)), httpBlockFetches: Number(u64(48)),
    peakArenaBytes: Number(u64(56)),
  });
  switch (code) {
    case POLL.analysisDone: {
      const bytes = u32(68);
      const kind = u32(64);
      if (kind === 1 || kind === 2) {
        const padded = Math.ceil(bytes / 8) * 8;
        if (!bytes || bytes > 16 * 1024 * 1024 || dv.getUint32(8,true) !== padded + 72 ||
            dv.byteLength !== padded + 88 || u8.subarray(88 + bytes).some(Boolean)) throw new RangeError("Invalid vector record");
        rec.stats = counters();
        // Never transfer a view into WASM memory.
        rec.result = kind === 2 ? new Uint8Array(u8.subarray(88, 88 + bytes))
          : decodeGeometry(new DataView(u8.buffer, u8.byteOffset, 88 + bytes));
        break;
      }
      if (kind !== 0 || bytes < 80 || bytes > 80 + 8 * 65536 || bytes % 8 || dv.getUint32(8, true) !== bytes + 72 ||
          dv.byteLength !== bytes + 88) throw new RangeError("Invalid zonal statistics record");
      rec.stats = counters();
      const field = i => {
        const v = dv.getFloat64(88 + 8*i, true);
        return Number.isNaN(v) ? null : v;
      };
      rec.result = {
        min: field(0), max: field(1), mean: field(2), std: field(3), sum: field(4), count: field(5),
        areaM2: field(6), validPixels: field(7), maskedPixels: field(8), validPercent: field(9),
        quantiles: Array.from({length: bytes/8 - 10}, (_, i) => field(i + 10)),
      };
      break;
    }
    case POLL.overviewBatchReady:
      Object.assign(rec, {seq:u32(0), last:Boolean(u32(4)), gpuBytes:Number(u64(8))});
      break;
    case POLL.readCredit:
      Object.assign(rec, {fetchId: u64(0), bytes: u32(8)});
      break;
    case POLL.seriesSample:
      [rec.sample] = decodeSeries(dv,16);
      break;
    case POLL.provisionalStretch:
      Object.assign(rec, { p02: dv.getFloat32(16, true), p98: dv.getFloat32(20, true), approx: "block-footprint" });
      break;
    case POLL.decodeFetch:
      Object.assign(rec, { worker: u32(0), epoch: u32(4), fetchId: u64(8), len: Number(u64(16)) });
      break;
    case POLL.externalDecode:
      Object.assign(rec, { epoch: u32(0), key: [u32(4), u32(8), u32(12)], gen: u32(16), len: Number(u64(24)) });
      break;
    case POLL.extendDecode:
      Object.assign(rec, { worker: u32(0), epoch: u32(4), key: [u32(8), u32(12), u32(16)], gen: u32(20), stopRow: u32(24) });
      break;
    case POLL.fetchWhole:
      rec.mode = "whole";
      // Same payload as the legacy range/HEAD record.
      // fall through
    case POLL.fetch:
      Object.assign(rec, { fetchId: u64(0), offset: u64(8), len: u64(16), source: u32(24), class: u32(28) ? "speculative" : "foreground" });
      break;
    case POLL.cancel:
      rec.fetchId = u64(0);
      break;
    case POLL.emit:
      Object.assign(rec, {
        rect: [u32(0), u32(4), u32(8), u32(12)], format: u32(16), token: u64(24), len: Number(u64(32)),
      });
      break;
    case POLL.strip:
      Object.assign(rec, {
        // [query, tile_id, ifd, tx, ty, row_start, row_count, tile_w, tile_h, format]
        desc: [rec.query, ...Array.from({ length: 10 }, (_, i) => u32(4 * i))],
        token: u64(40), len: Number(u64(48)),
      });
      break;
    case POLL.nativeBandStrip:
      Object.assign(rec, {tileId:u32(0), ifd:u32(4), tx:u32(8), ty:u32(12), rowStart:u32(16), rowCount:u32(20),
        tileWidth:u32(24), tileHeight:u32(28), dtype:u32(32), poolId:u32(36), token:u64(40), len:Number(u64(48))});
      break;
    case POLL.gpuLayer:
    case POLL.view:
      rec.len = Number(u64(0));
      break;
    case POLL.residentAnalytics:
      // [tile, first row, rows, width] of a committed texture to reduce for analytics.
      rec.request = [u32(0), u32(4), u32(8), u32(12)];
      if (dv.getUint32(8, true) === 32) rec.address = [u32(16), u32(20), u32(24), u32(28)];
      break;
    case POLL.done: {
      const end = dv.getUint32(8, true);
      if (16 + end > dv.byteLength || end < 72) throw new RangeError("Truncated Done record");
      const n = u32(68);
      const tail = 84 + n * 4;
      if (end < tail) throw new RangeError("Truncated Done record");
      rec.stats = { ...counters(), resolvedIfd: u32(64) };
      rec.stats.decodePaths = { nativeJpeg:u32(72+n*4), zuneJpeg:u32(76+n*4), nativeFallbacks:u32(80+n*4) };
      rec.stats.keyFirstValueBlocksSkipped = 0;
      rec.stats.keyFirstBytesSaved = 0;
      if (end >= tail + 8) {
        const samples = decodeSeries(new DataView(dv.buffer, dv.byteOffset + 16 + tail, end - tail), 0);
        const ext = tail + 8 + samples.length * 64;
        if (end >= ext + 16) {
          rec.stats.keyFirstValueBlocksSkipped = Number(u64(ext));
          rec.stats.keyFirstBytesSaved = Number(u64(ext + 8));
        }
        if (samples.length || end < ext + 16) rec.series = samples;
      }
      rec.histogram = Array.from({ length: n }, (_, i) => u32(72 + 4 * i));
      break;
    }
    case POLL.failed:
    case POLL.gridMismatch:
    case POLL.gpuBudget:
      rec.message = dec.decode(new Uint8Array(u8.buffer, u8.byteOffset + 20, u32(0)));
      break;
    default:
      break;
  }
  return rec;
}

/**
 * Typed wrapper over the wasm exports. Exports are looked up per call (hosts and tests may
 * wrap them), memory views are created after each call (the call may grow memory).
 */
export class Abi {
  constructor(exports, handle = 0) {
    this.x = exports;
    this.handle = handle;
    /** Called for every `Event::Terminal` a command returns (see `decodeTerminal`). */
    this.onTerminal = null;
    this.inCap = 4096;
    this.inPtr = exports.rg_alloc(this.inCap);
    this.outCap = OUT_CAP;
    this.outPtr = exports.rg_alloc(OUT_CAP);
    if (!this.inPtr || !this.outPtr) {
      if (this.inPtr) exports.rg_free(this.inPtr, this.inCap);
      if (this.outPtr) exports.rg_free(this.outPtr, this.outCap);
      throw new Error("WASM scratch allocation failed");
    }
  }

  get memory() { return this.x.memory; }
  get supportsStencils() { return Boolean(this.x.rg_analysis_features?.() & 4); }
  get supportsContours() { return Boolean(this.x.rg_analysis_features?.() & 2); }
  get supportsZonalStats() { return Boolean(this.x.rg_analysis_features?.() & 1); }
  get supportsPixelGrid() { return Boolean(this.x.rg_target_capabilities?.() & 2); }
  get supportsResidentLane() { return typeof this.x.rg_resident_lane === "function"; }

  /** Run one command; returns the parsed event records or throws `AbiError`. */
  run(writer) {
    const bytes = writer.out();
    if (bytes.length > this.inCap) {
      const nextCap = Math.max(bytes.length, this.inCap * 2);
      const nextPtr = this.x.rg_alloc(nextCap);
      if (!nextPtr) throw new AbiError("WASM allocation failed", -4);
      this.x.rg_free(this.inPtr, this.inCap);
      this.inPtr = nextPtr;
      this.inCap = nextCap;
    }
    new Uint8Array(this.memory.buffer, this.inPtr, bytes.length).set(bytes);
    // Clear the reused reply buffer's first byte so an error code that writes no message
    // decodes as empty instead of stale reply bytes (signed URLs, raster payloads).
    if (this.outCap > 0) new Uint8Array(this.memory.buffer, this.outPtr, 1)[0] = 0;
    const n = this.x.rg_command(this.handle, this.inPtr, bytes.length, this.outPtr, this.outCap);
    const out = new Uint8Array(this.memory.buffer, this.outPtr, Math.max(n, 0));
    if (n < 0) throw new AbiError(commandErrorText(new Uint8Array(this.memory.buffer, this.outPtr, this.outCap), n), n);
    const events = parseEvents(out.slice());
    // `Superseded` / `Cancelled` end a run without a poll: surface them to the host.
    if (this.onTerminal) for (const e of events) if (e.tag === EV.terminal) this.onTerminal(decodeTerminal(e.view));
    return events;
  }

  one(writer, tag) {
    const event = this.run(writer).find((e) => e.tag === tag);
    if (!event) throw new AbiError(`missing reply ${tag}`, -2);
    return event;
  }

  // ---- registry & limits ------------------------------------------------------------
  sourceCapabilities() {
    return typeof this.x.rg_source_capabilities === "function" ? (this.x.rg_source_capabilities() >>> 0) : 0;
  }
  /** Stable SourceId for a URL at a revision (any JSON-able value or undefined). */
  resolveSource(url, revision, descriptor) {
    if (descriptor?.sourceKind != null) {
      const caps = this.sourceCapabilities();
      const path = descriptor.selection ?? "";
      if (typeof path !== "string") throw new TypeError("Expected virtual Zarr array path");
      const selectors = [
        descriptor.branch !== undefined ? ["branch", 0, descriptor.branch] : null,
        descriptor.tag !== undefined ? ["tag", 1, descriptor.tag] : null,
        descriptor.snapshot !== undefined ? ["snapshot", 2, descriptor.snapshot] : null,
      ].filter(Boolean);
      if (descriptor.sourceKind === "kerchunk") {
        if (selectors.length > 0)
          throw new TypeError("Kerchunk sources do not accept branch, tag, or snapshot selectors");
        if ((caps & 3) !== 3)
          throw new AbiError("Source requires the virtual Zarr WASM flavor", -2);
        return this.one(cmd(77).str(url).str(JSON.stringify(revision ?? null)).str(path), EV.source).view.getUint32(0, true);
      }
      if (descriptor.sourceKind === "icechunk") {
        if (selectors.length > 1)
          throw new TypeError("Icechunk branch, tag, and snapshot selectors are mutually exclusive");
        if ((caps & 13) !== 13)
          throw new AbiError("Icechunk source requires the virtual Zarr WASM flavor", -2);
        const [, refKind, refValue] = selectors[0] ?? ["branch", 0, "main"];
        if (typeof refValue !== "string" || !refValue)
          throw new TypeError("Expected non-empty Icechunk ref selector");
        return this.one(
          cmd(78).str(url).str(JSON.stringify(revision ?? null)).str(path).u32(refKind).str(refValue),
          EV.source
        ).view.getUint32(0, true);
      }
      throw new TypeError(`Unsupported sourceKind: ${descriptor.sourceKind}`);
    }
    return this.one(cmd(9).str(url).str(JSON.stringify(revision ?? null)), EV.source).view.getUint32(0, true);
  }
  installHeaderPack(bytes, trust = "verified") {
    // Each 80-byte entry contributes at most one byte to the result. Size
    // the reply before applying the command, so a large page never replays.
    this.growOut(8 + Math.floor(bytes.byteLength / 80));
    const { view } = this.one(cmd(59).bool(trust === "unverified").bytes(bytes), 35);
    return Array.from(new Uint8Array(view.buffer, view.byteOffset, view.byteLength),
      status => ["Rejected", "Installed", "Partial"][status]);
  }
  attachBlockStats(source, bytes) { this.run(cmd(60).u32(source).bytes(bytes)); }
  resolveOrigin(origin) {
    return this.one(cmd(10).str(origin), EV.origin).view.getUint32(0, true);
  }
  sourceUrl(source) {
    const { view, len } = this.one(cmd(11).u32(source), EV.url);
    return len ? dec.decode(new Uint8Array(view.buffer, view.byteOffset + 4, len - 4)) : undefined;
  }
  sourceParent(source) {
    if (typeof this.x.rg_source_parent !== "function") return 0;
    return this.x.rg_source_parent(this.handle, source) >>> 0;
  }
  /** The engine's input-count limits (the single source of truth; see rg-session `limits`). */
  limits() {
    const v = this.one(cmd(12), EV.limits).view;
    const [maxScenes, maxInputsPerScene, maxMosaicInputs, maxBindings, maxProbeSources, mosaicMinDrawFraction] =
      Array.from({ length: 6 }, (_, i) => v.getUint32(4 * i, true));
    return { maxScenes, maxInputsPerScene, maxMosaicInputs, maxBindings, maxProbeSources, mosaicMinDrawFraction };
  }

  // ---- configuration ----------------------------------------------------------------
  setDecodePool(workers, budget, slabBytes, slabs, windowRows) {
    this.run(cmd(51).u32(workers).u64(budget).u32(slabBytes).u32(slabs).u32(windowRows));
  }
  decoderLost(worker) { this.run(cmd(52).u32(worker)); }
  fetchValidator(fetchId) {
    const n = this.x.rg_fetch_validator(this.handle, fetchId, this.outPtr, this.outCap);
    if (n < 0) throw new Error("source validator exceeds ABI buffer");
    return n ? dec.decode(new Uint8Array(this.memory.buffer, this.outPtr, n)) : null;
  }
  remoteResponse(headers) { this.responseHeaders(headers, 53); }
  responseHeaders({fetchId, status, crStart, crEnd, len, validator, completeLength}, opcode = 58) {
    const w = cmd(opcode).u64(fetchId).u32(status);
    for (const n of [crStart, crEnd, len]) { w.bool(n != null); if (n != null) w.u64(n); }
    w.bool(validator != null);
    if (validator != null) w.str(validator);
    if (completeLength != null) w.u64(completeLength);
    this.run(w);
  }
  virtualResponseHeaders({fetchId, status, crStart, crEnd, len, validator, completeLength, etag, lastModifiedSecs}) {
    const w = cmd(79).u64(fetchId).u32(status);
    for (const n of [crStart, crEnd, len]) { w.bool(n != null); if (n != null) w.u64(n); }
    w.bool(validator != null);
    if (validator != null) w.str(validator);
    w.bool(completeLength != null);
    if (completeLength != null) w.u64(completeLength);
    w.bool(etag != null);
    if (etag != null) w.str(etag);
    w.bool(lastModifiedSecs != null);
    if (lastModifiedSecs != null) {
      const secs = BigInt(lastModifiedSecs);
      if (secs < 0n || secs > 0xffffffffffffffffn) {
        throw new RangeError("lastModifiedSecs must be an unsigned 64-bit integer");
      }
      w.u64(secs);
    }
    this.run(w);
  }
  remoteProgress(id, cursor) { this.run(cmd(54).u64(id).u64(cursor)); }
  remoteBlock({worker, epoch, key, gen, end, rows}) {
    const w = cmd(55).u32(worker).u32(epoch).u32s(key).u32(gen).u32(end);
    if (end < 2) w.u32(rows);
    this.run(w);
  }
  remoteCancelled({worker, epoch, fetchId, freed}) {
    this.run(cmd(56).u32(worker).u32(epoch).u64(fetchId).u64(freed));
  }
  externalFailed({key, gen}) { this.run(cmd(57).u32s(key).u32(gen)); }
  bitmapTile(query, {key, gen, epoch}, commit = false) {
    if (typeof this.x.rg_bitmap_tile !== "function") return commit ? false : null;
    new Uint32Array(this.memory.buffer, this.inPtr, 3).set(key);
    const ok = this.x.rg_bitmap_tile(this.handle, query, this.inPtr, gen, epoch, this.outPtr, Number(commit));
    if (ok < 0) throw new AbiError(`rg_bitmap_tile failed (${ok})`, ok);
    if (commit) return ok === 1;
    return ok === 1 ? Array.from(new Uint32Array(this.memory.buffer, this.outPtr, 11)) : null;
  }
  remoteTee({worker, epoch, fetchId, key, gen, at}, ptr, len) {
    new Uint32Array(this.memory.buffer, this.inPtr, 3).set(key);
    return this.x.rg_remote_tee(this.handle, worker, epoch, fetchId, this.inPtr, gen, at, ptr, len) === 1;
  }
  /**
   * Write an ordered decoded strip straight into the rows its block reserved.
   * Returns false for a stale strip, whose slab the caller still owns untouched.
   */
  ingestRows({worker, epoch, key, gen, rowStart}, bytes) {
    const x = this.x, len = bytes.length;
    new Uint32Array(this.memory.buffer, this.inPtr, 3).set(key);
    const reserved = x.rg_remote_reserve(this.handle, worker, epoch, this.inPtr, gen, rowStart, len, this.outPtr);
    if (reserved < 0) throw new AbiError("invalid decoded strip", reserved);
    if (reserved !== 0) return false;
    // The destination is only stable until the next export: take a fresh
    // buffer after the reserve and call nothing but the commit after the copy.
    const buffer = this.memory.buffer;
    new Uint8Array(buffer, new DataView(buffer).getUint32(this.outPtr, true), len).set(bytes);
    const committed = x.rg_remote_commit(this.handle, worker, epoch, this.inPtr, gen, rowStart, len);
    if (committed < 0) throw new AbiError("invalid decoded strip", committed);
    return committed === 0;
  }
  actionBlob() {
    const len = this.x.rg_action_blob_len(this.handle);
    return new Uint8Array(this.memory.buffer, this.x.rg_action_blob_ptr(this.handle), len).slice();
  }
  setBudget(arenaBytes, bandRows) { this.run(cmd(1).u64(arenaBytes).u32(bandRows)); }
  setNativeGpuBudget(bytes) { this.run(cmd(2).u64(bytes)); }
  /** GPU bytes the renderer holds outside tiles (LUT, drawable, ...): exact input to Rust's residency ledger. */
  setNativeFixedGpuBytes(bytes) { this.run(cmd(37).u64(bytes)); }
  /** The renderer's real byte cap; Manifest v4 decisions are made against it. 0 = planning budget. */
  setNativeResidencyCap(bytes) { this.run(cmd(38).u64(bytes)); }
  /** The host's `MAX_TEXTURE_SIZE` (0: unbounded): the ledger skips oversized underlays itself. */
  setNativeMaxTextureSize(size) { this.run(cmd(44).u32(size)); }
  /**
   * The host's device limits, `MAX_TEXTURE_SIZE` and `MAX_ARRAY_TEXTURE_LAYERS` (0: unknown):
   * the page pool's atlas geometry follows them, and oversized underlays are skipped as above.
   */
  setGpuLimits(maxTextureSize, maxArrayLayers) { this.run(cmd(47).u32(maxTextureSize).u32(maxArrayLayers)); }
  /**
   * Route single views through the GPU page pool and Manifest v4 (`pageSize` texels per
   * page side, 0: chosen by the ledger). A change empties the ledger like
   * `clearNativeResidency()`: the renderer must hold nothing when it is sent.
   */
  setStackLimit(k) { this.run(cmd(63).u32(k)); }
  setGpuExpr(on) { this.run(cmd(50).bool(on)); }
  /** Evaluate the displayed raw texel without consulting the decoded block cache. */
  residentLane(query, scene, level, x, y) {
    const n = this.x.rg_resident_lane(this.handle, query, scene, level, x, y, this.outPtr, this.outCap);
    if (n < 0) throw new AbiError("Invalid resident lane", n);
    return n ? new Uint32Array(this.memory.buffer, this.outPtr, n).slice() : null;
  }
  /** Raw native bit patterns in binding order; packed R32UI words per output channel. */
  evalLane(query, samples) {
    if (samples.length > 256) throw new RangeError("Too many lane inputs");
    new Uint32Array(this.memory.buffer, this.inPtr, samples.length).set(samples);
    const n = this.x.rg_eval_lane(this.handle, query, this.inPtr, samples.length, this.outPtr, this.outCap);
    if (n < 0) throw new AbiError("Invalid GPU layer or lane inputs", n);
    return new Uint32Array(this.memory.buffer, this.outPtr, n).slice();
  }
  /** Borrowed until releaseFrag or WASM memory growth. */
  bandStrip(record) {
    const Type = [Uint8Array, null, Uint16Array, Int16Array, Uint32Array, null, Float32Array][record.dtype];
    if (!Type || record.code !== POLL.nativeBandStrip) throw new TypeError("Invalid native band strip");
    return new Type(this.memory.buffer, this.fragmentPtr(record.token), record.len / Type.BYTES_PER_ELEMENT);
  }
  setPagedNative(on, pageSize = 0) { this.run(cmd(48).bool(on).u32(pageSize)); }
  /**
   * Manifest v4 `seq` could not be installed: the ledger rolls back exactly its delta.
   * Returns false when the rollback snapshot was already retired (fall back to `clearNativeResidency()`).
   */
  manifestFailed(seq) {
    return this.one(cmd(46).u32(seq), EV.manifestAck).view.getUint32(0, true) !== 0;
  }
  /**
   * The residency ledger's side of the page pool. `gpuBytes` is every byte the ledger believes
   * the host holds (fixed bytes, pool, page table, scene meshes):
   * telemetry and tests compare it with the renderer's GL ledger. Read-only: nothing the host
   * reports back enters a residency decision.
   */
  pagePoolStats() {
    const { view: v } = this.one(cmd(49), EV.pagePoolStats);
    const n = (i) => Number(v.getBigUint64(8 * i, true));
    return { gpuBytes: n(0), poolBytes: n(1), pageTableBytes: n(2), resident: n(3), mapped: n(4), complete: n(5),
      truncated: n(6), streaming: n(7), overflows: n(8) };
  }
  /** The renderer dropped every tile (context loss, hidden page, forced replay): empty the ledger. */
  clearNativeResidency() { this.run(cmd(39)); }
  setTransport(source, origin, connections) { this.run(cmd(3).u32(source).u32(origin).u32(connections)); }
  observeFetch(fetchId, rttMs, startMs, endMs) {
    this.run(cmd(4).u64(fetchId).u32(rttMs).u64(startMs).u64(endMs));
  }
  setFetchTransport(fetchId, multiplexed) { this.run(cmd(7).u64(fetchId).bool(multiplexed)); }
  setPrefetch({ enabled, throttledCeiling, sourceOptOut = [], minHitRate = 0.4 }) {
    this.run(cmd(71).bool(enabled).bool(throttledCeiling).words(sourceOptOut).f64(minHitRate));
  }
  cameraSample({t, bounds, width, height, motion, intent}) {
    const program = motion === "program" && intent?.bounds?.length === 4 && Number.isFinite(intent.etaMs);
    const kind = program ? 4 : ({ drag: 1, notch: 2, continuous: 3 })[motion] ?? 0;
    const w = cmd(70).f64(t).f64s(bounds).u32(width).u32(height).u32(kind);
    if (program) w.f64s(intent.bounds).f64(intent.etaMs);
    this.run(w);
  }
  setForecastScale(scale) { this.run(cmd(74).f64(scale)); }
  setClockMs(now) { this.run(cmd(13).f64(now)); }
  forecastTick(now) { this.run(cmd(72).f64(now)); }
  prefetchStats() {
    let result;
    for (;;) {
      try { result = this.one(cmd(73), EV.prefetchStats); break; }
      catch (error) {
        if (!(error instanceof AbiError) || error.code !== -3) throw error;
        // Each origin contributes a pair. This read-only query can be retried.
        this.growOut(this.outCap * 2);
      }
    }
    const {view} = result;
    const word = i => view.getFloat64(8 * i, true);
    const names = ["issuedBytes", "issuedBlocks", "hitBytes", "hitBlocks", "missBytes", "pendingBytes",
      "promotedBlocks", "promotedBytesSaved", "supersededBlocks", "preemptions", "compressedBytes",
      "compressedBudget", "predictedHitRate", "hitRate", "brier"];
    const stats = {state: ["Probation", "Active", "Throttled", "Disabled"][word(0)]};
    names.forEach((name, i) => { stats[name] = word(i + 1); });
    stats.forecast = {idle: !!word(16), vx: word(17), vy: word(18), vz: word(19), sigma: word(20)};
    stats.horizonMsByOrigin = {};
    for (let i = 21; 8 * (i + 1) < view.byteLength; i += 2) stats.horizonMsByOrigin[word(i)] = word(i + 1);
    return stats;
  }
  setDrainingEnabled(on) { this.run(cmd(8).bool(on)); }

  // ---- query lifecycle --------------------------------------------------------------
  /**
   * Submit a query; returns its QueryId or throws `AbiError` with the engine's message.
   * `options` are per query: `{ histogram: { min, max, bins }, palette: Uint8Array(1024),
   * nearestFilter, residentAnalytics }`. `palette`: viewport ramp 6 indexes it by the raw value,
   * 7 stretches it over [vmin, vmax]. `nearestFilter`: the renderer samples mosaic textures
   * nearest, so lower tiles hidden by resident pixels need not stay planned as bilinear gutter
   * donors. `residentAnalytics`: the renderer keeps its committed R32UI words and answers
   * `residentAnalytics` poll records, so analytics never decode resident tiles again.
   */
  submit(kind, args, { overview = null, histogram = null, palette = null, nearestFilter = false, residentAnalytics = false, projection = null, lutOpaque = true, sceneValues = [], sceneKeys = [] } = {}) {
    const w = cmd(16).u32(histogram?.bins ?? 0).f32(histogram?.min ?? 0).f32(histogram?.max ?? 0)
      .bytes(palette ?? new Uint8Array(0))
      .u32((nearestFilter ? 1 : 0) | (residentAnalytics ? 2 : 0) | (projection ? 4 : 0) | (lutOpaque ? 0 : 8) | (sceneValues.length || sceneKeys.length ? 16 : 0) | (overview === "auto" ? 64 : overview ? 32 : 0));
    if (projection) w.u32(projection.width).u32(projection.height).f64s(projection.matrix);
    if (sceneValues.length || sceneKeys.length) {
      for (const irs of [sceneValues,sceneKeys]) {w.u32(irs.length);for (const ir of irs) w.bytes(ir);}
    }
    if (overview && overview !== "auto") {
      const { scratchCap = 48 * 1024 * 1024, maxBatchScenes = 16 } = overview;
      if (!Number.isSafeInteger(scratchCap) || scratchCap <= 0 || !Number.isInteger(maxBatchScenes) ||
          maxBatchScenes <= 0 || maxBatchScenes > 16) throw new RangeError("Invalid overview limits");
      w.u64(scratchCap).u32(maxBatchScenes);
    }
    SUBMIT[kind](w, args);
    return this.one(w, EV.submitted).view.getUint32(0, true);
  }
  acknowledgeOverview(query, seq) { this.run(cmd(76).u32(query).u32(seq)); }
  cancelActive() { this.run(cmd(17)); }
  supersedeActive() { this.run(cmd(19)); }

  // ---- read-only queries ------------------------------------------------------------
  /** Read the requested stack from the warm cache. */
  inspectSeries(x, y, level, stack = null) {
    this.growOut(16 + 64 * (stack?.nScenes ?? 1024));
    const w = stack ? cmd(62) : cmd(61).f64(x).f64(y).u32(level);
    if (stack) {
      SUBMIT.pointSeries(w, stack);
      w.u32(stack.sceneValues?.length ?? 0);
      for (const ir of stack.sceneValues ?? []) w.bytes(ir);
    }
    return decodeSeries(this.one(w, 4).view);
  }
  /** Exact `value @ cursor`, or null (outside the footprint / not resident). */
  inspect(x, y) {
    const { view, len } = this.one(cmd(20).f64(x).f64(y), EV.inspected);
    if (!len) return null;
    return {
      scene: view.getUint32(0, true), rgb: view.getUint32(4, true) === 1,
      values: Array.from({ length: 10 }, (_, i) => view.getFloat64(8 + 8 * i, true)),
    };
  }
  /** Exact `value @ cursor` at canonical pixel-edge `(u, v)`, or null. Requires `pixel-grid` WASM. */
  inspectPixel(u, v) {
    const { view, len } = this.one(cmd(80).f64(u).f64(v), EV.inspected);
    if (!len) return null;
    return {
      scene: view.getUint32(0, true), rgb: view.getUint32(4, true) === 1,
      values: Array.from({ length: 10 }, (_, i) => view.getFloat64(8 + 8 * i, true)),
    };
  }
  /** `[min_x, min_y, max_x, max_y, width, height]` or null. */
  sourceBounds(source) {
    const { view, len } = this.one(cmd(21).u32(source), EV.sourceBounds);
    return len ? Array.from({ length: 6 }, (_, i) => view.getFloat64(8 * i, true)) : null;
  }
  /** Live counters of `query`, which must be the latest submitted query; null otherwise. */
  nativeStats(query) {
    const { view: v, len } = this.one(cmd(22).u32(query), EV.nativeStats);
    if (!len) return null;
    return Array.from({ length: len / 8 }, (_, i) => Number(v.getBigUint64(8 * i, true)));
  }
  arena() {
    const v = this.one(cmd(23), EV.arena).view;
    return { used: Number(v.getBigUint64(0, true)), peak: Number(v.getBigUint64(8, true)) };
  }
  /**
   * Incremental-pan counters of the current (or last) native view: `tilesSkipped` (exact
   * resident keys plus lower tiles hidden under valid resident pixels), `hiddenTiles` (the
   * hidden subset), `filterRefresh` (a bilinear restyle needs a replan for omitted gutter
   * donors) and `retainedRows` (partial rows kept instead of streamed again).
   */
  residentStats(query) {
    const { view: v, len } = this.one(cmd(41).u32(query), EV.residentStats);
    if (!len) return null;
    const n = (i) => Number(v.getBigUint64(8 * i, true));
    return { tilesSkipped: n(0), hiddenTiles: n(1), filterRefresh: n(2) !== 0, retainedRows: n(3) };
  }
  /** Answer a `residentAnalytics` record with rows of the committed texture. Throws if stale. */
  supplyResidentAnalytics(query, tile, y, words) {
    this.run(cmd(40).u32(query).u32(tile).u32(y).wordArray(words));
  }
  /** Tile ids of `query` safe to retain; empty unless it is the latest submitted query. */
  completedTiles(query, cap) {
    const { view, len } = this.one(cmd(24).u32(query).u32(cap), EV.completedTiles);
    return Array.from({ length: len / 4 }, (_, i) => view.getUint32(4 * i, true));
  }
  /** `[valid, invalid, min, max, mean, stddev, p02, p50, p98, buckets]` or null. */
  sketchSummary(query) {
    const { view, len } = this.one(cmd(25).u32(query), EV.sketchSummary);
    return len ? Array.from({ length: 10 }, (_, i) => view.getFloat64(8 * i, true)) : null;
  }
  sketchRebin(query, vmin, vmax, bins) {
    const { view, len } = this.one(cmd(26).u32(query).f32(vmin).f32(vmax).u32(bins), EV.sketchRebin);
    return Array.from({ length: len / 4 }, (_, i) => view.getUint32(4 * i, true));
  }
  /** 1024-byte RGBA8 LUT of a built-in ramp (0..=5), or null. */
  rampLut(kind) {
    const { view, len } = this.one(cmd(27).u32(kind), EV.rampLut);
    return len ? new Uint8Array(view.buffer.slice(view.byteOffset, view.byteOffset + len)) : null;
  }
  /** 1024-byte RGBA8 LUT of any named `cmaps` colormap (plus "nlcd"/"worldcover"), or null. */
  rampLutByName(name) {
    const { view, len } = this.one(cmd(75).str(String(name)), EV.rampLut);
    return len ? new Uint8Array(view.buffer.slice(view.byteOffset, view.byteOffset + len)) : null;
  }
  readCredit(fetchId, limit) {
    return this.one(cmd(69).u64(fetchId).u32(limit), EV.readCredit).view.getUint32(0, true);
  }
  foregroundBytes(fetchId, len) {
    return Number(this.one(cmd(28).u64(fetchId).u64(len), EV.foregroundBytes).view.getBigUint64(0, true));
  }

  // ---- host I/O ---------------------------------------------------------------------
  /** Supply a complete 206 for an in-memory file, clipped at EOF. */
  fixtureRange({fetchId, offset, len}, size) {
    const completeLength = BigInt(size);
    const end = offset + len < completeLength ? offset + len : completeLength;
    this.responseHeaders({fetchId, status: 206, crStart: offset, crEnd: end - 1n,
      len: end - offset, completeLength});
  }
  fetchEnd(fetchId, ok) { this.run(cmd(34).u64(fetchId).bool(ok)); }
  fetchFail(fetchId, reason) { this.run(cmd(35).u64(fetchId).str(reason)); }

  // ---- poll -------------------------------------------------------------------------
  /** Advance the engine by `work` units (0 = hand out only queued Fetch/Cancel/failures). */
  poll(work) {
    let n = this.x.rg_poll(this.handle, 0n, BigInt(work), this.outPtr, this.outCap);
    if (n === -3) {
      // The session holds the record: ask its exact size, grow the buffer and take it.
      const need = this.x.rg_poll_len(this.handle, BigInt(work));
      if (need < 0) throw new AbiError(`rg_poll_len failed (${need})`, need);
      this.growOut(need);
      n = this.x.rg_poll(this.handle, 0n, BigInt(work), this.outPtr, this.outCap);
    }
    if (n < 0) throw new AbiError(`rg_poll failed (${n})`, n);
    const rec = decodePoll(new Uint8Array(this.memory.buffer, this.outPtr, n));
    if (rec.code === POLL.decodeFetch || rec.code === POLL.externalDecode) {
      rec.blob = this.actionBlob();
      if (rec.code === POLL.decodeFetch) {
        rec.source = new DataView(rec.blob.buffer).getUint32(20, true);
        rec.tables = [];
      }
      for (let i = 0;; i++) {
        const info = this.x.rg_action_info(this.handle, i, this.inPtr);
        if (!info) break;
        if (info < 0) throw new AbiError("invalid decode attachment", info);
        const [a,b,c,d] = new Uint32Array(this.memory.buffer, this.inPtr, 4);
        if (rec.code === POLL.externalDecode) rec.spec = {width:a, height:b, spp:c, photometric:d, nativeEligible:info===1};
        else rec.tables.push({ source:a, ifd:b, bytes:new Uint8Array(this.memory.buffer,c,d).slice().buffer });
      }
    }
    return rec;
  }

  /** Reallocate the output scratch to hold at least `need` bytes. */
  growOut(need) {
    if (need <= this.outCap) return;
    const cap = Math.max(need, this.outCap * 2), ptr = this.x.rg_alloc(cap);
    if (!ptr) throw new AbiError("WASM allocation failed", -4);
    this.x.rg_free(this.outPtr, this.outCap);
    this.outPtr = ptr;
    this.outCap = cap;
  }

  // ---- data plane -------------------------------------------------------------------
  /** Address of an unreleased fragment's bytes in WASM memory (re-read after calls that may grow it). */
  fragmentPtr(token) { return this.x.rg_fragment_ptr(this.handle, token); }
  releaseFrag(token) { this.x.rg_release_frag(this.handle, token); }
  /** Copy of `query`'s latest NativeView manifest (empty for any other query). */
  view(query) {
    const ptr = this.x.rg_view_ptr(this.handle, query), len = this.x.rg_view_len(this.handle, query);
    return new Uint8Array(this.memory.buffer, ptr, len).slice();
  }
  /** Message of the last `rg_ingest_bytes` rejection. */
  ingestError() {
    const n = this.x.rg_ingest_error(this.handle, this.outPtr, this.outCap);
    return dec.decode(new Uint8Array(this.memory.buffer, this.outPtr, Math.max(n, 0)));
  }
}
