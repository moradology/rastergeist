// Node + release-WASM first-paint benchmark for native mosaics with viewport analytics.
//
// Reproduces the Track 15 freeze audit: two-band NDVI over chunky uint16 COGs with
// 512x512 tiles at 10 m, a 1024x1024 EPSG:3857 camera and 32-bin analytics.
// `audit4` / `audit2` follow the audit (single-tile scenes in UTM 10N/11N: four
// heavily overlapping, two with a narrow cross-zone overlap); `heavy4` / `narrow2`
// are stress variants with Sentinel-2-sized scenes and 25 / 14 visible tiles;
// `scenes16` / `scenes32` overlap 16 / 32 two-by-two-tile scenes on one view.
//
//   cargo build --release --target wasm32-unknown-unknown -p rg-wasm
//   node js/tests/bench_mosaic_first_paint.mjs [--wasm path] [--runs N] [--json]
//
// Scenes are virtual GeoTIFFs: headers are real TIFF/GeoTIFF bytes and tile bodies
// are generated on demand, so a range request costs no I/O. Network latency is
// zero, which isolates engine CPU work before pixel fetching/decoding/uploading.
//
// Reported per scenario (milliseconds, wall clock around single rg_poll calls):
//   view     the rg_poll that returns NativeView (first paint can begin)
//   planMax  the slowest single rg_poll from submit until planning completes:
//            metadata, incremental scene fits, NativeView, incremental masks
//            and the schedule. This is the gate: every poll < 10 ms.
//   total    submit -> NativeView;  planMs: submit -> plan ready
//   runMax   the slowest poll of the whole run, including 1M-pixel decode polls
// Analytics accuracy: the run continues to Done and its 32-bin histogram and sketch
// valid count must equal GOLDEN, which was captured from the pre-optimization
// engine (06ffc56, brute-force per-pixel occlusion). Pass `--reference <wasm>` to
// recompute the golden values live from another build instead.
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { compileFormula } from "../host/expr.js";

const R = 6378137;
const TILE = 512;
const RES = 10;
const BINS = 32;

// Golden analytics from the brute-force engine at 06ffc56 (see header).
export const GOLDEN = {
  audit4: { valid: 399500, histogram: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 312, 7890, 19207, 30939, 43624, 44711, 40714, 36844, 33726, 30801, 28348, 26072, 24240, 21294, 10677, 101, 0, 0] },
  audit2: { valid: 504034, histogram: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 301, 10159, 24142, 38887, 54698, 56561, 51209, 46514, 42511, 38887, 35856, 33062, 30684, 26950, 13478, 135, 0, 0] },
  heavy4: { valid: 1047616, histogram: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 841, 20719, 50440, 81049, 113755, 117275, 106181, 96785, 88433, 80823, 74524, 68633, 63738, 56021, 28139, 260, 0, 0] },
  narrow2: { valid: 1047591, histogram: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 639, 21227, 50228, 80927, 113270, 117168, 106355, 97078, 88494, 80887, 74548, 68791, 63829, 55960, 27905, 285, 0, 0] },
  scenes16: { valid: 1438716, histogram: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1014, 29060, 68915, 110745, 155973, 161597, 146131, 132679, 121179, 111068, 102617, 94592, 87473, 77058, 38270, 345, 0, 0] },
  scenes32: { valid: 1438710, histogram: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1161, 28625, 68978, 111060, 156313, 160962, 146042, 132964, 121539, 111178, 102438, 94392, 87354, 76941, 38391, 372, 0, 0] },
};

export const SCENARIOS = {
  // The audit setup: single-tile 512x512 scenes at 10 m, wholly inside the
  // camera, so the old per-center loop visited every lower pixel (~0.4 µs each).
  // Four heavily overlapping scenes, two per zone, offset by about a kilometre.
  audit4: {
    center: [-120.0, 37.0],
    size: 512,
    span: 9_000,
    scenes: [
      { zone: 10, east: -3_100, north: -3_000 },
      { zone: 11, east: -2_000, north: -2_200 },
      { zone: 10, east: -2_600, north: -1_900 },
      { zone: 11, east: -1_500, north: -2_600 },
    ],
  },
  // Two single-tile scenes meeting across the zone boundary with a ~400 m overlap.
  audit2: {
    center: [-120.0, 37.0],
    size: 512,
    span: 12_000,
    scenes: [
      { zone: 10, east: -5_120 + 200, north: -2_560 },
      { zone: 11, east: -200, north: -2_560 },
    ],
  },
  // Stress: Sentinel-2-sized scenes (10240 px, 20x20 tiles). The camera is at
  // native resolution, so 25 tiles are visible across the four scenes.
  // Four 102.4 km scenes, two in UTM 10N and two in UTM 11N, straddling the
  // 120°W zone boundary. Every scene overlaps the 1024x1024 camera; upper
  // footprint edges cross it so exact boundary clipping is exercised.
  heavy4: {
    center: [-120.0, 37.0],
    scenes: [
      { zone: 10, east: -45_000, north: -60_000 },
      { zone: 11, east: -55_000, north: -98_000 },
      { zone: 10, east: -101_000, north: -3_000 },
      { zone: 11, east: -3_500, north: -50_000 },
    ],
  },
  // Stress: a UTM 10N scene ending 500 m east of the camera center and a UTM 11N
  // scene starting 500 m west of it: a narrow, slanted cross-zone overlap.
  narrow2: {
    center: [-120.0, 37.0],
    scenes: [
      { zone: 10, east: -102_400 + 500, north: -51_200 },
      { zone: 11, east: -500, north: -51_200 },
    ],
  },
};

// High scene counts: `n` 1024x1024 (2x2-tile) scenes alternating UTM 10N/11N,
// each covering the view center with a deterministic pseudo-random offset, so
// every lower scene is partly occluded by many uppers.
function overlapping(n) {
  let seed = 0x9e3779b9 ^ n;
  const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const scenes = Array.from({ length: n }, (_, i) => ({
    zone: i % 2 ? 11 : 10,
    east: Math.round(-9_000 + 7_500 * rnd()),
    north: Math.round(-9_000 + 7_500 * rnd()),
  }));
  return { center: [-120.0, 37.0], size: 1024, span: 12_000, scenes };
}
SCENARIOS.scenes16 = overlapping(16);
SCENARIOS.scenes32 = overlapping(32);

// Transverse Mercator (Snyder 8-9..8-10, WGS84). Placement only: scene edges are
// specified relative to the camera center to a few metres, far below what matters.
function utmForward(lon, lat, zone) {
  const a = R, f = 1 / 298.257223563, k0 = 0.9996;
  const e2 = f * (2 - f), ep2 = e2 / (1 - e2);
  const phi = lat * Math.PI / 180, lam = lon * Math.PI / 180;
  const lam0 = ((zone - 1) * 6 - 180 + 3) * Math.PI / 180;
  const N = a / Math.sqrt(1 - e2 * Math.sin(phi) ** 2);
  const T = Math.tan(phi) ** 2, C = ep2 * Math.cos(phi) ** 2, A = Math.cos(phi) * (lam - lam0);
  const M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
    - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * Math.sin(2 * phi)
    + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * Math.sin(4 * phi)
    - (35 * e2 ** 3 / 3072) * Math.sin(6 * phi));
  const x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T * T + 72 * C - 58 * ep2) * A ** 5 / 120);
  const y = k0 * (M + N * Math.tan(phi) * (A * A / 2 + (5 - T + 9 * C + 4 * C * C) * A ** 4 / 24
    + (61 - 58 * T + T * T + 600 * C - 330 * ep2) * A ** 6 / 720));
  return [x + 500_000, y];
}

const mercator = (lon, lat) => [R * lon * Math.PI / 180, R * Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360))];

// One chunky two-sample uint16 tiled GeoTIFF. Tile bodies are synthesized lazily.
export class VirtualCog {
  constructor(id, zone, originE, originN, size, {
    height = size, epsg = 32600 + zone, resolution = RES, headerAlignment = 4096,
  } = {}) {
    this.id = id;
    this.size = size;
    this.across = Math.ceil(size / TILE);
    const n = this.across * Math.ceil(height / TILE);
    const entries = [];
    const extra = [];
    let tail = 8 + 2 + 18 * 12 + 4;
    const out = (bytes) => { const at = tail; extra.push([at, bytes]); tail += bytes.byteLength + (bytes.byteLength & 1); return at; };
    const u16s = (v) => new Uint8Array(new Uint16Array(v).buffer);
    const u32s = (v) => new Uint8Array(new Uint32Array(v).buffer);
    const f64s = (v) => new Uint8Array(new Float64Array(v).buffer);
    this.tileBytes = TILE * TILE * 4;
    const scale = out(f64s([resolution, resolution, 0]));
    const tie = out(f64s([0, 0, 0, originE, originN, 0]));
    const keys = out(u16s([1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]));
    const offsetsAt = tail; tail += 4 * n;
    const countsAt = tail; tail += 4 * n;
    this.dataStart = Math.ceil(tail / headerAlignment) * headerAlignment;
    const offsets = Array.from({ length: n }, (_, i) => this.dataStart + i * this.tileBytes);
    extra.push([offsetsAt, u32s(offsets)], [countsAt, u32s(new Array(n).fill(this.tileBytes))]);
    const SHORT = 3, LONG = 4, DOUBLE = 12;
    entries.push(
      [256, LONG, 1, size], [257, LONG, 1, height], [258, SHORT, 2, 16 | (16 << 16)],
      [259, SHORT, 1, 1], [262, SHORT, 1, 1], [277, SHORT, 1, 2], [284, SHORT, 1, 1],
      // A single LONG fits in the entry itself (TIFF 6.0 §2: values of at most 4 bytes are inline).
      [322, LONG, 1, TILE], [323, LONG, 1, TILE],
      [324, LONG, n, n === 1 ? offsets[0] : offsetsAt], [325, LONG, n, n === 1 ? this.tileBytes : countsAt],
      [339, SHORT, 2, 1 | (1 << 16)], [33550, DOUBLE, 3, scale], [33922, DOUBLE, 6, tie],
      [34735, SHORT, 16, keys],
    );
    const header = new Uint8Array(this.dataStart);
    const dv = new DataView(header.buffer);
    header.set([0x49, 0x49, 42, 0]);
    dv.setUint32(4, 8, true);
    dv.setUint16(8, entries.length, true);
    entries.forEach(([tag, type, count, value], i) => {
      const at = 10 + i * 12;
      dv.setUint16(at, tag, true); dv.setUint16(at + 2, type, true);
      dv.setUint32(at + 4, count, true); dv.setUint32(at + 8, value, true);
    });
    dv.setUint32(10 + entries.length * 12, 0, true);
    for (const [at, bytes] of extra) header.set(bytes, at);
    this.header = header;
    this.length = this.dataStart + n * this.tileBytes;
    this.tiles = new Map();
  }

  tile(i) {
    let t = this.tiles.get(i);
    if (t) return t;
    const tx = i % this.across, ty = Math.floor(i / this.across);
    const px = new Uint16Array(TILE * TILE * 2);
    for (let y = 0; y < TILE; y++) {
      const gy = ty * TILE + y;
      for (let x = 0; x < TILE; x++) {
        const gx = tx * TILE + x, o = (y * TILE + x) * 2;
        px[o] = 500 + ((gx * 37 + gy * 91 + this.id * 1013) % 3000);
        px[o + 1] = 3000 + ((gx * 53 + gy * 29 + this.id * 577) % 2000);
      }
    }
    t = new Uint8Array(px.buffer);
    this.tiles.set(i, t);
    return t;
  }

  read(offset, len) {
    const out = new Uint8Array(len);
    let at = offset;
    while (at < offset + len) {
      if (at < this.dataStart) {
        const end = Math.min(offset + len, this.dataStart);
        out.set(this.header.subarray(at, end), at - offset);
        at = end;
        continue;
      }
      const i = Math.floor((at - this.dataStart) / this.tileBytes);
      const base = this.dataStart + i * this.tileBytes;
      const end = Math.min(offset + len, base + this.tileBytes, this.length);
      if (end <= at) break;
      out.set(this.tile(i).subarray(at - base, end - base), at - offset);
      at = end;
    }
    return out;
  }
}

function buildScenario(name) {
  const spec = SCENARIOS[name];
  const [lon, lat] = spec.center;
  const [cx, cy] = mercator(lon, lat);
  // `span` metres on the ground (default ~10 m per camera pixel at 37°N).
  const half = (spec.span ?? 1024 * RES) / 2 / Math.cos(lat * Math.PI / 180);
  const camera = [cx - half, cy - half, cx + half, cy + half];
  const size = spec.size ?? 10240;
  const cogs = spec.scenes.map((s, i) => {
    const [e, n] = utmForward(lon, lat, s.zone);
    // Snap to the 10 m grid. `north` is the scene's south edge offset.
    const e0 = Math.round((e + s.east) / RES) * RES;
    const n1 = Math.round((n + s.north) / RES) * RES + size * RES;
    return new VirtualCog(i + 1, s.zone, e0, n1, size);
  });
  return { camera, cogs };
}

export async function loadEngine(path) {
  const bytes = await readFile(path);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return instance.exports;
}

const NDVI = compileFormula("(nir - red) / (nir + red)", { red: { idx: 0 }, nir: { idx: 1 } });

/** Run one scenario on a fresh engine. Returns timings and final analytics. */
export function runOnce(wasm, name, { complete = true } = {}) {
  const { camera, cogs } = buildScenario(name);
  const handle = wasm.rg_engine_new(64 << 20, 64);
  wasm.rg_set_native_gpu_budget(handle, 512 << 20);
  wasm.rg_set_native_histogram(handle, -1, 1, BINS);
  const mem = () => wasm.memory.buffer;
  const scratch = wasm.rg_alloc(4096);
  const bindings = cogs.flatMap((c) => [c.id, 0, c.id, 1]);
  const counts = cogs.map(() => 2);
  const put = (Type, values) => {
    const ptr = wasm.rg_alloc(Math.max(1, values.length * Type.BYTES_PER_ELEMENT));
    new Type(mem(), ptr, values.length).set(values);
    return ptr;
  };
  const t0 = performance.now();
  const qid = wasm.rg_submit_native_mosaic_3857(
    handle, put(Uint32Array, bindings), bindings.length / 2, put(Uint32Array, counts), counts.length,
    put(Float64Array, cogs.flatMap(() => [NaN, NaN, NaN, NaN])), ...camera, 1024, 1024,
    put(Uint8Array, NDVI), NDVI.length, 0, 0,
  );
  if (!qid) throw Error("submit failed");
  // view: the poll returning NativeView. total: submit -> NativeView.
  // planMax: slowest single poll from submit until planning completes (the
  // first non-Yield action after NativeView). runMax: slowest poll overall.
  const result = { view: NaN, total: NaN, planMs: NaN, planMax: 0, planPolls: 0, runMax: 0, polls: 0 };
  let sawView = false, planning = true, done = false;
  const ingest = wasm.rg_alloc(1 << 20);
  for (let guard = 0; guard < 1_000_000 && !done; guard++) {
    const s = performance.now();
    const code = wasm.rg_poll(handle, 1_000_000n);
    const ms = performance.now() - s;
    result.polls++;
    result.runMax = Math.max(result.runMax, ms);
    if (planning) {
      result.planMax = Math.max(result.planMax, ms);
      result.planPolls++;
      if (sawView && code !== 4) {
        planning = false;
        result.planMs = performance.now() - t0;
        if (!complete) break;
      }
    }
    switch (code) {
      case 6:
        result.view = ms;
        result.total = performance.now() - t0;
        sawView = true;
        break;
      case 1: {
        wasm.rg_last_fetch_info(handle, scratch);
        const [id, source, offset, len] = new BigUint64Array(mem(), scratch, 4);
        const cog = cogs[Number(source) - 1];
        if (wasm.rg_response_begin(handle, id, 206, 1, offset) !== 0) throw Error("response rejected");
        const body = cog.read(Number(offset), Math.min(Number(len), cog.length - Number(offset)));
        for (let at = 0; at < body.length; at += 1 << 20) {
          const chunk = body.subarray(at, at + (1 << 20));
          new Uint8Array(mem(), ingest, chunk.length).set(chunk);
          if (wasm.rg_ingest_bytes(handle, id, ingest, chunk.length) !== 0) throw Error(`ingest failed: ${new TextDecoder().decode(new Uint8Array(mem(), wasm.rg_last_error_ptr(handle), wasm.rg_last_error_len(handle)))} (offset ${offset} len ${len} file ${cog.length})`);
        }
        wasm.rg_fetch_end(handle, id, 1);
        break;
      }
      case 2: wasm.rg_release_frag(handle, wasm.rg_last_emit_rect(handle, scratch)); break;
      case 7: wasm.rg_release_frag(handle, wasm.rg_last_native_strip(handle, scratch)); break;
      case 3: done = true; break;
      case 0: case 4: case 5: break;
      default: {
        const msg = new TextDecoder().decode(new Uint8Array(mem(), wasm.rg_last_error_ptr(handle), wasm.rg_last_error_len(handle)));
        throw Error(`rg_poll failed (${code}): ${msg}`);
      }
    }
    if (code === 0 && sawView && !planning && !done) throw Error("engine idle before Done");
  }
  if (complete) {
    if (!done) throw Error("query did not complete");
    const bins = new Uint32Array(BINS);
    const binPtr = wasm.rg_alloc(BINS * 4);
    const n = wasm.rg_last_histogram(handle, binPtr, BINS);
    bins.set(new Uint32Array(mem(), binPtr, n));
    wasm.rg_last_sketch_summary(handle, scratch);
    const summary = new Float64Array(mem(), scratch, 10);
    result.histogram = Array.from(bins);
    result.valid = summary[0];
    result.invalid = summary[1];
  }
  wasm.rg_engine_free(handle);
  return result;
}

const stats = (values) => {
  const v = values.toSorted((a, b) => a - b);
  return { min: v[0], median: v[v.length >> 1], max: v.at(-1) };
};

export async function bench({ wasmPath, runs = 7, reference } = {}) {
  const wasm = await loadEngine(wasmPath);
  const ref = reference ? await loadEngine(reference) : null;
  const report = {};
  for (const name of Object.keys(SCENARIOS)) {
    // Warm the JIT and allocator with one complete run, which also checks analytics.
    const full = runOnce(wasm, name);
    const golden = ref ? (({ histogram, valid }) => ({ histogram, valid }))(runOnce(ref, name)) : GOLDEN[name];
    const samples = Array.from({ length: runs }, () => runOnce(wasm, name, { complete: false }));
    report[name] = {
      view: stats(samples.map((s) => s.view)),
      total: stats(samples.map((s) => s.total)),
      planMax: stats(samples.map((s) => s.planMax)),
      planMs: stats(samples.map((s) => s.planMs)),
      planPolls: samples[0].planPolls,
      runMax: full.runMax,
      histogram: full.histogram,
      valid: full.valid,
      accurate: golden ? full.valid === golden.valid && full.histogram.every((c, i) => c === golden.histogram[i]) : null,
    };
  }
  return report;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const arg = (flag, fallback) => {
    const i = process.argv.indexOf(flag);
    return i > 0 ? process.argv[i + 1] : fallback;
  };
  const wasmPath = arg("--wasm", fileURLToPath(new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url)));
  const report = await bench({ wasmPath, runs: Number(arg("--runs", 7)), reference: arg("--reference") });
  if (process.argv.includes("--json")) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    const f = (s) => `${s.min.toFixed(2)} / ${s.median.toFixed(2)} / ${s.max.toFixed(2)}`;
    console.log(`wasm: ${wasmPath}`);
    console.log("All times ms as min / median / max over runs. planMax = slowest single rg_poll until planning completes.");
    console.log("scenario   NativeView poll        planMax (every poll)   submit->NativeView     submit->plan ready     polls  runMax  valid px   analytics");
    for (const [name, r] of Object.entries(report)) {
      console.log(`${name.padEnd(10)} ${f(r.view).padEnd(22)} ${f(r.planMax).padEnd(22)} ${f(r.total).padEnd(22)} ${f(r.planMs).padEnd(22)} ${String(r.planPolls).padEnd(6)} ${r.runMax.toFixed(1).padEnd(7)} ${String(r.valid).padEnd(10)} ${r.accurate === null ? "no golden" : r.accurate ? "exact" : "MISMATCH"}`);
    }
    if (process.argv.includes("--print-golden")) {
      console.log(JSON.stringify(Object.fromEntries(Object.entries(report).map(([k, r]) => [k, { histogram: r.histogram, valid: r.valid }]))));
    }
  }
}
