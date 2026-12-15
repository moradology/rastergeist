// Release-WASM EPSG:3857 COG query replay, deterministic counters, and timing
// benchmark (Issue #54, PR 1).
//
// Works with either `dist/wasm/rg_wasm.wasm` or
// `target/wasm32-unknown-unknown/release/rg_wasm.wasm` (or explicit `--wasm`).
//
// Usage:
//   node js/tests/bench_target_3857.mjs [--wasm path] [--runs 16] [--warmup 1] [--fixture name] [--json]
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { Abi } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";

const REPO_ROOT = fileURLToPath(new URL("../..", import.meta.url));
const WIDTH = 1440;
const HEIGHT = 900;
const VIEWPORT_CPU_SIZE = 256;
const BINS = 32;
const IDENTITY_IR = compileFormula("b0", { b0: { idx: 0 } });

const FIXTURES = [
  {
    name: "seam_3857",
    file: fileURLToPath(new URL("../demo/fixtures/seam_3857.tif", import.meta.url)),
    description: "Same-projection EPSG:3857 fast path and seam ownership",
    histRange: { min: 0, max: 255 },
  },
  {
    name: "svalbard_deflate_3413",
    file: fileURLToPath(new URL("../demo/fixtures/svalbard_deflate_3413.tif", import.meta.url)),
    description: "Polar EPSG:3413 reprojection and clipping",
    histRange: { min: -50, max: 1500 },
  },
  {
    name: "landcover_nlcd_5070",
    file: fileURLToPath(new URL("../demo/fixtures/landcover_nlcd_5070.tif", import.meta.url)),
    description: "Albers EPSG:5070 projection and classification",
    histRange: { min: 0, max: 100 },
  },
];

function resolveWasmPath(explicit) {
  if (explicit) return explicit;
  const candidates = [
    `${REPO_ROOT}/dist/wasm/rg_wasm.wasm`,
    `${REPO_ROOT}/target/wasm32-unknown-unknown/release/rg_wasm.wasm`,
  ];
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  throw new Error(
    `No rg_wasm.wasm found. Checked:\n  ${candidates.join("\n  ")}\nBuild with ./scripts/build-wasm.sh or pass --wasm <path>.`,
  );
}

function sha256Hex(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.round((sorted.length - 1) * p));
  return sorted[idx];
}

function summarizeMs(values) {
  const sorted = values.toSorted((a, b) => a - b);
  return {
    median_ms: percentile(sorted, 0.5),
    p95_ms: percentile(sorted, 0.95),
    samples_ms: values.map((v) => Number(v.toFixed(4))),
  };
}

function shrinkBounds(bounds, factor) {
  const cx = (bounds[0] + bounds[2]) * 0.5;
  const cy = (bounds[1] + bounds[3]) * 0.5;
  const hx = ((bounds[2] - bounds[0]) * 0.5) / factor;
  const hy = ((bounds[3] - bounds[1]) * 0.5) / factor;
  return [cx - hx, cy - hy, cx + hx, cy + hy];
}

function panBoundsPx(bounds, width, px) {
  const dx = ((bounds[2] - bounds[0]) / width) * px;
  return [bounds[0] + dx, bounds[1], bounds[2] + dx, bounds[3]];
}

class SessionDriver {
  constructor(wasm, bytes, { gpuBudget = 192 << 20 } = {}) {
    this.wasm = wasm;
    this.bytes = bytes;
    this.handle = wasm.rg_engine_new(64 << 20, 64);
    this.abi = new Abi(wasm, this.handle);
    this.abi.setNativeGpuBudget(gpuBudget);
    this.scratchCap = 1 << 20;
    this.scratch = wasm.rg_alloc(this.scratchCap);
  }

  dispose() {
    if (this.scratch) {
      this.wasm.rg_free(this.scratch, this.scratchCap);
      this.scratch = 0;
    }
    if (this.abi.inPtr) {
      this.wasm.rg_free(this.abi.inPtr, this.abi.inCap);
      this.abi.inPtr = 0;
    }
    if (this.abi.outPtr) {
      this.wasm.rg_free(this.abi.outPtr, this.abi.outCap);
      this.abi.outPtr = 0;
    }
    this.wasm.rg_engine_free(this.handle);
  }

  ingestRange(rec) {
    const start = Number(rec.offset);
    const len = Math.min(Number(rec.len), Math.max(0, this.bytes.length - start));
    this.abi.fixtureRange(rec, this.bytes.length);
    for (let at = 0; at < len; at += this.scratchCap) {
      const chunk = this.bytes.subarray(start + at, start + Math.min(len, at + this.scratchCap));
      new Uint8Array(this.wasm.memory.buffer, this.scratch, chunk.length).set(chunk);
      if (this.wasm.rg_ingest_bytes(this.handle, rec.fetchId, this.scratch, chunk.length) !== 0) {
        throw new Error(`rg_ingest_bytes failed: ${this.abi.ingestError()}`);
      }
    }
    this.abi.fetchEnd(rec.fetchId, true);
    return len;
  }

  runNative(bounds, { nearestFilter = false, histogram = null, width = WIDTH, height = HEIGHT } = {}) {
    const t0 = performance.now();
    const qid = this.abi.submit(
      "nativeCamera",
      { bindings: [1, 0], bounds, width, height, ir: IDENTITY_IR },
      { nearestFilter, ...(histogram ? { histogram } : {}) },
    );
    return this.drainQuery(qid, t0, { expectManifest: true, hasHistogram: Boolean(histogram) });
  }

  runViewport(bounds, { resample = 1, width = VIEWPORT_CPU_SIZE, height = VIEWPORT_CPU_SIZE } = {}) {
    const t0 = performance.now();
    const qid = this.abi.submit("viewport", {
      sources: [1],
      bands: [0],
      bounds,
      width,
      height,
      resample,
      vmin: 0,
      vmax: 255,
      ramp: 0,
      ir: IDENTITY_IR,
    });
    return this.drainQuery(qid, t0, { expectManifest: false, hasHistogram: false });
  }

  runSupersede20(baseBounds) {
    const t0 = performance.now();
    const fetches = [];
    let getBytes = 0;
    let strips = 0;
    let polls = 0;
    let lastQid = 0;
    const pollDurations = [];

    for (let i = 0; i < 20; i++) {
      const b = panBoundsPx(baseBounds, WIDTH, (i + 1) * 16);
      lastQid = this.abi.submit(
        "nativeCamera",
        { bindings: [1, 0], bounds: b, width: WIDTH, height: HEIGHT, ir: IDENTITY_IR },
        {},
      );
      const s = performance.now();
      const rec = this.abi.poll(1_000_000);
      pollDurations.push(performance.now() - s);
      polls++;
      if (rec.code === 1) {
        fetches.push([Number(rec.offset), Number(rec.len)]);
        getBytes += this.ingestRange(rec);
      } else if (rec.code === 2 || rec.code === 7) {
        strips++;
        this.abi.releaseFrag(rec.token);
      } else if (rec.code === 6) {
        this.abi.view(rec.query);
      }
    }

    const tail = this.drainQuery(lastQid, t0, {
      expectManifest: true,
      hasHistogram: false,
      initialFetches: fetches,
      initialGetBytes: getBytes,
      initialStrips: strips,
      initialPolls: polls,
      initialPollDurations: pollDurations,
    });
    return tail;
  }

  drainQuery(
    qid,
    t0,
    {
      expectManifest,
      hasHistogram,
      initialFetches = [],
      initialGetBytes = 0,
      initialStrips = 0,
      initialPolls = 0,
      initialPollDurations = [],
    },
  ) {
    const fetches = initialFetches;
    let getBytes = initialGetBytes;
    let strips = initialStrips;
    let polls = initialPolls;
    const pollDurations = initialPollDurations;

    let planPolls = 0;
    let planMaxMs = 0;
    let viewMs = 0;
    let planMs = 0;
    let sawView = false;
    let planning = expectManifest;
    let manifestHash = "";
    let manifestBytes = 0;
    let fragHash = createHash("sha256");
    let doneRec = null;

    for (let guard = 0; guard < 500_000; guard++) {
      const s = performance.now();
      const rec = this.abi.poll(1_000_000);
      const dt = performance.now() - s;
      pollDurations.push(dt);
      polls++;
      if (planning) {
        planPolls++;
        if (dt > planMaxMs) planMaxMs = dt;
        if (sawView && rec.code !== 4) {
          planning = false;
          planMs = performance.now() - t0;
        }
      }
      switch (rec.code) {
        case 1: {
          fetches.push([Number(rec.offset), Number(rec.len)]);
          getBytes += this.ingestRange(rec);
          break;
        }
        case 6: {
          const manifest = this.abi.view(rec.query);
          manifestBytes = manifest.byteLength;
          manifestHash = sha256Hex(manifest);
          viewMs = dt;
          sawView = true;
          break;
        }
        case 2:
        case 7: {
          strips++;
          if (!expectManifest && rec.len > 0) {
            const ptr = this.abi.fragmentPtr(rec.token);
            fragHash.update(new Uint8Array(this.wasm.memory.buffer, ptr, rec.len));
          }
          this.abi.releaseFrag(rec.token);
          break;
        }
        case 3: {
          if (rec.query === qid) {
            doneRec = rec;
            if (planning) {
              planning = false;
              planMs = performance.now() - t0;
            }
          }
          break;
        }
        case 0:
        case 4:
        case 5:
          break;
        default:
          throw new Error(`rg_poll error (${rec.code}): ${rec.message}`);
      }
      if (doneRec) break;
    }

    if (!doneRec) throw new Error(`query ${qid} did not settle`);
    const settledMs = performance.now() - t0;
    const sortedPolls = pollDurations.toSorted((a, b) => a - b);
    const p95PollMs = percentile(sortedPolls, 0.95);
    const arena = this.abi.arena();
    const nativeStats = expectManifest ? this.abi.nativeStats(qid) : null;
    const residentStats = expectManifest ? this.abi.residentStats(qid) : null;
    let histogram = null;
    let valid = null;
    let invalid = null;
    if (hasHistogram) {
      histogram = Array.from(doneRec.histogram ?? []);
      const summary = this.abi.sketchSummary(doneRec.query);
      if (summary) {
        valid = summary[0];
        invalid = summary[1];
      }
    }

    const fetchHash = sha256Hex(Buffer.from(JSON.stringify(fetches)));
    return {
      fingerprint: {
        manifest_hash: manifestHash,
        manifest_bytes: manifestBytes,
        fetch_hash: fetchHash,
        get_count: fetches.length,
        get_bytes: getBytes,
        strips,
        polls,
        plan_polls: planPolls,
        native_stats: nativeStats,
        resident_stats: residentStats,
        histogram,
        valid,
        invalid,
        viewport_hash: expectManifest ? null : fragHash.digest("hex"),
        peak_arena_bytes: arena.peak,
        peak_wasm_bytes: this.wasm.memory.buffer.byteLength,
      },
      timings: {
        settled_ms: settledMs,
        view_ms: viewMs,
        plan_ms: planMs,
        plan_max_ms: planMaxMs,
        p95_poll_ms: p95PollMs,
      },
    };
  }
}

function discoverBounds(wasm, bytes) {
  const driver = new SessionDriver(wasm, bytes);
  try {
    // Run a wide global probe so the header is parsed and sourceBounds(1) is populated.
    driver.runNative([-20037508, -20037508, 20037508, 20037508], { width: 64, height: 64 });
    const sb = driver.abi.sourceBounds(1);
    if (!sb) throw new Error("sourceBounds(1) returned null");
    return [sb[0], sb[1], sb[2], sb[3]];
  } finally {
    driver.dispose();
  }
}

function executeFixtureOnce(wasm, fixture, bytes, baseBounds) {
  const steps = {};
  const histOpt = { min: fixture.histRange.min, max: fixture.histRange.max, bins: BINS };
  const zoomedBounds = shrinkBounds(baseBounds, 1.6);
  const pannedBounds = panBoundsPx(baseBounds, WIDTH, 80);

  // 1. Cold initial render (bilinear + analytics) + warm sequence on the same engine.
  const main = new SessionDriver(wasm, bytes);
  try {
    steps.cold_bilinear_analytics = main.runNative(baseBounds, {
      nearestFilter: false,
      histogram: histOpt,
    });
    steps.warm_identical = main.runNative(baseBounds, {
      nearestFilter: false,
      histogram: histOpt,
    });
    steps.pan_80px = main.runNative(pannedBounds, { nearestFilter: false });
    steps.pan_return = main.runNative(baseBounds, { nearestFilter: false });
    steps.zoom_in_1_6x = main.runNative(zoomedBounds, { nearestFilter: false });
    steps.zoom_return = main.runNative(baseBounds, { nearestFilter: false });
    steps.zoom_revisit = main.runNative(zoomedBounds, { nearestFilter: false });

    const cx = (zoomedBounds[0] + zoomedBounds[2]) * 0.5;
    const cy = (zoomedBounds[1] + zoomedBounds[3]) * 0.5;
    const tInspect = performance.now();
    const inspected = main.abi.inspect(cx, cy);
    const inspectMs = performance.now() - tInspect;
    steps.inspect_center = {
      fingerprint: {
        hit: inspected !== null,
        scene: inspected?.scene ?? null,
        rgb: inspected?.rgb ?? null,
        values: inspected
          ? inspected.values.map((v) => (Number.isFinite(v) ? Number(v.toPrecision(12)) : String(v)))
          : null,
      },
      timings: {
        settled_ms: inspectMs,
        view_ms: 0,
        plan_ms: 0,
        plan_max_ms: inspectMs,
        p95_poll_ms: inspectMs,
      },
    };

    steps.supersede_20 = main.runSupersede20(baseBounds);
  } finally {
    main.dispose();
  }

  // 2. Cold nearest without analytics on a fresh engine.
  const nearest = new SessionDriver(wasm, bytes);
  try {
    steps.cold_nearest_no_analytics = nearest.runNative(baseBounds, { nearestFilter: true });
  } finally {
    nearest.dispose();
  }

  // 3. Constrained GPU budget (8 MiB: tightly constrained vs 192 MiB default while fitting coarsest IFD + fixed mesh/page-table overhead).
  const constrained = new SessionDriver(wasm, bytes, { gpuBudget: 8 << 20 });
  try {
    steps.gpu_constrained = constrained.runNative(baseBounds, { nearestFilter: false });
  } finally {
    constrained.dispose();
  }

  // 4. CPU-reprojected viewport on a fresh engine.
  const cpu = new SessionDriver(wasm, bytes);
  try {
    steps.cpu_viewport = cpu.runViewport(baseBounds, { resample: 1 });
  } finally {
    cpu.dispose();
  }

  return steps;
}

export async function runSuite({ wasmPath, runs = 16, warmup = 1, fixtureFilter = null } = {}) {
  const resolved = resolveWasmPath(wasmPath);
  const wasmBytes = await readFile(resolved);
  const wasmMeta = {
    path: resolved,
    raw_bytes: wasmBytes.byteLength,
    gzip9_bytes: gzipSync(wasmBytes, { level: 9 }).byteLength,
    sha256: sha256Hex(wasmBytes),
  };
  const wasmModule = await WebAssembly.compile(wasmBytes);
  const freshWasm = () => new WebAssembly.Instance(wasmModule, {}).exports;

  const selectedFixtures = fixtureFilter
    ? FIXTURES.filter((f) => f.name.includes(fixtureFilter))
    : FIXTURES;
  if (selectedFixtures.length === 0) {
    throw new Error(`No fixtures matched --fixture ${JSON.stringify(fixtureFilter)}`);
  }

  const cases = {};
  for (const fixture of selectedFixtures) {
    const bytes = await readFile(fixture.file);
    const baseBounds = discoverBounds(freshWasm(), bytes);

    for (let w = 0; w < warmup; w++) {
      executeFixtureOnce(freshWasm(), fixture, bytes, baseBounds);
    }

    const runsOut = [];
    for (let r = 0; r < runs; r++) {
      runsOut.push(executeFixtureOnce(freshWasm(), fixture, bytes, baseBounds));
    }

    const stepNames = Object.keys(runsOut[0]);
    for (const stepName of stepNames) {
      const caseId = `${fixture.name}/${stepName}`;
      const fp0 = runsOut[0][stepName].fingerprint;
      // Verify deterministic fingerprints reproduce across every run.
      const fp0Str = JSON.stringify(fp0);
      for (let r = 1; r < runsOut.length; r++) {
        const fprStr = JSON.stringify(runsOut[r][stepName].fingerprint);
        if (fprStr !== fp0Str) {
          throw new Error(
            `Non-deterministic fingerprint in ${caseId} on run ${r}:\n  run0=${fp0Str}\n  run${r}=${fprStr}`,
          );
        }
      }

      const metricKeys = ["settled_ms", "view_ms", "plan_ms", "plan_max_ms", "p95_poll_ms"];
      const timings = {};
      for (const mk of metricKeys) {
        timings[mk] = summarizeMs(runsOut.map((run) => run[stepName].timings[mk]));
      }
      cases[caseId] = {
        description: `${fixture.description} — ${stepName}`,
        fingerprint: fp0,
        timings,
      };
    }
  }

  return {
    schema: "rg-target-grid-bench-v1",
    suite: "js/bench_target_3857",
    wasm: wasmMeta,
    config: { runs, warmup, width: WIDTH, height: HEIGHT },
    cases,
  };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const arg = (flag, fallback) => {
    const i = process.argv.indexOf(flag);
    return i > 0 ? process.argv[i + 1] : fallback;
  };
  const report = await runSuite({
    wasmPath: arg("--wasm", null),
    runs: Number(arg("--runs", 16)),
    warmup: Number(arg("--warmup", 1)),
    fixtureFilter: arg("--fixture", null),
  });

  if (process.argv.includes("--json")) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    const { raw_bytes, gzip9_bytes, sha256, path } = report.wasm;
    console.log(`wasm: ${path} (raw=${raw_bytes} B, gzip9=${gzip9_bytes} B, sha256=${sha256.slice(0, 12)})`);
    console.log(
      `${"case".padEnd(44)} ${"gets".padStart(5)} ${"bytes".padStart(8)} ${"polls".padStart(6)} ${"settled".padStart(9)} ${"planMax".padStart(9)} ${"p95Poll".padStart(9)}  manifest`,
    );
    for (const [id, c] of Object.entries(report.cases)) {
      const fp = c.fingerprint;
      const t = c.timings;
      console.log(
        `${id.padEnd(44)} ${String(fp.get_count ?? "-").padStart(5)} ${String(fp.get_bytes ?? "-").padStart(8)} ${String(fp.polls ?? "-").padStart(6)} ${t.settled_ms.median_ms.toFixed(2).padStart(8)}ms ${t.plan_max_ms.median_ms.toFixed(2).padStart(8)}ms ${t.p95_poll_ms.median_ms.toFixed(2).padStart(8)}ms  ${(fp.manifest_hash || fp.viewport_hash || (fp.hit ? "inspect:hit" : "-")).slice(0, 12)}`,
      );
    }
  }
}
