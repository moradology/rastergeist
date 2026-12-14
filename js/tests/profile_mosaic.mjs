// Zero-repo-edit phase-breakdown profiler for the live STAC mosaic demo.
// Instruments host/worker.js, host/decode_worker.js, host/decode_pool.js, and
// window.fetch in-memory while serving over localhost (no production overhead).
//
// Usage:
//   node js/tests/profile_mosaic.mjs [options]
//
// Options:
//   --scenario <name>  wide64 | tahoe | auto | all (default: all -> wide64, tahoe)
//   --wasm <path>      WASM binary (default: target/wasm32-unknown-unknown/wasm-release/rg_wasm.wasm)
//   --replay <dir>     Replay recorded STAC + COG responses from <dir> (via mosaic_replay.mjs)
//   --k <N>            Override decode worker pool cap (non-negative integer)
//   --json             Emit JSONL records (one per step) instead of the summary table
//   -h, --help         Show this usage message
import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { chromium } from "playwright";

import { recording } from "./mosaic_replay.mjs";
import { overlapByStep } from "./paired_ci.mjs";

const USAGE = `Usage: node js/tests/profile_mosaic.mjs [options]

Options:
  --scenario <name>  wide64 | tahoe | auto | all (default: all)
  --wasm <path>      WASM path (default: target/wasm32-unknown-unknown/wasm-release/rg_wasm.wasm)
  --replay <dir>     Replay recorded STAC/COG responses from directory
  --k <N>            Override decode worker pool cap (integer >= 0)
  --json             Output JSONL (one JSON object per step) instead of summary table
  -h, --help         Print this help message`;

const { values } = parseArgs({
  options: {
    scenario: { type: "string", default: "all" },
    wasm: { type: "string", default: "target/wasm32-unknown-unknown/wasm-release/rg_wasm.wasm" },
    replay: { type: "string" },
    k: { type: "string" },
    json: { type: "boolean", default: false },
    help: { type: "boolean", short: "h", default: false },
  },
});

if (values.help) {
  console.log(USAGE);
  process.exit(0);
}

const SCENARIOS = {
  wide64: ["cold", "pan", "panBack"],
  tahoe: ["cold", "zoom", "return", "revisit", "pan"],
  auto: [
    "cold", "pan", "panBack", "zoom", "return", "revisit",
    "alps", "alpsOut", "alpsIn", "grand-canyon", "canyonOut", "canyonIn",
  ],
};

const selected = values.scenario === "all" ? ["wide64", "tahoe"] : [values.scenario];
for (const key of selected) {
  assert.ok(Object.hasOwn(SCENARIOS, key), "Use --scenario wide64, tahoe, auto, or all");
}

const forceK = values.k !== undefined ? Number(values.k) : null;
if (forceK !== null) {
  assert.ok(Number.isInteger(forceK) && forceK >= 0, "--k must be a non-negative integer");
}

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const wasmPath = resolve(values.wasm);
await access(wasmPath).catch(() => {
  throw new Error(`WASM binary not found at ${wasmPath}. Build it or pass --wasm <path>.`);
});

const archive = values.replay ? await recording(resolve(values.replay), false) : null;

function replaceOnce(src, target, replacement, label) {
  const idx = src.indexOf(target);
  assert.ok(idx !== -1, `Instrumentation anchor missing (${label}): ${JSON.stringify(target)}`);
  assert.equal(
    src.indexOf(target, idx + 1),
    -1,
    `Instrumentation anchor not unique (${label}): ${JSON.stringify(target)}`,
  );
  return src.slice(0, idx) + replacement + src.slice(idx + target.length);
}

function replaceAllChecked(src, target, replacement, label) {
  assert.ok(src.includes(target), `Instrumentation anchor missing (${label}): ${JSON.stringify(target)}`);
  return src.replaceAll(target, replacement);
}

function instrumentWorker(src) {
  let out = `const __origFetch = self.fetch.bind(self);
self.__hdrFetches = [];
self.__hdrInFlight = 0;
self.__hdrMaxConc = 0;
self.__runT0 = 0;
self.fetch = async (...args) => {
  const tStart = performance.now() - self.__runT0;
  self.__hdrInFlight++;
  if (self.__hdrInFlight > self.__hdrMaxConc) self.__hdrMaxConc = self.__hdrInFlight;
  try {
    const resp = await __origFetch(...args);
    const tHeaders = performance.now() - self.__runT0;
    const cl = Number(resp.headers.get("content-length") || 0);
    self.__hdrFetches.push({ tStart: Math.round(tStart), tHeaders: Math.round(tHeaders), bytes: cl });
    return resp;
  } finally {
    self.__hdrInFlight--;
  }
};
` + src;

  if (forceK !== null) {
    out = replaceOnce(
      out,
      "const cap = Number.isInteger(o.decodeWorkers) ? Math.max(0, o.decodeWorkers) : hw;",
      `const cap = ${forceK};`,
      "worker.decodeWorkersCap",
    );
  }

  out = replaceOnce(
    out,
    "let firstEmitMs = null;",
    `let firstEmitMs = null;
  self.__runT0 = t0;
  self.__hdrFetches = [];
  self.__hdrMaxConc = 0;
  const prof = {
    viewMs: null, pollPreViewMs: 0, pollStreamMs: 0, pollCount: 0,
    pollByCode: {},
    installMs: 0, drawMs: 0, drawCount: 0, commitMs: 0, readSketchMs: 0,
    decodeMsgMs: 0, decodeMsgCount: 0, uploadMsTotal: 0,
  };
  self.__prof = prof;`,
    "worker.profInit",
  );

  out = replaceOnce(
    out,
    "const rec = abi.poll(spent ? 0 : 1_000_000);",
    `const __tp = performance.now(); const rec = abi.poll(spent ? 0 : 1_000_000); const __dp = performance.now() - __tp;
      prof.pollCount++;
      const __c = rec.code;
      const __e = prof.pollByCode[__c] || (prof.pollByCode[__c] = { n: 0, ms: 0 });
      __e.n++; __e.ms += __dp;
      if (prof.viewMs === null) prof.pollPreViewMs += __dp; else prof.pollStreamMs += __dp;`,
    "worker.poll",
  );

  out = replaceOnce(
    out,
    "const bytes = abi.view(rec.query);",
    `if (prof.viewMs === null) prof.viewMs = performance.now() - t0;
        const bytes = abi.view(rec.query);`,
    "worker.view",
  );

  out = replaceOnce(
    out,
    "  function installManifest() {",
    `  function installManifest() {
    const __ti = performance.now();
    try { return __installManifestInner(); } finally { prof.installMs += performance.now() - __ti; }
  }
  function __installManifestInner() {`,
    "worker.installManifest",
  );

  out = replaceOnce(
    out,
    `      const start = performance.now();
      const rec = abi.poll(0);
      const code = rec.code;
      slice.charge(performance.now() - start);`,
    `      const start = performance.now();
      const rec = abi.poll(0);
      const code = rec.code;
      const __dp = performance.now() - start;
      prof.pollCount++;
      const __e = prof.pollByCode[code] || (prof.pollByCode[code] = { n: 0, ms: 0 });
      __e.n++; __e.ms += __dp;
      if (prof.viewMs === null) prof.pollPreViewMs += __dp; else prof.pollStreamMs += __dp;
      slice.charge(__dp);`,
    "worker.dispatchOnlyPoll",
  );

  out = replaceOnce(
    out,
    "return native.draw(curBounds, canvas.width, canvas.height, meshOverlay, options);",
    `const __td = performance.now(); const __dr = native.draw(curBounds, canvas.width, canvas.height, meshOverlay, options); if (self.__prof) { self.__prof.drawMs += performance.now() - __td; self.__prof.drawCount++; } return __dr;`,
    "worker.nativeDraw",
  );

  out = replaceAllChecked(
    out,
    "uploadMs += work;",
    "uploadMs += work; prof.uploadMsTotal += work;",
    "worker.uploadMs",
  );

  out = replaceOnce(
    out,
    "native.commit(canvas.width, canvas.height);",
    "const __tc = performance.now(); native.commit(canvas.width, canvas.height); prof.commitMs += performance.now() - __tc;",
    "worker.nativeCommit",
  );

  out = replaceOnce(
    out,
    "const sketch = nativeMode ? readSketch(style(), rec.query) : null;",
    "const __ts = performance.now(); const sketch = nativeMode ? readSketch(style(), rec.query) : null; prof.readSketchMs += performance.now() - __ts;",
    "worker.readSketch",
  );

  out = replaceOnce(
    out,
    "          firstPaintMs,\n          totalBytesIn,",
    `          firstPaintMs, prof: { ...prof, hdrFetches: self.__hdrFetches, hdrMaxConc: self.__hdrMaxConc },
          totalBytesIn,`,
    "worker.doneMessage",
  );

  out = replaceOnce(
    out,
    'if (m.type === "strip") decodePool.charge(performance.now()-start, () => wasm.rg_decode_backlog(abi.handle));',
    `if (self.__prof) { self.__prof.decodeMsgMs += performance.now() - start; self.__prof.decodeMsgCount++; }
  if (m.type === "strip") decodePool.charge(performance.now()-start, () => wasm.rg_decode_backlog(abi.handle));`,
    "worker.decodeMsg",
  );

  return out;
}

function instrumentDecodeWorker(src) {
  let d = src;
  d = replaceOnce(
    d,
    "let fixedBytes = 0,",
    "let __decIngestMs = 0, __decNextMs = 0, __decFetchMs = 0, __decReadMs = 0, __decBytes = 0, __decFetches = 0, fixedBytes = 0,",
    "decodeWorker.init",
  );
  d = replaceOnce(
    d,
    "const kind = x.rg_dec_next(dec, credits.size ? slabBytes : 0, hdr);",
    "const __tn = performance.now(); const kind = x.rg_dec_next(dec, credits.size ? slabBytes : 0, hdr); __decNextMs += performance.now() - __tn;",
    "decodeWorker.next",
  );
  d = replaceOnce(
    d,
    "const rc = withBytes(part, (p, n) => x.rg_dec_ingest(dec, fetchId, p, n));",
    "const __ti = performance.now(); const rc = withBytes(part, (p, n) => x.rg_dec_ingest(dec, fetchId, p, n)); __decIngestMs += performance.now() - __ti; if (rc === 0) __decBytes += part.length;",
    "decodeWorker.ingest",
  );
  d = replaceOnce(
    d,
    "headersAt = performance.now();",
    "headersAt = performance.now(); __decFetches++; __decFetchMs += headersAt - started;",
    "decodeWorker.headers",
  );
  d = replaceOnce(
    d,
    "const { done, value } = await read();",
    "const __tr0 = performance.now(); const { done, value } = await read(); __decReadMs += performance.now() - __tr0;",
    "decodeWorker.read",
  );
  d = replaceOnce(
    d,
    "used: fixedBytes + x.rg_dec_used(dec),",
    "used: fixedBytes + x.rg_dec_used(dec), prof: { ingestMs: __decIngestMs, nextMs: __decNextMs, fetchMs: __decFetchMs, readMs: __decReadMs, bytes: __decBytes, fetches: __decFetches },",
    "decodeWorker.endMessage",
  );
  return d;
}

function instrumentDecodePool(src) {
  let p = src;
  p = replaceOnce(
    p,
    "lane.peakUsed = m.peakUsed;",
    "lane.peakUsed = m.peakUsed; if (m.prof) lane.prof = m.prof;",
    "decodePool.laneProf",
  );
  p = replaceOnce(
    p,
    "workers: ready.map(({ worker, startupMs, memBytes, held, caps }) => ({",
    "workers: ready.map(({ worker, startupMs, memBytes, held, caps, prof }) => ({ prof,",
    "decodePool.counters",
  );
  return p;
}

function observe() {
  const state = (window.trace = {
    start: performance.now(),
    draws: 0,
    stacPages: [],
    workerPostMs: null,
  });
  const origFetch = window.fetch.bind(window);
  window.fetch = async (...args) => {
    const t0 = performance.now() - state.start;
    const entry = { t0: Math.round(t0), tHeaders: null, t1: null, ms: null };
    state.stacPages.push(entry);
    const resp = await origFetch(...args);
    const tHeaders = performance.now() - state.start;
    entry.tHeaders = Math.round(tHeaders);
    entry.t1 = Math.round(tHeaders);
    entry.ms = Math.round(tHeaders - t0);
    for (const method of ["json", "text", "arrayBuffer", "bytes", "blob"]) {
      if (typeof resp[method] !== "function") continue;
      const orig = resp[method].bind(resp);
      resp[method] = async (...mArgs) => {
        try {
          return await orig(...mArgs);
        } finally {
          const tEnd = performance.now() - state.start;
          entry.t1 = Math.round(tEnd);
          entry.ms = Math.round(tEnd - t0);
        }
      };
    }
    return resp;
  };
  window.Worker = class extends Worker {
    constructor(...args) {
      super(...args);
      this.addEventListener("message", ({ data: m }) => {
        if (["fatal", "error", "renderError"].includes(m.type)) state.error = m.message || m.type;
        if (m.type !== "done" || m.viewportId !== state.id) return;
        const { fullDraws, strips } = m.proof;
        state.result = {
          totalMs: Math.round(performance.now() - state.start),
          preWorkerMs: Math.round((state.workerPostMs ?? state.start) - state.start),
          stacPages: state.stacPages,
          workerMs: Math.round(m.elapsedMs),
          firstEmitMs: m.firstEmitMs != null ? Math.round(m.firstEmitMs) : null,
          firstPaintMs: m.firstPaintMs != null ? Math.round(m.firstPaintMs) : null,
          scenes: state.scenes,
          draws: fullDraws - state.draws,
          strips,
          gets: m.httpGets,
          bytesMeta: m.stats.bytesMeta,
          bytesBlocks: m.stats.bytesBlocks,
          totalPlannedBytes: m.stats.totalPlannedBytes,
          blocksFetched: m.stats.blocksFetched,
          httpBlockFetches: m.stats.httpBlockFetches,
          decodePool: m.proof.decodePool,
          prof: m.prof,
        };
      });
    }
    postMessage(m, ...rest) {
      if (m.type === "nativeMosaic3857") {
        state.id = m.viewportId;
        state.scenes = m.scenes.length;
        state.workerPostMs = performance.now();
        state.result = null;
      }
      super.postMessage(m, ...rest);
    }
  };
}

const r1 = (n) => (n == null ? null : Math.round(n * 10) / 10);

function summarizeStacWallMs(stacPages) {
  if (!stacPages?.length) return 0;
  const firstStart = Math.min(...stacPages.map((p) => p.t0));
  const lastEnd = Math.max(...stacPages.map((p) => p.t1 ?? p.tHeaders ?? p.t0));
  return Math.max(0, Math.round(lastEnd - firstStart));
}

function summarizeHeaders(prof) {
  const hf = prof?.hdrFetches ?? [];
  const ends = hf.map((x) => x.tHeaders).sort((a, b) => a - b);
  const pct = (p) => (ends.length ? ends[Math.min(ends.length - 1, Math.floor(ends.length * p))] : null);
  return {
    count: hf.length,
    maxConc: prof?.hdrMaxConc ?? 0,
    firstMs: ends[0] ?? null,
    p10: pct(0.1),
    p50: pct(0.5),
    p90: pct(0.9),
    lastMs: ends.length ? ends[ends.length - 1] : null,
  };
}

function roundPollByCode(byCode) {
  const out = {};
  for (const [code, entry] of Object.entries(byCode ?? {})) {
    out[code] = { n: entry.n, ms: r1(entry.ms) };
  }
  return out;
}

function deltaDecodeWorkers(workers, prevByWorker) {
  const out = [];
  for (const w of workers ?? []) {
    const p = w.prof;
    if (!p) {
      out.push({ worker: w.worker, ingestMs: 0, nextMs: 0, fetchMs: 0, readMs: 0, bytes: 0, fetches: 0 });
      continue;
    }
    const prev = prevByWorker.get(w.worker);
    const diff = (cur, old) => (old != null && cur >= old ? cur - old : cur);
    out.push({
      worker: w.worker,
      ingestMs: r1(diff(p.ingestMs, prev?.ingestMs)),
      nextMs: r1(diff(p.nextMs, prev?.nextMs)),
      fetchMs: r1(diff(p.fetchMs, prev?.fetchMs)),
      readMs: r1(diff(p.readMs, prev?.readMs)),
      bytes: diff(p.bytes, prev?.bytes),
      fetches: diff(p.fetches, prev?.fetches),
    });
    prevByWorker.set(w.worker, { ...p });
  }
  return out;
}

function fmtBytes(b) {
  if (b == null) return "-";
  if (b >= 1048576) return (b / 1048576).toFixed(2) + "M";
  if (b >= 1024) return (b / 1024).toFixed(1) + "K";
  return b + "B";
}

function fmtMs(v) {
  return v == null ? "-" : String(Math.round(v));
}

function fmtMs1(v) {
  return v == null ? "-" : v.toFixed(1);
}

function pad(s, width, align = "right") {
  const str = String(s);
  return align === "left" ? str.padEnd(width) : str.padStart(width);
}

function printSummaryTable(records) {
  const cols = [
    ["scenario/step", "left", (r) => `${r.scenario}/${r.step}`],
    ["total", "right", (r) => fmtMs(r.totalMs)],
    ["preW", "right", (r) => fmtMs(r.preWorkerMs)],
    ["stac", "right", (r) => fmtMs(r.stacWallMs)],
    ["work", "right", (r) => fmtMs(r.workerMs)],
    ["view", "right", (r) => fmtMs(r.viewMs)],
    ["emit", "right", (r) => fmtMs(r.firstEmitMs)],
    ["paint", "right", (r) => fmtMs(r.firstPaintMs)],
    ["hdr(n/c/p50/last)", "right", (r) =>
      r.hdrSummary.count
        ? `${r.hdrSummary.count}/${r.hdrSummary.maxConc}/${fmtMs(r.hdrSummary.p50)}/${fmtMs(r.hdrSummary.lastMs)}`
        : "0"],
    ["pollPre", "right", (r) => fmtMs1(r.pollPreViewMs)],
    ["pollStr", "right", (r) => fmtMs1(r.pollStreamMs)],
    ["inst", "right", (r) => fmtMs1(r.installMs)],
    ["upl", "right", (r) => fmtMs1(r.uploadMsTotal)],
    ["draw", "right", (r) => fmtMs1(r.drawMs)],
    ["cmit", "right", (r) => fmtMs1(r.commitMs)],
    ["skch", "right", (r) => fmtMs1(r.readSketchMs)],
    ["dMsg", "right", (r) => fmtMs1(r.decodeMsgMs)],
    ["GETs", "right", (r) => String(r.gets)],
    ["meta", "right", (r) => fmtBytes(r.bytesMeta)],
    ["blks", "right", (r) => fmtBytes(r.bytesBlocks)],
    ["plan", "right", (r) => fmtBytes(r.totalPlannedBytes)],
    ["ovlp", "right", (r) => fmtBytes(r.overlapBytes)],
  ];

  const rows = records.map((r) => cols.map(([, , fn]) => fn(r)));
  const widths = cols.map(([hdr], i) => Math.max(hdr.length, ...rows.map((row) => row[i].length)));

  console.log(cols.map(([hdr, align], i) => pad(hdr, widths[i], align)).join("  "));
  console.log(widths.map((w) => "-".repeat(w)).join("  "));
  for (const row of rows) {
    console.log(row.map((cell, i) => pad(cell, widths[i], cols[i][1])).join("  "));
  }

  const withDec = records.filter((r) => r.decWorkers.some((w) => w.fetches > 0 || w.bytes > 0 || w.ingestMs > 0));
  if (withDec.length) {
    console.log("\nDecode workers (per-step delta: worker ingest/next/fetch/read ms, bytes, fetches):");
    for (const r of withDec) {
      const parts = r.decWorkers
        .filter((w) => w.fetches > 0 || w.bytes > 0 || w.ingestMs > 0)
        .map((w) =>
          `w${w.worker}: ing=${fmtMs1(w.ingestMs)} nxt=${fmtMs1(w.nextMs)} fch=${fmtMs1(w.fetchMs)} rd=${fmtMs1(w.readMs)} ${fmtBytes(w.bytes)}/${w.fetches}req`,
        );
      console.log(`  ${pad(`${r.scenario}/${r.step}`, 20, "left")}  ${parts.join(" | ")}`);
    }
  }
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, "http://localhost");
  const [, path] =
    url.pathname.match(/^\/app\/(stac-mosaic\.html|wasm\/rg_wasm\.wasm|[\w-]+(?:\/[\w-]+)*\.m?js)$/) ?? [];
  if (!path) return res.writeHead(404).end();
  const html = path === "stac-mosaic.html";
  try {
    const bytes = await readFile(path.endsWith(".wasm") ? wasmPath : resolve(root, "js", html ? "demo" : ".", path));
    res.setHeader(
      "Content-Type",
      html ? "text/html" : path.endsWith(".wasm") ? "application/wasm" : "text/javascript",
    );
    if (html && url.searchParams.get("scenario") === "tahoe") {
      let out = bytes.toString();
      out = replaceOnce(out, 'value="auto" selected', 'value="auto"', "html.tahoe.unselectAuto");
      out = replaceOnce(out, 'value="8">', 'value="8" selected>', "html.tahoe.select8");
      return res.end(out);
    }
    if (html && url.searchParams.get("scenario") === "wide64") {
      let out = bytes.toString();
      out = replaceOnce(out, 'value="auto" selected', 'value="auto"', "html.wide64.unselectAuto");
      out = replaceOnce(out, 'value="64"', 'value="64" selected', "html.wide64.select64");
      out = replaceOnce(out, "res: initPreset.res", "res: initPreset.res * 1.6 ** 3", "html.wide64.res");
      return res.end(out);
    }
    if (path === "host/worker.js") return res.end(instrumentWorker(bytes.toString()));
    if (path === "host/decode_worker.js") return res.end(instrumentDecodeWorker(bytes.toString()));
    if (path === "host/decode_pool.js") return res.end(instrumentDecodePool(bytes.toString()));
    res.end(bytes);
  } catch (err) {
    if (err?.code === "ENOENT") return res.writeHead(404).end();
    console.error("Server error:", err);
    res.writeHead(500).end(String(err));
  }
});

await new Promise((done) => server.listen(0, "127.0.0.1", done));
const origin = "http://127.0.0.1:" + server.address().port;
let browser;

try {
  browser = await chromium.launch({
    args: process.platform === "darwin" ? ["--use-angle=metal", "--enable-gpu"] : ["--enable-unsafe-swiftshader"],
  });

  const allRecords = [];

  for (const scenario of selected) {
    const steps = SCENARIOS[scenario];
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    const context = page.context();
    const ranges = [];
    let stepIndex = 0;
    context.on("request", (req) => {
      const m = req.headers().range?.match(/^bytes=(\d+)-(\d+)$/);
      if (m) ranges.push([stepIndex, req.url(), Number(m[1]), Number(m[2]) + 1]);
    });

    const failure = Promise.withResolvers();
    if (archive) {
      await context.route(
        (url) => url.origin !== origin,
        async (route) => {
          try {
            await archive.serve(route);
          } catch (error) {
            failure.reject(error);
            await route.abort().catch(() => {});
          }
        },
      );
    }
    page.on("pageerror", (error) => console.error(scenario, error.message));

    const prevDecWorkers = new Map();
    const stepRecords = [];
    try {
      await page.addInitScript(observe);
      await Promise.race([failure.promise, page.goto(`${origin}/app/stac-mosaic.html?scenario=${scenario}`)]);

      for (const [idx, step] of steps.entries()) {
        stepIndex = idx;
        if (step !== "cold") {
          await page.evaluate(
            ({ action, auto }) => {
              if (!auto) document.querySelector("#autoFetchOnPan").checked = false;
              Object.assign(window.trace, {
                result: null,
                start: performance.now(),
                stacPages: [],
                workerPostMs: null,
              });
              if (action === "alps" || action === "grand-canyon") {
                const preset = document.getElementById("jumpPreset");
                preset.value = action;
                preset.dispatchEvent(new Event("change"));
              } else if (!action.startsWith("pan")) {
                document.getElementById(action === "return" || action.endsWith("Out") ? "zoomOut" : "zoomIn").click();
              }
            },
            { action: step, auto: scenario === "auto" },
          );
          if (step.startsWith("pan")) {
            const left = scenario === "wide64" ? 770 : 610;
            await page.mouse.move(step === "pan" ? 850 : left, 450);
            await page.mouse.down();
            await page.mouse.move(step === "pan" ? left : 850, 450, { steps: 8 });
            await page.mouse.up();
          }
        }

        await Promise.race([
          failure.promise,
          page.waitForFunction(
            () => window.trace.error || (window.trace.result && !document.querySelector("#queryBtn").disabled),
            null,
            { timeout: scenario === "wide64" ? 240000 : 120000 },
          ),
        ]);

        const { result, error } = await page.evaluate(() => {
          const s = window.trace;
          if (s.result) s.draws += s.result.draws;
          return { result: s.result, error: s.error };
        });
        if (error) throw new Error(`${scenario}/${step}: ${error}`);

        assert.ok(result.prof && typeof result.prof === "object", `${scenario}/${step}: missing worker profile data`);
        const prof = result.prof;
        stepRecords.push({
          k: forceK ?? "default",
          scenario,
          step,
          totalMs: result.totalMs,
          preWorkerMs: result.preWorkerMs,
          stacWallMs: summarizeStacWallMs(result.stacPages),
          stacPages: result.stacPages,
          workerMs: result.workerMs,
          viewMs: r1(prof.viewMs),
          firstEmitMs: result.firstEmitMs,
          firstPaintMs: result.firstPaintMs,
          hdrSummary: summarizeHeaders(prof),
          pollPreViewMs: r1(prof.pollPreViewMs ?? 0),
          pollStreamMs: r1(prof.pollStreamMs ?? 0),
          pollCount: prof.pollCount ?? 0,
          pollByCode: roundPollByCode(prof.pollByCode),
          installMs: r1(prof.installMs ?? 0),
          uploadMsTotal: r1(prof.uploadMsTotal ?? 0),
          drawMs: r1(prof.drawMs ?? 0),
          drawCount: prof.drawCount ?? 0,
          commitMs: r1(prof.commitMs ?? 0),
          readSketchMs: r1(prof.readSketchMs ?? 0),
          decodeMsgMs: r1(prof.decodeMsgMs ?? 0),
          decodeMsgCount: prof.decodeMsgCount ?? 0,
          decWorkers: deltaDecodeWorkers(result.decodePool?.workers, prevDecWorkers),
          scenes: result.scenes,
          draws: result.draws,
          strips: result.strips,
          gets: result.gets,
          bytesMeta: result.bytesMeta,
          bytesBlocks: result.bytesBlocks,
          totalPlannedBytes: result.totalPlannedBytes,
          overlapBytes: 0,
          blocksFetched: result.blocksFetched,
          httpBlockFetches: result.httpBlockFetches,
        });
      }

      const overlap = overlapByStep(ranges, steps.length);
      for (const [i, rec] of stepRecords.entries()) {
        rec.overlapBytes = overlap[i];
        if (values.json) console.log(JSON.stringify(rec));
        allRecords.push(rec);
      }
    } finally {
      await page.close();
    }
  }

  if (!values.json) printSummaryTable(allRecords);
} finally {
  await browser?.close();
  server.close();
}
