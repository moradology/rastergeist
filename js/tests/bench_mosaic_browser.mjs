// Run via scripts/bench-mosaic.sh. Use the actual demo, worker and GL renderer.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { chromium } from "playwright";
import { execFileSync } from "node:child_process";
import { basename, resolve } from "node:path";
import { parseArgs } from "node:util";

const { values, positionals: [base] } = parseArgs({
  allowPositionals: true,
  options: { scenario: { type: "string", default: "all" }, runs: { type: "string", default: "3" }, "max-ratio": { type: "string" } },
});
const runs = Number(values.runs), limit = Number(values["max-ratio"] ?? Infinity);
assert.ok(base && Number.isSafeInteger(runs) && runs > 0 && limit > 0);
const scenarios = {
  wide64: ["cold", "pan", "panBack"],
  tahoe: ["cold", "zoom", "return", "revisit", "pan"],
};
const selected = values.scenario === "all" ? Object.keys(scenarios) : [values.scenario];
for (const key of selected) assert.ok(Object.hasOwn(scenarios, key), "Use --scenario wide64, tahoe or all");
const builds = {
  oracle: { root: base, wasm: resolve(base, "oracle.wasm") },
  candidate: { root: process.cwd(), wasm: resolve("target/mosaic-oracle/candidate.wasm") },
};

// Keep the same origin for both runs. Each gets a new browser context and HTTP cache.
const server = createServer(async (req, res) => {
  const url = new URL(req.url, "http://localhost");
  const [, name, path] = url.pathname.match(
    /^\/(oracle|candidate)\/(stac-mosaic\.html|wasm\/rg_wasm\.wasm|[\w-]+(?:\/[\w-]+)*\.m?js)$/,
  ) ?? [];
  if (!name) return res.writeHead(404).end();
  const { root, wasm } = builds[name];
  const html = path === "stac-mosaic.html";
  try {
    const bytes = await readFile(path.endsWith(".wasm") ? wasm : resolve(root, "js", html ? "demo" : ".", path));
    res.setHeader("Content-Type", html ? "text/html" : path.endsWith(".wasm") ? "application/wasm" : "text/javascript");
    // Configure the first view before the demo starts discovery. Leave the
    // footprint filter, renderer, memory budgets and live STAC query intact.
    if (html && url.searchParams.get("scenario") === "tahoe") {
      return res.end(bytes.toString().replace('value="auto" selected', 'value="auto"').replace('value="8">', 'value="8" selected>'));
    }
    if (html && url.searchParams.get("scenario") === "wide64") {
      return res.end(bytes.toString()
        .replace('value="auto" selected', 'value="auto"')
        .replace('value="8" selected', 'value="8"')
        .replace('value="64"', 'value="64" selected')
        .replace("res: initPreset.res", "res: initPreset.res * 1.6 ** 3"));
    }
    res.end(bytes);
  } catch {
    res.writeHead(404).end();
  }
});

// Measure completion at the browser message boundary, before Playwright polling.
// Ignore stale completions. Counters such as fullDraws accumulate across views.
function observe() {
  const state = window.trace = { start: 0, draws: 0 };
  window.Worker = class extends Worker {
    constructor(...args) {
      super(...args);
      this.addEventListener("message", ({ data: m }) => {
        if (["fatal", "error", "renderError"].includes(m.type)) state.error = m.message || m.type;
        if (m.type === "progress" && m.viewportId === state.id && m.elapsedMs >= state.nextReport) {
          state.nextReport = m.elapsedMs + 30000;
          console.info("mosaic progress", Math.round(m.elapsedMs), "ms", m.fragsEmitted, "strips", m.httpGets, "GETs");
        }
        if (m.type !== "done" || m.viewportId !== state.id) return;
        const { fullDraws, strips, gpuBytes } = m.proof;
        state.result = {
          ms: Math.round(performance.now() - state.start),
          workerMs: Math.round(m.elapsedMs), firstEmitMs: m.firstEmitMs ?? null,
          scenes: state.scenes, lastFrameScenes: m.proof.scenesDrawn,
          draws: fullDraws - state.draws, strips, gpuBytes,
          gets: m.httpGets, bytes: m.stats.bytesBlocks,
          check: { ...state.view, valid: m.sketch.valid, histogram: Array.from(m.histogram) },
        };
        state.draws = fullDraws;
      });
    }
    postMessage(m, ...rest) {
      if (m.type === "nativeMosaic3857") {
        state.id = m.viewportId;
        state.scenes = m.scenes.length;
        state.nextReport = 30000;
        state.view = { sources: m.sources, bounds: m.bounds, width: m.width, height: m.height };
        state.result = null;
      }
      super.postMessage(m, ...rest);
    }
  };
}

async function trace(browser, name, run, scenario) {
  const steps = scenarios[scenario];
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const results = {};
  page.on("console", msg => {
    if (msg.text().startsWith("mosaic progress")) console.error(scenario, name, msg.text());
  });
  page.on("pageerror", error => console.error(name, error.message));
  try {
    await page.addInitScript(observe);
    await page.goto("http://127.0.0.1:" + server.address().port + "/" + name + "/stac-mosaic.html?scenario=" + scenario);
    for (const step of steps) {
      if (step !== "cold") {
        await page.evaluate(action => {
          document.querySelector("#autoFetchOnPan").checked = false;
          window.trace.result = null;
          window.trace.start = performance.now();
          if (!action.startsWith("pan")) document.getElementById(action === "return" ? "zoomOut" : "zoomIn").click();
        }, step);
        if (step.startsWith("pan")) {
          const left = scenario === "wide64" ? 770 : 610;
          await page.mouse.move(step === "pan" ? 850 : left, 450);
          await page.mouse.down();
          await page.mouse.move(step === "pan" ? left : 850, 450, { steps: 8 });
          await page.mouse.up();
        }
      }
      try {
        await page.waitForFunction(() => window.trace.result || window.trace.error, null, {
          timeout: scenario === "wide64" ? 240000 : 90000,
        });
      } catch (error) {
        const status = await page.locator("#status").textContent({ timeout: 1000 }).catch(() => "");
        throw Error([scenario, name, step, status, error.message].join(" "));
      }
      const { result, error } = await page.evaluate(() => window.trace);
      if (error) throw Error([scenario, name, step, error].join(" "));
      const { check, ...metrics } = result;
      assert.ok(check.valid > 0 && check.histogram.length && check.sources.length, "Empty mosaic");
      if (scenario === "wide64") {
        assert.equal(result.scenes, 64, name + " " + step + " must submit 64 scenes");
        assert.equal(new Set(check.sources).size, 128, "Expected distinct red and NIR assets for all 64 scenes");
      }
      results[step] = result;
      console.log(JSON.stringify({ run, scenario, name, step, ...metrics, valid: check.valid }));
    }
    if (scenario === "wide64") {
      const { bounds, width } = results.cold.check;
      assert.ok(Math.abs((bounds[2] - bounds[0]) / width - 983.04) < 1e-6);
      assert.ok(Math.abs(results.pan.check.bounds[0] - bounds[0] - 80 * 983.04) < 1e-6, "Expected an 80px pan");
      assert.deepEqual(results.panBack.check, results.cold.check, "Return pan changed the scene stack or analytics");
    } else {
      assert.deepEqual(results.revisit.check, results.zoom.check);
      assert.notDeepEqual(results.pan.check.bounds, results.zoom.check.bounds);
    }
    return results;
  } finally {
    await page.close();
  }
}

const median = xs => {
  const sorted = xs.slice().sort((a, b) => a - b);
  return (sorted[Math.floor((xs.length - 1) / 2)] + sorted[Math.floor(xs.length / 2)]) / 2;
};

await new Promise(done => server.listen(0, "127.0.0.1", done));
let browser;
try {
  browser = await chromium.launch({
    args: process.platform === "darwin" ? ["--use-angle=metal", "--enable-gpu"] : ["--enable-unsafe-swiftshader"],
  });
  const candidateHead = execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
  console.log(JSON.stringify({ oracle: basename(base), candidateHead, chromium: browser.version(), platform: process.platform, runs }));
  for (const scenario of selected) {
    const steps = scenarios[scenario], samples = [];
    for (let run = 1; run <= runs; run++) {
      const pair = {};
      for (const name of run % 2 ? ["oracle", "candidate"] : ["candidate", "oracle"]) {
        pair[name] = await trace(browser, name, run, scenario);
      }
      for (const step of steps) {
        assert.deepEqual(pair.candidate[step].check, pair.oracle[step].check, "Different inputs or analytics at " + step);
      }
      samples.push(pair);
    }
    for (const step of steps) {
      const oracleMs = median(samples.map(p => p.oracle[step].ms));
      const candidateMs = median(samples.map(p => p.candidate[step].ms));
      const ratio = candidateMs / oracleMs;
      console.log(JSON.stringify({ scenario, step, oracleMs, candidateMs, ratio, exceedsLimit: limit === Infinity ? null : ratio > limit }));
      if (ratio > limit) process.exitCode = 1;
    }
  }
} finally {
  await browser?.close();
  server.close();
}
