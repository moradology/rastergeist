// Run via scripts/bench-mosaic.sh. Use the actual demo, worker and GL renderer.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { chromium } from "playwright";
import { execFileSync } from "node:child_process";
import { basename, resolve } from "node:path";
import { parseArgs } from "node:util";

import { checkWideStack, overlapByStep, summarizeStep } from "./paired_ci.mjs";
import { recording } from "./mosaic_replay.mjs";

const { values, positionals: [base] } = parseArgs({
  allowPositionals: true,
  options: {
    mode: { type: "string", default: "ratio" }, aa: { type: "boolean" },
    record: { type: "string" }, replay: { type: "string" },
    scenario: { type: "string", default: "all" }, runs: { type: "string", default: "3" }, "max-ratio": { type: "string" },
  },
});
const runs = Number(values.runs), limit = Number(values["max-ratio"] ?? Infinity);
assert.ok(base && Number.isSafeInteger(runs) && runs > 0 && limit > 0);
const explore = values.mode === "explore";
assert.ok(explore || values.mode === "ratio", "Use --mode ratio or explore");
assert.ok(!explore || runs <= 500, "Use at most 500 pairs");
assert.ok(!values.aa || explore, "Use --aa with --mode explore");
assert.ok(!values.record || (!values.replay && runs === 1), "Record one pair without --replay");
const scenarios = {
  wide64: ["cold", "pan", "panBack"],
  auto: ["cold", "pan", "panBack", "zoom", "return", "revisit",
    "alps", "alpsOut", "alpsIn", "grand-canyon", "canyonOut", "canyonIn"],
  tahoe: ["cold", "zoom", "return", "revisit", "pan"],
};
const selected = values.scenario === "all" ? ["wide64", "tahoe"] : [values.scenario];
for (const key of selected) assert.ok(Object.hasOwn(scenarios, key), "Use --scenario wide64, tahoe, auto or all");
const builds = {
  oracle: { root: base, wasm: resolve(base, "oracle.wasm") },
  candidate: { root: process.cwd(), wasm: resolve("target/mosaic-oracle/candidate.wasm") },
};

if (values.aa) builds.candidate = builds.oracle;
if (selected.includes("auto")) {
  for (const { root } of Object.values(builds)) {
    assert.match(await readFile(resolve(root, "js/demo/stac-mosaic.html"), "utf8"),
      /value="auto" selected/, "Auto requires a recent MOSAIC_BASE such as e0770bb");
  }
}
const archive = values.record || values.replay
  ? await recording(values.record || values.replay, !!values.record) : null;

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
      });
    }
    postMessage(m, ...rest) {
      if (m.type === "nativeMosaic3857") {
        state.id = m.viewportId;
        state.scenes = m.scenes.length;
        state.nextReport = 30000;
        // Compare ordered input groups across revisions with different scene metadata.
        state.view = {
          stack: m.scenes.map(scene => scene.inputs.map(input => [input.url, input.band])),
          sources: m.sources, bounds: m.bounds, width: m.width, height: m.height,
        };
        state.result = null;
      }
      super.postMessage(m, ...rest);
    }
  };
}

async function trace(browser, name, run, scenario) {
  const steps = scenarios[scenario];
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const results = {}, requests = [];
  const context = page.context();
  const origin = "http://127.0.0.1:" + server.address().port;
  let stepIndex = 0;
  context.on("request", req => {
    const range = req.headers().range?.match(/^bytes=(\d+)-(\d+)$/);
    if (range) requests.push([stepIndex, req.url(), Number(range[1]), Number(range[2]) + 1]);
  });
  const failure = Promise.withResolvers();
  if (archive) {
    await context.route(url => url.origin !== origin, async route => {
      try {
        await archive.serve(route);
      } catch (error) {
        failure.reject(error);
        await route.abort().catch(() => {});
      }
    });
  }
  page.on("console", msg => {
    if (msg.text().startsWith("mosaic progress")) console.error(scenario, name, msg.text());
  });
  page.on("pageerror", error => console.error(name, error.message));
  try {
    await page.addInitScript(observe);
    await Promise.race([failure.promise, page.goto(`${origin}/${name}/stac-mosaic.html?scenario=${scenario}`)]);
    if (scenario === "auto") assert.equal(await page.inputValue("#maxScenes"), "auto");
    for (const [index, step] of steps.entries()) {
      stepIndex = index;
      if (step !== "cold") {
        await page.evaluate(({ action, auto }) => {
          if (!auto) document.querySelector("#autoFetchOnPan").checked = false;
          window.trace.result = null;
          window.trace.start = performance.now();
          if (action === "alps" || action === "grand-canyon") {
            const preset = document.getElementById("jumpPreset");
            preset.value = action;
            preset.dispatchEvent(new Event("change"));
          } else if (!action.startsWith("pan")) {
            document.getElementById(action === "return" || action.endsWith("Out") ? "zoomOut" : "zoomIn").click();
          }
        }, { action: step, auto: scenario === "auto" });
        if (step.startsWith("pan")) {
          const left = scenario === "wide64" ? 770 : 610;
          await page.mouse.move(step === "pan" ? 850 : left, 450);
          await page.mouse.down();
          await page.mouse.move(step === "pan" ? left : 850, 450, { steps: 8 });
          await page.mouse.up();
        }
      }
      try {
        await Promise.race([failure.promise, page.waitForFunction(() =>
          window.trace.error || (window.trace.result && !document.querySelector("#queryBtn").disabled), null, {
          timeout: scenario === "wide64" ? 240000 : 90000,
        })]);
      } catch (error) {
        const status = await page.locator("#status").textContent({ timeout: 1000 }).catch(() => "");
        throw Error([scenario, name, step, status, error.message].join(" "));
      }
      // Include draws from any cached preview replaced by a final STAC render.
      const { result, error } = await page.evaluate(() => {
        const state = window.trace;
        if (state.result) state.draws += state.result.draws;
        return { result: state.result, error: state.error };
      });
      if (error) throw Error([scenario, name, step, error].join(" "));
      const { check } = result;
      assert.ok(check.valid > 0 && check.histogram.length && check.sources.length, "Empty mosaic");
      if (scenario === "wide64") checkWideStack(result);
      results[step] = result;
    }
    if (scenario === "wide64") {
      const { bounds, width } = results.cold.check;
      assert.ok(Math.abs((bounds[2] - bounds[0]) / width - 983.04) < 1e-6);
      assert.ok(Math.abs(results.pan.check.bounds[0] - bounds[0] - 80 * 983.04) < 1e-6, "Expected an 80px pan");
      assert.deepEqual(results.panBack.check, results.cold.check, "Return pan changed the scene stack or analytics");
    } else if (scenario === "tahoe") {
      assert.deepEqual(results.revisit.check, results.zoom.check);
      assert.notDeepEqual(results.pan.check.bounds, results.zoom.check.bounds);
    }
    // Drain capture writes before saving the manifest. Replay stays routed until close.
    if (values.record) await Promise.race([failure.promise, context.unrouteAll({ behavior: "wait" })]);
    const overlap = overlapByStep(requests, steps.length);
    for (const [i, step] of steps.entries()) {
      results[step].overlapBytes = overlap[i];
      const { check, ...metrics } = results[step];
      console.log(JSON.stringify({ run, scenario, name, step, ...metrics, valid: check.valid }));
    }
    return results;
  } finally {
    await page.close();
  }
}

await new Promise(done => server.listen(0, "127.0.0.1", done));
let browser;
try {
  browser = await chromium.launch({
    args: process.platform === "darwin" ? ["--use-angle=metal", "--enable-gpu"] : ["--enable-unsafe-swiftshader"],
  });
  const candidateHead = values.aa ? basename(base) : execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
  console.log(JSON.stringify({ oracle: basename(base), candidateHead, chromium: browser.version(), platform: process.platform, runs,
    mode: values.mode, aa: !!values.aa, input: values.record ? "record" : values.replay ? "replay" : "live" }));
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
      const pairs = samples.map(p => ({ oracle: p.oracle[step], candidate: p.candidate[step] }));
      const summary = summarizeStep(pairs, explore ? steps.length : 0, values.aa);
      const exceedsLimit = limit === Infinity ? null : summary.ratio > limit;
      console.log(JSON.stringify({ scenario, step, ...summary, exceedsLimit }));
      if (exceedsLimit) process.exitCode = 1;
    }
  }
  if (values.record) await archive.save();
} finally {
  await browser?.close();
  server.close();
}
