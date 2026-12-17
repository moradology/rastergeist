// Cross-engine browser smoke suite against the built dist/ bundle.
//
//   ./scripts/build-pages.sh
//   cargo run --release -p rg-sim --example mosaic_bench -- --webgl-fixtures js/demo/fixtures
//   RG_BROWSER=firefox node js/tests/cross_browser_smoke.mjs [base-url]
//
// Without a base URL it serves dist/ itself on an ephemeral loopback port (js/demo/server.mjs
// --dist: application/wasm, HTTP 206 ranges). One JSON run record per engine goes to
// RG_RESULTS (default cross-browser-results/<engine>.json); js/tests/cross_browser_gate.mjs
// gates the set. Environment:
//   RG_BROWSER          chromium | firefox | webkit (default chromium)
//   RG_REQUIRE_NATIVE   1 (default): any non-native pass fails; 0 accepts reported fallbacks
//   RG_CASES            comma list of cases (default: all)
//   RG_CORRUPT_PIXEL=1  plant one wrong expected pixel (the run must fail: gate self-test)
//   RG_CASE_TIMEOUT_MS  per-case deadline (default 240000)
//   RG_HEADED=1, RG_VERBOSE=1
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createDemoServer } from "../demo/server.mjs";
import {
  CASE_EXPECTATIONS, RESULT_SCHEMA, browserName, capturePage, caseRecord, hostInfo, launchBrowser, validateRun,
} from "./playwright_launcher.mjs";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

/** Declared engine fallbacks (see the file's $comment). */
export async function loadExpectations() {
  return JSON.parse(await readFile(join(ROOT, "js/tests/cross_browser/expectations.json"), "utf8"));
}

// Every canonical case (js/tests/cross_browser/cases.js), in its declared order.
export const SMOKE_CASES = Object.freeze(Object.keys(CASE_EXPECTATIONS));

export async function runSmoke({
  name = browserName(), base = null, cases = SMOKE_CASES, requireNative = true, corrupt = false,
  caseTimeoutMs = 240_000, dist = join(ROOT, "dist"),
} = {}) {
  let server = null;
  if (!base) {
    server = createDemoServer({ dist });
    await new Promise((ok, fail) => server.once("error", fail).listen(0, "127.0.0.1", ok));
    base = `http://127.0.0.1:${server.address().port}`;
  }
  const run = { schema: RESULT_SCHEMA, browser: name, browserVersion: null, ...hostInfo(), requireNative,
    base, startedAt: new Date().toISOString(), cases: [], crashed: false, error: null, console: [], pageErrors: [] };
  let launched;
  try {
    launched = await launchBrowser({ name });
    run.browserVersion = launched.version;
    const page = await launched.browser.newPage();
    const log = capturePage(page);
    await page.goto(base + "/__rg_test__/smoke.html");
    await page.waitForFunction(() => window.rgSmoke, null, { timeout: 30_000 });
    for (const name of cases) {
      const started = Date.now();
      let raw, timer;
      try {
        raw = await Promise.race([
          page.evaluate(([n, o]) => window.rgSmoke.run(n, o), [name, { corrupt }]),
          new Promise((_, reject) => { timer = setTimeout(() => reject(Error(`timed out after ${caseTimeoutMs} ms`)), caseTimeoutMs); }),
        ]);
      } catch (error) {
        raw = { case: name, expect: CASE_EXPECTATIONS[name] ?? null, status: "failed", assertions: 0, error: String(error?.message ?? error) };
      } finally {
        clearTimeout(timer);
      }
      if (log.crashed) raw = { ...raw, status: "failed", error: "page crashed" };
      const record = caseRecord({ ...raw, case: name, browser: run.browser, os: run.os,
        elapsedMs: raw.elapsedMs ?? Date.now() - started });
      run.cases.push(record);
      const mark = record.status === "failed" ? "FAIL" : record.status.toUpperCase();
      console.log(`${run.browser} ${name}: ${mark} (${record.assertions} assertions, ${record.elapsedMs} ms)` +
        (record.error ? ` — ${record.error}` : "") + (record.fallbackReason ? ` [fallback: ${record.fallbackReason}]` : ""));
      if (log.crashed) break;
    }
    run.crashed = log.crashed;
    run.console = log.console.slice(0, 50);
    run.pageErrors = log.pageErrors.slice(0, 50);
  } catch (error) {
    run.error = String(error?.message ?? error);
  } finally {
    await launched?.browser.close().catch(() => {});
    if (server) await new Promise((ok) => server.close(ok));
  }
  run.finishedAt = new Date().toISOString();
  return run;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const name = browserName();
  const cases = process.env.RG_CASES ? process.env.RG_CASES.split(",").map((s) => s.trim()).filter(Boolean) : SMOKE_CASES;
  const requireNative = process.env.RG_REQUIRE_NATIVE !== "0";
  const run = await runSmoke({
    name, base: process.argv[2]?.replace(/\/$/, "") || null, cases, requireNative,
    corrupt: process.env.RG_CORRUPT_PIXEL === "1",
    caseTimeoutMs: Number(process.env.RG_CASE_TIMEOUT_MS) || 240_000,
  });
  const out = resolve(process.env.RG_RESULTS ?? join("cross-browser-results", `${name}.json`));
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, JSON.stringify(run, null, 2) + "\n");
  const notes = [];
  const problems = validateRun(run, { requiredCases: cases, requireNative, expectations: await loadExpectations(), notes });
  for (const note of notes) console.log("NOTE " + note);
  console.log(`${name} ${run.browserVersion ?? "?"} on ${run.os}: ${run.cases.length} cases -> ${out}`);
  if (run.pageErrors.length) console.log("page errors:\n  " + run.pageErrors.join("\n  "));
  if (problems.length) {
    console.error("Cross-browser smoke FAILED:\n  " + problems.join("\n  "));
    process.exitCode = 1;
  } else {
    console.log("Cross-browser smoke passed.");
  }
}
