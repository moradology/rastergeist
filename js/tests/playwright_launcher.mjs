// Shared Playwright launcher and cross-browser result gate.
//
// RG_BROWSER=chromium|firefox|webkit (default chromium) selects the engine for every page
// suite. SwiftShader flags go to Chromium only; Firefox and WebKit launch with their own
// defaults (RG_HEADED=1 runs headed, e.g. Firefox under xvfb-run on Linux CI).
//
// The gate half (validateRun / validateResults) is pure and has no Playwright dependency:
// js/tests/cross_browser_gate.test.mjs exercises it, and js/tests/cross_browser_gate.mjs
// applies it to the per-engine JSON written by js/tests/cross_browser_smoke.mjs.
import os from "node:os";
import { CASE_EXPECTATIONS, FAULT_CASES, LINK_FAULT } from "./cross_browser/cases.js";

export { CASE_EXPECTATIONS };

export const ENGINES = Object.freeze(["chromium", "firefox", "webkit"]);
export const STATUSES = Object.freeze(["native-pass", "fallback-pass", "unsupported", "failed"]);
export const RESULT_SCHEMA = "rastergeist.cross-browser/1";

// Software GL for headless Chromium on CI runners without a GPU.
export const SWIFTSHADER_ARGS = Object.freeze(["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]);

/** The engine named by RG_BROWSER (default chromium). Throws on an unknown name. */
export function browserName(env = process.env) {
  const name = (env.RG_BROWSER ?? "chromium").trim().toLowerCase() || "chromium";
  if (!ENGINES.includes(name)) throw Error(`RG_BROWSER must be one of ${ENGINES.join(", ")} (got "${env.RG_BROWSER}")`);
  return name;
}

/**
 * Playwright launch options for `name`. `chromiumArgs` (e.g. a forced-off GL extension) apply
 * to Chromium only, next to the SwiftShader flags; other engines get clean options.
 */
export function launchOptions(name, { chromiumArgs = [], headless, env = process.env } = {}) {
  const headed = headless === undefined ? env.RG_HEADED === "1" : !headless;
  if (name === "chromium") return { headless: !headed, args: [...SWIFTSHADER_ARGS, ...chromiumArgs] };
  if (name === "firefox") {
    // Headless Firefox blocks WebGL on unknown (software) drivers unless forced on.
    return { headless: !headed, firefoxUserPrefs: { "webgl.force-enabled": true, "webgl.disabled": false } };
  }
  if (name === "webkit") return { headless: !headed };
  throw Error("Unknown engine " + name);
}

/** Short OS label for result records (`linux-x64`, `darwin-arm64`, ...). */
export function osLabel() {
  return `${process.platform}-${process.arch}`;
}

/**
 * Launch the RG_BROWSER engine. Returns `{ browser, name, version, os }`; `browser.close()`
 * as usual. Import Playwright lazily so pure consumers (the gate) never need it.
 */
export async function launchBrowser({ name = browserName(), chromiumArgs = [], headless } = {}) {
  const playwright = await import("playwright");
  const browser = await playwright[name].launch(launchOptions(name, { chromiumArgs, headless }));
  return { browser, name, version: browser.version(), os: osLabel() };
}

/**
 * Collect console errors, page errors, worker errors and crashes for `page` into `log`
 * (`{ console: [], pageErrors: [], crashed: false }`). Echo everything when RG_VERBOSE=1.
 */
export function capturePage(page, log = { console: [], pageErrors: [], crashed: false }, env = process.env) {
  const verbose = env.RG_VERBOSE === "1";
  page.on("console", (m) => {
    const line = `[${m.type()}] ${m.text()}`;
    if (verbose) console.log("  page " + line);
    if (m.type() === "error" || m.type() === "warning") log.console.push(line);
  });
  page.on("pageerror", (e) => {
    if (verbose) console.log("  pageerror " + e);
    log.pageErrors.push(String(e?.stack ?? e));
  });
  page.on("crash", () => { log.crashed = true; });
  page.on("worker", (worker) => {
    worker.on("close", () => { if (verbose) console.log("  worker closed " + worker.url()); });
  });
  return log;
}

// ---------------------------------------------------------------------------------------------
// Result records and the gate
// ---------------------------------------------------------------------------------------------

/**
 * One per-case record. `expect` is what the page claims the case expects; the gate checks it
 * against the canonical CASE_EXPECTATIONS (js/tests/cross_browser/cases.js) and never trusts it.
 * A missing `expect` stays null (and fails the gate).
 */
export function caseRecord(fields) {
  return {
    case: fields.case,
    expect: fields.expect ?? null,
    browser: fields.browser ?? null,
    os: fields.os ?? null,
    status: STATUSES.includes(fields.status) ? fields.status : "failed",
    renderer: fields.renderer ?? null,
    pagedNative: fields.pagedNative === true,
    df64Verified: fields.df64Verified === true,
    gpuExpr: fields.gpuExpr ?? null,
    referenceGpuExpr: fields.referenceGpuExpr ?? null,
    faultInjected: Number.isInteger(fields.faultInjected) ? fields.faultInjected : null,
    glLimits: fields.glLimits ?? null,
    assertions: Number.isInteger(fields.assertions) ? fields.assertions : 0,
    mismatch: fields.mismatch ?? null,
    fallbackReason: fields.fallbackReason ?? null,
    error: fields.error ?? null,
    elapsedMs: fields.elapsedMs ?? null,
    detail: fields.detail ?? null,
  };
}

/**
 * Problems with one case record (empty when it passes). What the case must report comes from
 * the canonical CASE_EXPECTATIONS; a record whose `expect` is missing or differs fails. Its
 * values: see js/tests/cross_browser/cases.js. `knownFallback` (`{ reason }`, from
 * js/tests/cross_browser/expectations.json) declares that this engine's probe rejects the native
 * path: the case must then report a fallback whose reason matches `reason`.
 */
export function validateCase(rec, { requireNative = true, knownFallback = null, notes = [] } = {}) {
  const at = `${rec?.browser ?? "?"}/${rec?.case ?? "?"}`;
  if (!rec || typeof rec !== "object") return [`${at}: missing record`];
  const expect = Object.hasOwn(CASE_EXPECTATIONS, rec.case) ? CASE_EXPECTATIONS[rec.case] : null;
  if (!expect) return [`${at}: unknown case`];
  const problems = [];
  if (rec.expect == null) problems.push(`${at}: record has no expect field (canonical ${JSON.stringify(expect)})`);
  else if (rec.expect !== expect) problems.push(`${at}: record expect ${JSON.stringify(rec.expect)} !== canonical ${JSON.stringify(expect)}`);
  if (knownFallback && rec.status === "native-pass") {
    // Never a correctness problem, but the expectation is stale: validate it as native.
    notes.push(`${at}: passed natively although a known fallback is declared; remove it from expectations.json`);
    requireNative = true;
  } else if (knownFallback) {
    return [...problems, ...validateKnownFallback(rec, at, knownFallback)];
  }
  if (!STATUSES.includes(rec.status)) problems.push(`${at}: unknown status ${JSON.stringify(rec.status)}`);
  if (rec.status === "failed") problems.push(`${at}: failed${rec.error ? ": " + rec.error : ""}`);
  if (!(Number.isInteger(rec.assertions) && rec.assertions > 0)) problems.push(`${at}: zero assertions`);
  if (rec.mismatch) problems.push(`${at}: pixel mismatch ${JSON.stringify(rec.mismatch)}`);
  if (rec.error && rec.status !== "failed") problems.push(`${at}: error with status ${rec.status}: ${rec.error}`);
  if (FAULT_CASES.includes(rec.case) && rec.status !== "failed" && !(Number.isInteger(rec.faultInjected) && rec.faultInjected > 0)) {
    problems.push(`${at}: fault injection not confirmed (faultInjected=${JSON.stringify(rec.faultInjected)})`);
  }
  if (expect === "fallback") {
    if (rec.status !== "fallback-pass") problems.push(`${at}: injected fault was not reported as fallback (status ${rec.status})`);
    else if (!String(rec.fallbackReason ?? "").includes(LINK_FAULT)) {
      problems.push(`${at}: fallback reason ${JSON.stringify(rec.fallbackReason)} is not the injected fault`);
    }
    return problems;
  }
  if (rec.status === "unsupported") {
    problems.push(`${at}: unsupported${rec.fallbackReason ? " (" + rec.fallbackReason + ")" : ""}`);
  } else if (requireNative) {
    // Silent fallback: a pass on any path other than the verified native one.
    if (rec.status !== "native-pass") problems.push(`${at}: unexpected ${rec.status} where native rendering is required`);
    if (rec.renderer !== "webgl2") problems.push(`${at}: renderer ${JSON.stringify(rec.renderer)} !== "webgl2"`);
    if (rec.pagedNative !== true) problems.push(`${at}: pagedNative is not verified`);
  }
  if (expect === "native-cpu-expr" && rec.status !== "failed") {
    if (rec.gpuExpr !== false) problems.push(`${at}: GPU expression probe fault left gpuExpr=${JSON.stringify(rec.gpuExpr)}`);
    if (rec.referenceGpuExpr !== true) {
      problems.push(`${at}: unfaulted reference reported gpuExpr=${JSON.stringify(rec.referenceGpuExpr)} (parity needs true)`);
    }
  }
  return problems;
}

function validateKnownFallback(rec, at, { reason }) {
  const problems = [];
  if (!(Number.isInteger(rec.assertions) && rec.assertions > 0)) problems.push(`${at}: zero assertions`);
  if (rec.mismatch) problems.push(`${at}: pixel mismatch ${JSON.stringify(rec.mismatch)}`);
  if (rec.status !== "fallback-pass" && rec.status !== "unsupported") {
    problems.push(`${at}: ${rec.status}${rec.error ? ": " + rec.error : ""}`);
  } else if (rec.error) {
    // A fallback outcome never carries an error: a swallowed timeout or worker error is not one.
    problems.push(`${at}: error with status ${rec.status}: ${rec.error}`);
  } else if (!rec.fallbackReason || !new RegExp(reason).test(rec.fallbackReason)) {
    problems.push(`${at}: fallback reason ${JSON.stringify(rec.fallbackReason)} does not match the declared /${reason}/`);
  }
  return problems;
}

/** Problems with one engine run (`{ schema, browser, os, cases, crashed, ... }`). */
export function validateRun(run, {
  requiredCases = [], requireNative = run?.requireNative ?? true, expectations = {}, notes = [],
} = {}) {
  const who = run?.browser ?? "?";
  if (!run || typeof run !== "object") return ["missing run"];
  const problems = [];
  if (run.schema !== RESULT_SCHEMA) problems.push(`${who}: schema ${JSON.stringify(run.schema)} !== ${RESULT_SCHEMA}`);
  if (!ENGINES.includes(run.browser)) problems.push(`${who}: unknown engine`);
  if (run.crashed) problems.push(`${who}: page crashed`);
  if (run.error) problems.push(`${who}: ${run.error}`);
  // Uncaught page errors (smoke page, worker bootstrap, MapLibre layer) fail the run outright.
  const pageErrors = Array.isArray(run.pageErrors) ? run.pageErrors : run.pageErrors ? [run.pageErrors] : [];
  if (pageErrors.length) problems.push(`${who}: ${pageErrors.length} page error(s): ${String(pageErrors[0]).split("\n")[0]}`);
  const cases = Array.isArray(run.cases) ? run.cases : [];
  if (!cases.length) problems.push(`${who}: no case records`);
  for (const name of requiredCases) {
    if (!cases.some((c) => c?.case === name)) problems.push(`${who}/${name}: missing case record`);
  }
  const seen = new Set();
  for (const rec of cases) {
    if (seen.has(rec?.case)) problems.push(`${who}/${rec?.case}: duplicate case record`);
    seen.add(rec?.case);
  }
  const knownFallback = expectations.knownFallback?.[run.browser] ?? null;
  for (const rec of cases) {
    if (rec?.browser !== undefined && rec?.browser !== run.browser) problems.push(`${who}/${rec?.case}: record from ${rec?.browser}`);
    problems.push(...validateCase({ ...rec, browser: run.browser }, { requireNative, knownFallback, notes }));
  }
  return problems;
}

/**
 * Gate a set of engine runs: every engine in `engines` needs exactly one run, and every run
 * must validate. Returns `{ ok, problems, notes }`.
 */
export function validateResults(runs, { engines = ENGINES, requiredCases = [], requireNative, expectations = {} } = {}) {
  const problems = [], notes = [];
  const list = Array.isArray(runs) ? runs : [];
  for (const engine of engines) {
    const mine = list.filter((r) => r?.browser === engine);
    if (!mine.length) problems.push(`${engine}: missing engine result`);
    if (mine.length > 1) problems.push(`${engine}: ${mine.length} results (expected 1)`);
  }
  for (const run of list) {
    problems.push(...validateRun(run, { requiredCases, expectations, notes,
      ...(requireNative === undefined ? {} : { requireNative }) }));
  }
  return { ok: problems.length === 0, problems, notes };
}

/** Uname-style host summary for the run header. */
export function hostInfo() {
  return { os: osLabel(), release: os.release(), node: process.version };
}
