// The cross-browser result gate (playwright_launcher.mjs) must fail every way a run can lie or
// break: a missing engine, zero assertions, a silent fallback, a wrong pixel, a crash.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  ENGINES, RESULT_SCHEMA, browserName, caseRecord, launchOptions, validateCase, validateResults, validateRun,
} from "./playwright_launcher.mjs";

const CASES = ["worker-scalar", "fault-link-after-probe"];

function nativeCase(browser, name = "worker-scalar", fields = {}) {
  return caseRecord({ case: name, browser, os: "linux-x64", status: "native-pass", renderer: "webgl2",
    pagedNative: true, df64Verified: true, assertions: 16385, glLimits: { maxTextureSize: 8192 }, ...fields });
}
const faultCase = (browser, fields = {}) => caseRecord({ case: "fault-link-after-probe", expect: "fallback", browser,
  status: "fallback-pass", renderer: "webgl2", pagedNative: true, assertions: 2, fallbackReason: "link failed", ...fields });

function engineRun(browser, cases = [nativeCase(browser), faultCase(browser)]) {
  return { schema: RESULT_SCHEMA, browser, browserVersion: "1.0", os: "linux-x64", requireNative: true, cases, crashed: false, error: null };
}
const allRuns = () => ENGINES.map((e) => engineRun(e));
const gate = (runs, options = {}) => validateResults(runs, { requiredCases: CASES, requireNative: true, ...options });
const failsWith = (result, pattern) => {
  assert.equal(result.ok, false, "gate should fail");
  assert.ok(result.problems.some((p) => pattern.test(p)), `expected ${pattern} in ${JSON.stringify(result.problems)}`);
};

test("a complete, native, nonzero run set passes", () => {
  const result = gate(allRuns());
  assert.deepEqual(result.problems, []);
  assert.equal(result.ok, true);
});

test("a missing engine record fails the gate", () => {
  failsWith(gate(allRuns().filter((r) => r.browser !== "webkit")), /^webkit: missing engine result/);
  failsWith(gate([]), /chromium: missing engine result/);
});

test("a duplicate engine record fails the gate", () => {
  failsWith(gate([...allRuns(), engineRun("firefox")]), /firefox: 2 results/);
});

test("a missing case record fails the gate", () => {
  const runs = allRuns();
  runs[1].cases = runs[1].cases.filter((c) => c.case !== "fault-link-after-probe");
  failsWith(gate(runs), /firefox\/fault-link-after-probe: missing case record/);
});

test("zero assertions fail, even with a passing status", () => {
  const runs = allRuns();
  runs[0].cases[0] = nativeCase("chromium", "worker-scalar", { assertions: 0 });
  failsWith(gate(runs), /chromium\/worker-scalar: zero assertions/);
  runs[0].cases = [];
  failsWith(gate(runs), /chromium: no case records/);
});

test("an unexpected silent fallback fails where native rendering is required", () => {
  for (const fields of [
    { status: "fallback-pass" },
    { renderer: "2d" },
    { renderer: "relay" },
    { pagedNative: false },
    { status: "unsupported", fallbackReason: "Insufficient precision" },
  ]) {
    const runs = allRuns();
    runs[2].cases[0] = nativeCase("webkit", "worker-scalar", fields);
    const result = gate(runs);
    assert.equal(result.ok, false, JSON.stringify(fields));
    assert.ok(result.problems.every((p) => p.startsWith("webkit/worker-scalar")), JSON.stringify(result.problems));
  }
  // Only an explicit opt-out accepts a reported fallback.
  const relaxed = allRuns();
  relaxed[2].cases[0] = nativeCase("webkit", "worker-scalar", { status: "fallback-pass", renderer: "2d", pagedNative: false });
  assert.equal(gate(relaxed, { requireNative: false }).ok, true);
});

test("a deliberately wrong pixel fails the gate", () => {
  const mismatch = { x: 64, y: 64, got: [127, 127, 127, 255], expected: [255, 255, 255] };
  // As the smoke page reports it: the case failed with the first mismatching coordinate.
  const runs = allRuns();
  runs[0].cases[0] = caseRecord({ case: "worker-scalar", browser: "chromium", status: "failed",
    error: "pixel (64,64) got 127,127,127,255 expected 255,255,255", mismatch });
  failsWith(gate(runs), /chromium\/worker-scalar: pixel mismatch \{"x":64,"y":64/);
  // A record claiming a pass while carrying a mismatch is not trusted either.
  runs[0].cases[0] = nativeCase("chromium", "worker-scalar", { mismatch });
  failsWith(gate(runs), /pixel mismatch/);
});

test("an injected fault must be reported as a fallback", () => {
  const runs = allRuns();
  runs[1].cases[1] = faultCase("firefox", { status: "native-pass" });
  failsWith(gate(runs), /firefox\/fault-link-after-probe: injected fault was not reported as fallback/);
  runs[1].cases[1] = faultCase("firefox", { status: "unsupported" });
  failsWith(gate(runs), /not reported as fallback \(status unsupported\)/);
});

test("the GPU expression probe fault must leave gpuExpr off", () => {
  const rec = nativeCase("chromium", "fault-gpu-expr-probe", { expect: "native-cpu-expr", gpuExpr: true });
  assert.match(validateCase(rec).join(), /gpuExpr=true/);
  assert.deepEqual(validateCase({ ...rec, gpuExpr: false }), []);
});

test("crashes, timeouts, launch errors and unknown statuses fail", () => {
  const crashed = allRuns();
  crashed[0].crashed = true;
  failsWith(gate(crashed), /chromium: page crashed/);
  const launch = allRuns();
  launch[1].error = "browserType.launch: Executable doesn't exist";
  failsWith(gate(launch), /firefox: browserType.launch/);
  const timedOut = allRuns();
  timedOut[2].cases[0] = caseRecord({ case: "worker-scalar", browser: "webkit", status: "failed", error: "timed out after 240000 ms" });
  failsWith(gate(timedOut), /webkit\/worker-scalar: failed: timed out/);
  assert.equal(caseRecord({ case: "x", status: "bogus" }).status, "failed");
  assert.match(validateRun({ ...engineRun("chromium"), schema: "v0" }).join(), /schema/);
});

test("a declared known fallback passes only with its pinned reason", () => {
  const expectations = { knownFallback: { firefox: { reason: "HIGH_INT precision" } } };
  const fallback = (fields = {}) => caseRecord({ case: "worker-scalar", browser: "firefox", status: "fallback-pass",
    renderer: "webgl2", pagedNative: false, assertions: 2, fallbackReason: "Insufficient vertex HIGH_FLOAT/HIGH_INT precision", ...fields });
  const runs = allRuns();
  runs[1].cases = [fallback(), faultCase("firefox", { status: "unsupported", assertions: 1,
    fallbackReason: "probe rejected native before the injected fault: Insufficient vertex HIGH_FLOAT/HIGH_INT precision" })];
  assert.deepEqual(gate(runs, { expectations }).problems, []);
  // Without the declaration the same run fails.
  assert.equal(gate(runs).ok, false);
  // Any other reason, a failure, or zero assertions still fail.
  runs[1].cases[0] = fallback({ fallbackReason: "GPU budget cannot fit the native LUT" });
  failsWith(gate(runs, { expectations }), /does not match the declared/);
  runs[1].cases[0] = fallback({ status: "failed", error: "worker script error" });
  failsWith(gate(runs, { expectations }), /firefox\/worker-scalar: failed/);
  runs[1].cases[0] = fallback({ assertions: 0 });
  failsWith(gate(runs, { expectations }), /zero assertions/);
  // A native pass is fine but flags the stale expectation.
  runs[1].cases[0] = nativeCase("firefox");
  const stale = gate(runs, { expectations });
  assert.equal(stale.ok, true);
  assert.match(stale.notes.join(), /remove it from expectations.json/);
});

test("the checked-in expectations pin only engines the matrix runs", async () => {
  const file = JSON.parse(await readFile(new URL("./cross_browser/expectations.json", import.meta.url), "utf8"));
  for (const [engine, { reason, note }] of Object.entries(file.knownFallback ?? {})) {
    assert.ok(ENGINES.includes(engine), engine);
    assert.doesNotThrow(() => new RegExp(reason));
    assert.ok(note?.length > 20, `${engine} needs a note`);
  }
});

test("launcher: RG_BROWSER selection and engine-specific launch options", () => {
  assert.equal(browserName({}), "chromium");
  assert.equal(browserName({ RG_BROWSER: " WebKit " }), "webkit");
  assert.throws(() => browserName({ RG_BROWSER: "safari" }), /RG_BROWSER must be one of/);
  const chromium = launchOptions("chromium", { chromiumArgs: ["--disable-gl-extensions=GL_OES_texture_float_linear"], env: {} });
  assert.deepEqual(chromium.args, ["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
    "--disable-gl-extensions=GL_OES_texture_float_linear"]);
  assert.equal(chromium.headless, true);
  // SwiftShader and Chromium-only extension switches never reach other engines.
  for (const engine of ["firefox", "webkit"]) {
    const options = launchOptions(engine, { chromiumArgs: ["--disable-gl-extensions=X"], env: {} });
    assert.equal(options.args, undefined, engine);
    assert.equal(options.headless, true);
  }
  assert.equal(launchOptions("firefox", { env: { RG_HEADED: "1" } }).headless, false);
  assert.equal(launchOptions("firefox", { env: {} }).firefoxUserPrefs["webgl.force-enabled"], true);
});
