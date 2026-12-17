// The cross-browser result gate (playwright_launcher.mjs) must fail every way a run can lie or
// break: a missing engine, zero assertions, a silent fallback, a wrong pixel, a crash.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  CASE_EXPECTATIONS, ENGINES, RESULT_SCHEMA, browserName, caseRecord, launchOptions, validateCase, validateResults, validateRun,
} from "./playwright_launcher.mjs";
import { LINK_FAULT } from "./cross_browser/cases.js";
import { SMOKE_CASES } from "./cross_browser_smoke.mjs";

const CASES = ["worker-scalar", "fault-link-after-probe"];

function nativeCase(browser, name = "worker-scalar", fields = {}) {
  return caseRecord({ case: name, expect: CASE_EXPECTATIONS[name], browser, os: "linux-x64", status: "native-pass", renderer: "webgl2",
    pagedNative: true, df64Verified: true, assertions: 16385, glLimits: { maxTextureSize: 8192 }, ...fields });
}
const faultCase = (browser, fields = {}) => caseRecord({ case: "fault-link-after-probe", expect: "fallback", browser,
  status: "fallback-pass", renderer: "webgl2", pagedNative: true, assertions: 3, faultInjected: 4, fallbackReason: LINK_FAULT, ...fields });

function engineRun(browser, cases = [nativeCase(browser), faultCase(browser)]) {
  return { schema: RESULT_SCHEMA, browser, browserVersion: "1.0", os: "linux-x64", requireNative: true, cases, crashed: false,
    error: null, console: [], pageErrors: [] };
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
  // The fallback must be the injected one, and the wrapper must confirm it fired.
  runs[1].cases[1] = faultCase("firefox", { fallbackReason: "GPU budget cannot fit the native LUT and tile" });
  failsWith(gate(runs), /firefox\/fault-link-after-probe: fallback reason .* is not the injected fault/);
  for (const faultInjected of [0, undefined]) {
    runs[1].cases[1] = faultCase("firefox", { faultInjected });
    failsWith(gate(runs), /firefox\/fault-link-after-probe: fault injection not confirmed/);
  }
});

test("the GPU expression probe fault must leave gpuExpr off against a GPU reference", () => {
  const rec = nativeCase("chromium", "fault-gpu-expr-probe", { gpuExpr: false, faultInjected: 1, referenceGpuExpr: true });
  assert.deepEqual(validateCase(rec), []);
  assert.match(validateCase({ ...rec, gpuExpr: true }).join(), /gpuExpr=true/);
  // Parity against a reference that also evaluated on the CPU proves nothing.
  for (const referenceGpuExpr of [false, null]) {
    assert.match(validateCase({ ...rec, referenceGpuExpr }).join(), /unfaulted reference reported gpuExpr=/);
  }
  assert.match(validateCase({ ...rec, faultInjected: 0 }).join(), /fault injection not confirmed/);
  assert.match(validateCase({ ...rec, faultInjected: null }).join(), /fault injection not confirmed/);
});

test("expect comes from the canonical case map, never from the record", () => {
  assert.deepEqual(SMOKE_CASES, Object.keys(CASE_EXPECTATIONS));
  // A native case declaring itself an injected fallback would otherwise pass as fallback-pass.
  const selfDeclared = caseRecord({ case: "worker-scalar", expect: "fallback", browser: "chromium", status: "fallback-pass",
    renderer: "2d", pagedNative: false, assertions: 2, faultInjected: 1, fallbackReason: LINK_FAULT });
  const runs = allRuns();
  runs[0].cases[0] = selfDeclared;
  failsWith(gate(runs), /chromium\/worker-scalar: record expect "fallback" !== canonical "native"/);
  failsWith(gate(runs), /chromium\/worker-scalar: unexpected fallback-pass where native rendering is required/);
  // Missing, unknown and duplicate records fail too.
  runs[0].cases[0] = { ...nativeCase("chromium"), expect: undefined };
  failsWith(gate(runs), /chromium\/worker-scalar: record has no expect field/);
  runs[0].cases[0] = nativeCase("chromium");
  runs[0].cases.push(nativeCase("chromium", "worker-bogus", { expect: "native" }));
  failsWith(gate(runs), /chromium\/worker-bogus: unknown case/);
  runs[0].cases = [nativeCase("chromium"), faultCase("chromium"), nativeCase("chromium")];
  failsWith(gate(runs), /chromium\/worker-scalar: duplicate case record/);
  // A self-declared fallback stays wrong under a known-fallback engine as well.
  const expectations = { knownFallback: { firefox: { reason: "HIGH_INT precision" } } };
  const firefox = allRuns();
  firefox[1].cases[0] = { ...nativeCase("firefox"), expect: "fallback" };
  failsWith(gate(firefox, { expectations }), /firefox\/worker-scalar: record expect "fallback" !== canonical "native"/);
});

test("nonempty page errors fail the run", () => {
  const runs = allRuns();
  runs[2].pageErrors = ["TypeError: undefined is not an object (evaluating 'layer._caps')\n    at smoke.js:369"];
  failsWith(gate(runs), /^webkit: 1 page error\(s\): TypeError: undefined is not an object/);
  assert.match(validateRun(runs[2]).join(), /page error/);
  runs[2].pageErrors = [];
  assert.equal(gate(runs).ok, true);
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
  const fallback = (fields = {}) => caseRecord({ case: "worker-scalar", expect: "native", browser: "firefox", status: "fallback-pass",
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
  // A timed-out or erroring worker is never the declared fallback, whatever reason it carries.
  runs[1].cases[0] = fallback({ status: "unsupported", assertions: 1, error: "worker-scalar: timed out after 60000 ms waiting for done" });
  failsWith(gate(runs, { expectations }), /firefox\/worker-scalar: error with status unsupported: .*timed out/);
  // A native pass is fine but flags the stale expectation.
  runs[1].cases[0] = nativeCase("firefox");
  const stale = gate(runs, { expectations });
  assert.equal(stale.ok, true);
  assert.match(stale.notes.join(), /remove it from expectations.json/);
});

test("a Firefox timeout under its declared known fallback fails the gate", () => {
  const expectations = { knownFallback: { firefox: { reason: "Insufficient (vertex|fragment) HIGH_FLOAT/HIGH_INT precision" } } };
  const precision = "Insufficient vertex HIGH_FLOAT/HIGH_INT precision";
  const runs = allRuns();
  runs[1].cases = [
    caseRecord({ case: "worker-scalar", expect: "native", browser: "firefox", status: "fallback-pass", renderer: "webgl2",
      assertions: 2, fallbackReason: precision }),
    faultCase("firefox", { status: "unsupported", assertions: 1, faultInjected: null,
      fallbackReason: "probe rejected native before the injected fault: " + precision }),
  ];
  assert.deepEqual(gate(runs, { expectations }).problems, []);
  // As smoke.js now reports a wait that timed out on the probe-rejected path: failed, with the
  // probe reason still attached. The matching reason must not rescue it.
  for (const name of ["worker-scalar", "worker-mosaic"]) {
    const timedOut = allRuns();
    timedOut[1].cases = [...runs[1].cases.filter((c) => c.case !== name), caseRecord({ case: name, expect: "native",
      browser: "firefox", status: "failed", renderer: "webgl2", assertions: 0, fallbackReason: precision,
      error: `${name}: timed out after 60000 ms waiting for done` })];
    failsWith(gate(timedOut, { expectations, requiredCases: [name] }), new RegExp(`firefox/${name}: failed: .*timed out`));
  }
  // A runner-level case timeout (page.evaluate never returned) fails the same way.
  const runner = allRuns();
  runner[1].cases[0] = caseRecord({ case: "worker-scalar", expect: "native", browser: "firefox", status: "failed",
    error: "timed out after 240000 ms" });
  failsWith(gate(runner, { expectations }), /firefox\/worker-scalar: failed: timed out after 240000 ms/);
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
