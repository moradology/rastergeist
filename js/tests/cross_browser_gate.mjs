// Gate the per-engine smoke results (js/tests/cross_browser_smoke.mjs) as CI Gate does:
//   node js/tests/cross_browser_gate.mjs [--engines chromium,firefox,webkit] <file-or-dir>...
// Fails on a missing engine record, a failed/crashed/timed-out case, zero assertions, a pixel
// mismatch, or a pass on any path other than verified native WebGL2 + paged rendering, except
// an engine's pinned, reported fallback in js/tests/cross_browser/expectations.json.
import { readdir, readFile, stat } from "node:fs/promises";
import { join } from "node:path";
import { ENGINES, validateResults } from "./playwright_launcher.mjs";
import { SMOKE_CASES, loadExpectations } from "./cross_browser_smoke.mjs";

async function collect(paths) {
  const files = [];
  for (const path of paths) {
    const info = await stat(path).catch(() => null);
    if (!info) continue;
    if (!info.isDirectory()) files.push(path);
    else for (const entry of await readdir(path, { recursive: true })) if (entry.endsWith(".json")) files.push(join(path, entry));
  }
  return files.sort();
}

const args = process.argv.slice(2);
let engines = ENGINES;
const flag = args.indexOf("--engines");
if (flag >= 0) {
  engines = args[flag + 1].split(",").map((s) => s.trim()).filter(Boolean);
  args.splice(flag, 2);
}
const files = await collect(args.length ? args : ["cross-browser-results"]);
const runs = [];
const problems = [];
for (const file of files) {
  try {
    runs.push(JSON.parse(await readFile(file, "utf8")));
  } catch (error) {
    problems.push(`${file}: unreadable result (${error.message})`);
  }
}
// CI always requires native rendering: a run cannot opt itself out (RG_REQUIRE_NATIVE=0 is local only).
const expectations = await loadExpectations();
const gate = validateResults(runs, { engines, requiredCases: SMOKE_CASES, requireNative: true, expectations });
problems.push(...gate.problems);
for (const [engine, { note }] of Object.entries(expectations.knownFallback ?? {})) {
  if (engines.includes(engine)) console.log(`Known fallback for ${engine}: ${note}`);
}
for (const note of gate.notes) console.log("NOTE " + note);
for (const run of runs) {
  const counts = run.cases?.map((c) => `${c.case}=${c.status}/${c.assertions}`).join(" ");
  console.log(`${run.browser} ${run.browserVersion ?? "?"} (${run.os}): ${counts}`);
}
if (problems.length) {
  console.error(`Cross-browser gate FAILED (${files.length} result files, engines ${engines.join(",")}):\n  ` + problems.join("\n  "));
  process.exit(1);
}
console.log(`Cross-browser gate passed: ${engines.join(", ")}`);
