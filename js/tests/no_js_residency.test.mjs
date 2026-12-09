// Invariant: Rust's residency ledger is the single source of truth for native tile residency, so
// no JS-side tile eviction, budgeting, resident-set reporting or relay mirroring may come back to
// js/host/ and js/maplibre/. A grep over the shipped (non-test) sources, comments excluded.
// Run: node --test js/tests/no_js_residency.test.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

// Recursive: the renderer's submodules (js/host/gl/*) are scanned too.
const dirs = ["../host", "../maplibre"].map((d) => new URL(d + "/", import.meta.url));
const files = dirs.flatMap((root) => readdirSync(root, { recursive: true })
  .filter((path) => /\.(js|mjs|ts)$/.test(path) && !/\.test\.mjs$/.test(path))
  .map((path) => {
    const url = new URL(path, root), file = path.split("/").at(-1);
    return { name: root.pathname.split("/").at(-2) + "/" + path, dir: new URL("./", url), file };
  }));

const stripComments = (text) => text
  .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, " "))
  .replace(/(^|[^:"'`\\])\/\/[^\n]*/g, "$1");

const FORBIDDEN = [
  [/NativeBudgetError/, "the budget-retry error class"],
  [/\*\s*1\.5\b|\b1\.5\s*\*/, "the 1.5x planning-budget fudge factor"],
  [/\bplanBudget\b/, "the budget retry's planning-budget override"],
  [/RelayRenderer|relayRendererClass|headlessGL/, "the headless relay mirror"],
  [/MirrorDriftError|\bfingerprint\b|\bcheck\(\)/, "the mirror fingerprint drift check"],
  [/\.have\(\)|\bhave:\s/, "the host-reported resident-tile list"],
  [/\bfitFramebuffer\b/, "the v2 framebuffer-shrink eviction callback"],
  [/\bsetManifestVersion\b/, "the Manifest version switch"],
  [/\$\{replay\}|\breplay\+\+|\blet replay\b/, "the replay counter hacked into the expression key"],
  [/\.trim\(\s*(?:curBounds|bounds)\b|\btrim\(bounds\)/, "JS-side offscreen-tile trimming"],
  [/\bevictions\b|\boffscreen\.push|\bfits\(\)/, "JS-side budget eviction search"],
  [/_driftStreak/, "the drift streak counter"],
];

test("js/host and js/maplibre are non-empty (the scan reads real files)", () => {
  assert.ok(files.length >= 8, files.map((f) => f.name).join());
  assert.ok(files.some((f) => f.file === "gl_native.js") && files.some((f) => f.file === "worker.js"));
  assert.ok(files.some((f) => f.file === "internals.js") && files.some((f) => f.file === "rastergeist-layer.js"));
  for (const sub of ["programs.js", "pan_cache.js", "coverage.js", "manifest_codec.js", "scene_geometry.js"]) {
    assert.ok(files.some((f) => f.name === "host/gl/" + sub), "scans host/gl/" + sub);
  }
});

for (const [pattern, what] of FORBIDDEN) {
  test(`no ${what} in js/host or js/maplibre`, () => {
    const hits = [];
    for (const { name, dir, file } of files) {
      const code = stripComments(readFileSync(new URL(file, dir), "utf8"));
      code.split("\n").forEach((line, i) => { if (pattern.test(line)) hits.push(`${name}:${i + 1}: ${line.trim()}`); });
    }
    assert.deepEqual(hits, []);
  });
}

test("native submits carry no resident-tile list", () => {
  const abi = stripComments(readFileSync(new URL("../host/abi.js", import.meta.url), "utf8"));
  assert.ok(!/a\.have\b/.test(abi));
  assert.ok(!/\bkeys\(/.test(abi));
});
