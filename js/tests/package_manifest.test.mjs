// js/package.json is publishable as is: every `files` entry, `exports` target, `main` and
// `types` exists, every export is shipped, and shipped modules only import shipped modules.
// Run: node --test js/tests/package_manifest.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, normalize, relative } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const pkg = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8"));
const rel = (p) => normalize(p).replace(/^\.\//, "");
// Staged into the package by scripts/pack-npm.sh (from the repo root / build outputs), not in js/.
const STAGED = new Set(["LICENSE", "THIRD_PARTY_NOTICES.md", "RUZSTD_LICENSE"]);

/** Every string target of an `exports` value (nested conditions included). */
function targets(value) {
  if (typeof value === "string") return [value];
  return Object.values(value ?? {}).flatMap(targets);
}

test("every `files` entry exists", () => {
  assert.ok(Array.isArray(pkg.files) && pkg.files.length > 0);
  // Staged entries are not in js/; `prepack` refuses to pack without them (including 0-byte WASM).
  for (const f of pkg.files) {
    if (f.startsWith("wasm/")) continue; // build outputs, guarded via the shipped profile table
    if (STAGED.has(f)) {
      assert.ok(pkg.scripts?.prepack?.includes(f), `prepack guards ${f}`);
      continue;
    }
    assert.ok(existsSync(join(ROOT, f)), `files: ${f} is missing`);
  }
  assert.equal(new Set(pkg.files).size, pkg.files.length, "files has duplicates");
});

test("shipped WASM binaries are exactly the shipping profiles", () => {
  const table = JSON.parse(readFileSync(join(ROOT, "../scripts/wasm-profiles.json"), "utf8"));
  const shipping = Object.values(table.profiles).filter((p) => p.shipping).map((p) => `wasm/${p.basename}`);
  assert.deepEqual(pkg.files.filter((f) => f.startsWith("wasm/")), shipping);
  // prepack derives its guard from the shipped runtime table, not a hand-kept list.
  assert.match(pkg.scripts?.prepack ?? "", /\.\/host\/wasm_profiles\.js/);
  assert.doesNotMatch(pkg.scripts.prepack, /rg_\w+\.wasm/);
});

test("every `exports` target, `main` and `types` exists and is shipped", () => {
  const shipped = new Set(pkg.files.map(rel));
  const all = [pkg.main, pkg.types, ...Object.values(pkg.exports).flatMap(targets)];
  for (const t of all) {
    assert.ok(t.startsWith("./"), `${t} must be package-relative`);
    assert.ok(existsSync(join(ROOT, t)), `${t} is missing`);
    if (t !== "./package.json") assert.ok(shipped.has(rel(t)), `${t} is not listed in files`);
  }
});

test("conditional exports declare types next to their module", () => {
  for (const [subpath, value] of Object.entries(pkg.exports)) {
    if (typeof value === "string") continue;
    assert.ok(value.types && value.import, `${subpath} needs types and import`);
    assert.equal(Object.keys(value)[0], "types", `${subpath}: "types" must come first`);
    assert.equal(value.types.replace(/\.d\.ts$/, ".js"), value.import, `${subpath} types/import mismatch`);
  }
  assert.deepEqual(targets(pkg.exports["./stac"]).sort(), ["./stac/mosaic.d.ts", "./stac/mosaic.js", "./stac/mosaic.js"].sort());
  assert.equal(pkg.exports["./stac/viewport-controller"].types, "./stac/viewport-controller.d.ts");
});

test("shipped modules and declarations only import shipped files", () => {
  const shipped = new Set(pkg.files.map(rel));
  const specifier = /(?:^|\n)\s*(?:import|export)\b[^;"']*?from\s*["'](\.{1,2}\/[^"'?]+)["']/g;
  for (const f of pkg.files) {
    if (!/\.(m?js|d\.ts)$/.test(f)) continue;
    const src = readFileSync(join(ROOT, f), "utf8");
    for (const [, spec] of src.matchAll(specifier)) {
      let target = relative(ROOT, join(ROOT, dirname(f), spec));
      if (f.endsWith(".d.ts")) target = target.replace(/\.js$/, ".d.ts");
      assert.ok(shipped.has(target), `${f} imports ${spec}, which is not in files`);
    }
  }
});

test("no shipped browser file is .mjs", () => {
  // Stock nginx has no MIME type for .mjs, and browsers refuse such a module or worker import.
  // The package is `type: module`, so .js serves both. The CLI only runs in Node.
  const cli = rel(pkg.bin["rastergeist-copy-assets"]);
  assert.equal(pkg.type, "module");
  assert.deepEqual(pkg.files.filter((f) => f.endsWith(".mjs") && f !== cli), []);
});

test("package has zero runtime dependencies", () => {
  assert.deepEqual(pkg.dependencies ?? {}, {});
});

test("package metadata is publishable", () => {
  assert.equal(pkg.license, "MIT");
  assert.equal(pkg.repository?.url, "git+https://github.com/moradology/rastergeist.git");
  assert.equal(pkg.repository?.directory, "js");
  assert.ok(pkg.homepage && pkg.bugs?.url);
  for (const f of ["README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "RUZSTD_LICENSE"]) assert.ok(pkg.files.includes(f), `files lacks ${f}`);
  assert.match(pkg.scripts.prepack, /0x0061736d/, "prepack must validate WASM contents, not just existence");
  const repo = join(ROOT, "..");
  for (const f of ["LICENSE", "CHANGELOG.md", "THIRD_PARTY_NOTICES.md", "vendor/ruzstd/LICENSE"]) assert.ok(existsSync(join(repo, f)), `${f} missing`);
  assert.match(readFileSync(join(repo, "CHANGELOG.md"), "utf8"), new RegExp(`^## \\[${pkg.version.replace(/\./g, "\\.")}\\]`, "m"));
});
