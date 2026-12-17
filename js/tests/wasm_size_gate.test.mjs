import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync, symlinkSync, mkdtempSync, realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadProfiles, checkInventory, checkBudget, checkProfileMasks, isValidWasm } from "../../scripts/check-wasm-size.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "../..");
const table = loadProfiles();
const profiles = Object.entries(table.profiles);

test("inventory: exact shipped set passes; missing and extra files fail", () => {
  const names = profiles.map(([, p]) => p.basename);
  assert.deepEqual(checkInventory(names, table), []);
  assert.equal(checkInventory(names.slice(1), table).length, 1);
  assert.match(checkInventory(names.slice(1), table)[0], /missing/);
  assert.match(checkInventory([...names, "rg_extra.wasm"], table)[0], /unbudgeted/);
});

for (const [name, p] of profiles) {
  test(`${name}: ceilings are inclusive and each metric fails independently`, () => {
    const { raw, gzip9 } = p.ceiling;
    assert.deepEqual(checkBudget(name, p, raw, gzip9), []);
    const rawOver = checkBudget(name, p, raw + 1, gzip9);
    assert.equal(rawOver.length, 1);
    assert.match(rawOver[0], /raw/);
    const gzOver = checkBudget(name, p, raw, gzip9 + 1);
    assert.equal(gzOver.length, 1);
    assert.match(gzOver[0], /gzip-9/);
  });
}

test("profile table has the expected shipping profiles", () => {
  assert.equal(table.baselineRevision, "27a3f53");
  assert.deepEqual(profiles.map(([n, p]) => [n, p.basename, p.shipping]), [
    ["display", "rg_wasm.wasm", true],
    ["analysis", "rg_analysis.wasm", true],
    ["full", "rg_full.wasm", true],
  ]);
  assert.deepEqual(table.profiles.full.features, ["zonal-stats", "contours", "stencils", "format-virtual-zarr", "pixel-grid"]);
  assert.deepEqual(table.profiles.full.masks, { analysis: 7, source: 15, target: 3 });
});

test("every profile's masks are exactly its features' bits over the base masks", () => {
  assert.deepEqual(checkProfileMasks(table), []);
  const swapped = structuredClone(table);
  swapped.profiles.full.masks.target = 1;
  assert.match(checkProfileMasks(swapped)[0], /full: target mask 1 != 3/);
  const unmapped = structuredClone(table);
  unmapped.profiles.analysis.features.push("mystery");
  assert.match(checkProfileMasks(unmapped).join("\n"), /unmapped feature mystery/);
});

test("every opt-in rg-wasm Cargo feature is mapped in wasm-profiles.json", () => {
  const cargo = readFileSync(join(root, "crates/rg-wasm/Cargo.toml"), "utf8");
  const section = cargo.split(/^\[features\]$/m)[1].split(/^\[/m)[0];
  const features = [...section.matchAll(/^([a-z0-9-]+)\s*=/gm)].map((m) => m[1]).filter((f) => f !== "default");
  assert.ok(features.length >= 5, features.join());
  assert.deepEqual([...features].sort(), Object.keys(table.features).sort());
  // The largest profile provides every feature, so any feature subset is satisfiable.
  const shipped = new Set(profiles.flatMap(([, p]) => p.features));
  for (const f of features) assert.ok(shipped.has(f), `${f} ships in no profile`);
});

test("invalid wasm bytes fail WebAssembly.validate", () => {
  assert.equal(isValidWasm(new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0])), true);
  assert.equal(isValidWasm(new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, 0xff])), false);
  assert.equal(isValidWasm(new Uint8Array([1, 2, 3, 4])), false);
});

test("docs/wasm-size.md shipping table matches wasm-profiles.json", () => {
  const doc = readFileSync(join(root, "docs/wasm-size.md"), "utf8");
  const section = doc.split("## Current shipping budget")[1].split("\n## ")[0];
  const num = (s) => Number(s.replace(/,/g, ""));
  const rows = section.split("\n").filter((l) => new RegExp(`^\\| (${profiles.map(([n]) => n).join("|")}) `).test(l)).map((l) => l.split("|").map((c) => c.trim()));
  assert.equal(rows.length, profiles.length);
  for (const [name, p] of profiles) {
    const r = rows.find((c) => c[1] === name);
    assert.ok(r, name);
    assert.equal(r[2], `\`${p.basename}\``);
    assert.deepEqual(r.slice(4, 8).map(num), [p.baseline.raw, p.baseline.gzip9, p.ceiling.raw, p.ceiling.gzip9]);
  }
  assert.match(section, new RegExp(table.baselineRevision));
  for (const [, p] of profiles) if (p.baselineRevision) assert.match(section, new RegExp(p.baselineRevision));
});

test("running the script through a symlink still executes main", () => {
  const dir = mkdtempSync(join(tmpdir(), "wasm-size-"));
  const link = join(dir, "check.mjs");
  symlinkSync(realpathSync(join(root, "scripts/check-wasm-size.mjs")), link);
  const r = spawnSync("node", [link, "--dir", join(dir, "nonexistent")], { encoding: "utf8" });
  assert.equal(r.status, 2, r.stderr); // main ran and rejected the missing dir
  assert.match(r.stderr, /cannot read directory/);
});

const uleb = (n) => { const o = []; do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; o.push(b); } while (n); return o; };
const section = (id, payload) => [id, ...uleb(payload.length), ...payload];
const verify = (bytes) => {
  const f = join(mkdtempSync(join(tmpdir(), "simd-")), "m.wasm");
  writeFileSync(f, Uint8Array.from(bytes));
  return spawnSync("python3", ["-I", join(root, "scripts/verify_simd.py"), f], { encoding: "utf8" });
};
const header = [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0];
const name = [4, ...Buffer.from("demo")];

test("verify_simd.py ignores SIMD bytes outside the Code section", () => {
  const simd = [0xfd, 0xe7, 0x01, 0xfd, 0x52];
  const custom = verify([...header, ...section(0, [...name, ...simd])]);
  assert.ok(isValidWasm(Uint8Array.from([...header, ...section(0, [...name, ...simd])])));
  assert.notEqual(custom.status, 0);
  assert.match(custom.stderr, /missing f32x4\.div/);
  // Same bytes inside a Code-section body are found.
  const body = [0, ...simd, 0x0b];
  const code = section(10, [1, ...uleb(body.length), ...body]);
  const ok = verify([...header, ...code]);
  assert.equal(ok.status, 0, ok.stderr);
});
