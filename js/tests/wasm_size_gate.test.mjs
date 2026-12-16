import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadProfiles, checkInventory, checkBudget, isValidWasm } from "../../scripts/check-wasm-size.mjs";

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
  ]);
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
  const rows = section.split("\n").filter((l) => /^\| (display|analysis) /.test(l)).map((l) => l.split("|").map((c) => c.trim()));
  assert.equal(rows.length, profiles.length);
  for (const [name, p] of profiles) {
    const r = rows.find((c) => c[1] === name);
    assert.ok(r, name);
    assert.equal(r[2], `\`${p.basename}\``);
    assert.deepEqual(r.slice(4, 8).map(num), [p.baseline.raw, p.baseline.gzip9, p.ceiling.raw, p.ceiling.gzip9]);
  }
  assert.match(section, new RegExp(table.baselineRevision));
});
