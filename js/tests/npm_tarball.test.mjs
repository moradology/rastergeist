// scripts/pack-npm.sh + scripts/verify-npm-tarball.mjs reject bad WASM / leaked files, and the
// packed declarations type-check under strict TypeScript (Bundler and NodeNext, skipLibCheck: false).
// WASM binaries: $RG_WASM_DIR or target/wasm32-unknown-unknown/release (cargo build via scripts/build-wasm.sh).
// TypeScript: $RG_TSC or a `tsc` on PATH; otherwise the type test is skipped.
// Run: node --test js/tests/npm_tarball.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = fileURLToPath(new URL("../..", import.meta.url));
const WASM_DIR = process.env.RG_WASM_DIR ?? join(REPO, "target/wasm32-unknown-unknown/release");
const BINARIES = ["rg_wasm.wasm", "rg_analysis.wasm", "rg_full.wasm"]; // == shipping profiles in scripts/wasm-profiles.json
const haveWasm = BINARIES.every((f) => existsSync(join(WASM_DIR, f)));
const skipWasm = haveWasm ? false : `no prebuilt WASM in ${WASM_DIR} (set RG_WASM_DIR)`;
const tmp = (p) => mkdtempSync(join(tmpdir(), `rg-${p}-`));
const run = (cmd, args, opts = {}) => spawnSync(cmd, args, { encoding: "utf8", ...opts });

function wasmDirWith(overrides) {
  const dir = tmp("wasm");
  for (const f of BINARIES) {
    if (f in overrides) writeFileSync(join(dir, f), overrides[f]);
    else copyFileSync(join(WASM_DIR, f), join(dir, f));
  }
  return dir;
}
const pack = (wasmDir, out = tmp("out")) =>
  ({ out, ...run("bash", [join(REPO, "scripts/pack-npm.sh"), "--wasm-dir", wasmDir, "--out", out]) });
const verify = (tgz) => run("node", [join(REPO, "scripts/verify-npm-tarball.mjs"), tgz]);
const tarballIn = (dir) => join(dir, readdirSync(dir).find((f) => f.endsWith(".tgz")));

test("pack-npm.sh produces a verifiable tarball without touching the checkout", { skip: skipWasm }, () => {
  const before = run("git", ["status", "--porcelain"], { cwd: REPO }).stdout;
  const r = pack(wasmDirWith({}));
  assert.equal(r.status, 0, r.stderr);
  assert.equal(run("git", ["status", "--porcelain"], { cwd: REPO }).stdout, before, "checkout was modified");
  assert.equal(verify(tarballIn(r.out)).status, 0);
});

test("tarball missing a transitive runtime module is rejected", { skip: skipWasm }, () => {
  const r = pack(wasmDirWith({}));
  assert.equal(r.status, 0, r.stderr);
  for (const victim of ["host/request_broker.js", "stac/mosaic_limits.js"]) {
    const x = tmp("strip");
    assert.equal(run("tar", ["-xzf", tarballIn(r.out), "-C", x]).status, 0);
    rmSync(join(x, "package", victim));
    const out = join(x, "stripped.tgz");
    assert.equal(run("tar", ["-czf", out, "-C", x, "package"]).status, 0);
    const v = verify(out);
    assert.notEqual(v.status, 0, `${victim} removal was accepted`);
    assert.match(v.stderr, new RegExp(`${victim.replace(/[./]/g, "\\$&")}`));
  }
});

test("empty, corrupt and truncated WASM are rejected", { skip: skipWasm }, () => {
  const minimal = Buffer.from([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]); // valid module with no exports
  for (const [name, bytes, msg] of [
    ["empty", Buffer.alloc(0), /empty/],
    ["not wasm", Buffer.from("this is not wasm at all"), /not a wasm binary/],
    ["corrupt body", Buffer.concat([minimal, Buffer.from("garbage garbage garbage")]), /does not instantiate/],
    ["no exports", minimal, /rg_abi_version/],
  ]) {
    for (const f of BINARIES) {
      const r = pack(wasmDirWith({ [f]: bytes }));
      assert.notEqual(r.status, 0, `${name} ${f} was accepted`);
      assert.match(r.stderr, msg, `${name} ${f}: ${r.stderr}`);
    }
  }
});

test("swapped WASM binaries are rejected", { skip: skipWasm }, () => {
  const dir = tmp("swap");
  copyFileSync(join(WASM_DIR, "rg_analysis.wasm"), join(dir, "rg_wasm.wasm"));
  copyFileSync(join(WASM_DIR, "rg_wasm.wasm"), join(dir, "rg_analysis.wasm"));
  copyFileSync(join(WASM_DIR, "rg_full.wasm"), join(dir, "rg_full.wasm"));
  const r = pack(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /rg_analysis_features\(\)|rg_source_capabilities\(\)|rg_target_capabilities\(\)/);
});

test("analysis and full binaries swapped are rejected (masks differ in source/target)", { skip: skipWasm }, () => {
  const dir = tmp("swap-full");
  copyFileSync(join(WASM_DIR, "rg_wasm.wasm"), join(dir, "rg_wasm.wasm"));
  copyFileSync(join(WASM_DIR, "rg_full.wasm"), join(dir, "rg_analysis.wasm"));
  copyFileSync(join(WASM_DIR, "rg_analysis.wasm"), join(dir, "rg_full.wasm"));
  const r = pack(dir);
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /rg_analysis\.wasm: rg_(source|target)_capabilities\(\)/);
  assert.match(r.stderr, /rg_full\.wasm: rg_(source|target)_capabilities\(\)/);
});

test("extra files and cache-busted imports leaking into the tarball are rejected", { skip: skipWasm }, () => {
  const good = tarballIn(pack(wasmDirWith({})).out);
  const mutate = (edit) => {
    const dir = tmp("mut");
    assert.equal(run("tar", ["-xzf", good, "-C", dir]).status, 0);
    edit(join(dir, "package"));
    const out = join(dir, "bad.tgz");
    assert.equal(run("tar", ["-czf", out, "-C", dir, "package"]).status, 0);
    return verify(out);
  };
  let r = mutate((p) => { mkdirSync(join(p, "tests")); writeFileSync(join(p, "tests/x.mjs"), ""); });
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /forbidden file/);
  r = mutate((p) => writeFileSync(join(p, "wasm/extra.wasm"), ""));
  assert.match(r.stderr, /unexpected file in wasm/);
  r = mutate((p) => rmSync(join(p, "LICENSE")));
  assert.match(r.stderr, /missing required file: LICENSE/);
  r = mutate((p) => writeFileSync(join(p, "geo/mercator.js"), 'import "./x.js?v=abc";\n'));
  assert.match(r.stderr, /cache-busted import/);
  r = mutate((p) => {
    const f = join(p, "package.json");
    const j = JSON.parse(run("cat", [f]).stdout);
    j.dependencies = { left: "1.0.0" };
    writeFileSync(f, JSON.stringify(j));
  });
  assert.match(r.stderr, /non-empty dependencies/);
});

const tsc = process.env.RG_TSC ?? (run("tsc", ["--version"]).status === 0 ? "tsc" : null);

test("packed declarations type-check strictly (Bundler and NodeNext)", { skip: skipWasm || (tsc ? false : "tsc not found (set RG_TSC)") }, () => {
  const tgz = tarballIn(pack(wasmDirWith({})).out);
  const proj = tmp("ts");
  mkdirSync(join(proj, "node_modules"));
  assert.equal(run("tar", ["-xzf", tgz, "-C", proj]).status, 0);
  symlinkSync(join(proj, "package"), join(proj, "node_modules/rastergeist"), "dir");
  writeFileSync(join(proj, "package.json"), JSON.stringify({ type: "module" }));
  writeFileSync(join(proj, "main.ts"), `
import { ExprBuilder, ExprRef, compileFormula } from "rastergeist";
import { ExprBuilder as B2, ExprRef as R2, compileFormula as c2 } from "rastergeist/expr";
import { TEXTURE_UNITS, frameGuardScope, GLStateGuard } from "rastergeist/maplibre/internals";
import "rastergeist/maplibre";
import "rastergeist/stac";

const b: B2 = new ExprBuilder();          // root builder assignable to /expr
const r: R2 = new ExprRef(b, 0);          // two-arg constructor is public
const nodes: number[][] = b.nodes;
const ir: Uint8Array = compileFormula("b0", { b0: 0 });
const ir2: Uint8Array = c2("b0", { b0: { idx: 0, scale: 2 } });
const units: readonly number[] = TEXTURE_UNITS;
const scope = frameGuardScope({}, [], 0, 1024);
const u: readonly number[] = scope.units;
export { r, nodes, ir, ir2, units, u, GLStateGuard };
`);
  for (const [name, moduleResolution, module] of [["Bundler", "Bundler", "ESNext"], ["NodeNext", "NodeNext", "NodeNext"]]) {
    const r = run(tsc, ["--noEmit", "--strict", "--skipLibCheck", "false", "--target", "ES2022", "--lib", "ES2022,DOM",
      "--module", module, "--moduleResolution", moduleResolution, "main.ts"], { cwd: proj });
    assert.equal(r.status, 0, `${name}: ${r.stdout}${r.stderr}`);
  }
});
