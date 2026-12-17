#!/usr/bin/env node
// Verify a packed `rastergeist` npm tarball: node scripts/verify-npm-tarball.mjs <file.tgz>
//
// Checks the archive itself (not the source tree): file set, zero runtime dependencies, license
// files, no tests/demos/fixtures/cache-busted imports, and that every shipping WASM binary is real,
// instantiates, reports the expected ABI version and all three capability masks, and
// still contain SIMD128 opcodes. Exits non-zero with every problem found.

import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, realpathSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ABI_VERSION_RE = /export const ABI_VERSION\s*=\s*(\d+)\s*;/;
// Shipping binaries and their expected capability masks come from scripts/wasm-profiles.json.
const PROFILES = JSON.parse(readFileSync(new URL("./wasm-profiles.json", import.meta.url), "utf8")).profiles;
const WASM = Object.fromEntries(Object.values(PROFILES).filter((p) => p.shipping).map((p) => [`wasm/${p.basename}`, p.masks]));
// Same absent-export defaults as js/host/wasm_profiles.js moduleMasks().
const MASK_EXPORTS = { analysis: ["rg_analysis_features", 0], source: ["rg_source_capabilities", 0], target: ["rg_target_capabilities", 1] };
const REQUIRED = ["package.json", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "RUZSTD_LICENSE", "host/abi.js", ...Object.keys(WASM)];
const FORBIDDEN = /(^|\/)(tests?|demos?|fixtures?|node_modules|\.git)(\/|$)|\.(tiff?|map|test\.m?js)$|(^|\/)\.env/;

export async function verifyTarball(tgz) {
  const problems = [];
  const fail = (m) => problems.push(m);
  const listing = execFileSync("tar", ["-tzf", tgz], { encoding: "utf8", maxBuffer: 1 << 26 }).split("\n").filter(Boolean);
  for (const e of listing) {
    if (!e.startsWith("package/") || e.split("/").includes("..") || e.startsWith("/")) fail(`unsafe archive entry: ${e}`);
  }
  if (problems.length) return problems;

  const dir = mkdtempSync(join(tmpdir(), "rg-verify-"));
  try {
    execFileSync("tar", ["-xzf", tgz, "-C", dir]);
    const root = join(dir, "package");
    const files = walk(root).sort();

    for (const f of REQUIRED) if (!files.includes(f)) fail(`missing required file: ${f}`);
    for (const f of files) {
      if (FORBIDDEN.test(f)) fail(`forbidden file in tarball: ${f}`);
      if (f.startsWith("wasm/") && !(f in WASM)) fail(`unexpected file in wasm/: ${f}`);
    }

    let pkg = null;
    try { pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8")); } catch { fail("package.json missing or not JSON"); }
    if (pkg) {
      for (const k of ["dependencies", "peerDependencies", "optionalDependencies", "bundleDependencies", "bundledDependencies"]) {
        const v = pkg[k];
        if (v && (Array.isArray(v) ? v.length : Object.keys(v).length)) fail(`package.json has non-empty ${k}`);
      }
      if (pkg.license !== "MIT") fail(`license is ${pkg.license}, expected MIT`);
      if (!/moradology\/rastergeist/.test(JSON.stringify(pkg.repository ?? {}))) fail("repository missing/incorrect");
      const targets = new Set(["rastergeist.js", "rastergeist.d.ts", "host/worker.js", "host/decode_worker.js"]);
      for (const k of ["main", "types"]) typeof pkg[k] === "string" ? targets.add(pkg[k]) : fail(`package.json missing ${k}`);
      const collect = (v) => {
        if (typeof v === "string") targets.add(v);
        else if (v && typeof v === "object") Object.values(v).forEach(collect);
      };
      collect(pkg.exports);
      for (const t of targets) {
        const rel = t.replace(/^\.\//, "");
        if (!rel.startsWith("..") && !existsSync(join(root, rel))) fail(`package.json target missing from tarball: ${t}`);
        else if (rel.startsWith("..")) fail(`package.json target escapes package: ${t}`);
      }
    }

    // Shipped JS must be pristine: no Pages cache-busting query strings on relative imports.
    for (const f of files) {
      if (!/\.(m?js|d\.ts)$/.test(f)) continue;
      if (/\b(?:from|import)\s*\(?\s*["']\.{1,2}\/[^"']*\?v=/.test(readFileSync(join(root, f), "utf8"))) fail(`cache-busted import in ${f}`);
    }

    // Every relative import / `new URL("./x", import.meta.url)` target of shipped JS must be in the tarball.
    const fileSet = new Set(files);
    const importRe = /(?:^|\n)\s*(?:import|export)\b[^;"']*?from\s*["'](\.{1,2}\/[^"'?]+)["']|(?:^|[^\w$.])import\s*["'](\.{1,2}\/[^"'?]+)["']|new\s+URL\(\s*["'](\.{1,2}\/[^"'?]+)["']\s*,\s*import\.meta\.url\s*\)/g;
    for (const f of files) {
      if (!/\.m?js$/.test(f)) continue;
      const src = readFileSync(join(root, f), "utf8");
      for (const m of src.matchAll(importRe)) {
        const spec = m[1] ?? m[2] ?? m[3];
        const target = normalize(join(dirname(f), spec));
        if (target.startsWith("..")) fail(`${f} references ${spec}, which escapes the package`);
        else if (!fileSet.has(target)) fail(`${f} references ${spec}, which is missing from tarball (${target})`);
      }
    }

    let abi = null;
    try { abi = Number(ABI_VERSION_RE.exec(readFileSync(join(root, "host/abi.js"), "utf8"))?.[1]); } catch { /* reported above */ }
    if (!Number.isInteger(abi)) fail("could not read ABI_VERSION from host/abi.js");

    const simd = fileURLToPath(new URL("./verify_simd.py", import.meta.url));
    for (const [rel, expectedMasks] of Object.entries(WASM)) {
      if (!files.includes(rel)) continue;
      const path = join(root, rel);
      const bytes = readFileSync(path);
      if (bytes.length < 8 || bytes.readUInt32BE(0) !== 0x0061736d) { fail(`${rel}: empty or not a WebAssembly binary`); continue; }
      let ex;
      try {
        ({ instance: { exports: ex } } = await WebAssembly.instantiate(bytes, {}));
      } catch (e) { fail(`${rel}: does not instantiate: ${e.message}`); continue; }
      const got = typeof ex.rg_abi_version === "function" ? ex.rg_abi_version() : undefined;
      if (got !== abi) fail(`${rel}: rg_abi_version() = ${got}, expected ${abi}`);
      for (const [kind, [exportName, absent]] of Object.entries(MASK_EXPORTS)) {
        const got = typeof ex[exportName] === "function" ? ex[exportName]() >>> 0 : absent;
        if (got !== expectedMasks[kind]) fail(`${rel}: ${exportName}() = ${got}, expected ${expectedMasks[kind]} (swapped or wrong build?)`);
      }
      try {
        execFileSync("python3", ["-I", simd, path], { stdio: "pipe" });
      } catch (e) { fail(`${rel}: SIMD128 check failed: ${String(e.stderr || e.message).trim().split("\n").pop()}`); }
    }
    return problems;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function walk(root, rel = "") {
  return readdirSync(join(root, rel)).flatMap((n) => {
    const r = rel ? `${rel}/${n}` : n;
    return statSync(join(root, r)).isDirectory() ? walk(root, r) : [r];
  });
}

if (process.argv[1] && realpathSync(fileURLToPath(import.meta.url)) === realpathSync(process.argv[1])) {
  const tgz = process.argv[2];
  if (!tgz || process.argv.length > 3) { console.error("usage: verify-npm-tarball.mjs <file.tgz>"); process.exit(2); }
  const problems = await verifyTarball(tgz).catch((e) => [`verification crashed: ${e.message}`]);
  if (problems.length) {
    console.error(`FAIL ${tgz}`);
    for (const p of problems) console.error(`  - ${p}`);
    process.exit(1);
  }
  console.log(`OK ${tgz}`);
}
