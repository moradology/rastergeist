#!/usr/bin/env node
// Validate shipped WASM binaries against scripts/wasm-profiles.json. See docs/wasm-size.md.
import { readFileSync, readdirSync, appendFileSync, realpathSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join, basename } from "node:path";
import { fileURLToPath } from "node:url";
import { WASM_ABI_VERSION, moduleMasks } from "../js/host/wasm_profiles.js";

const here = dirname(fileURLToPath(import.meta.url));
export const PROFILES_PATH = join(here, "wasm-profiles.json");

export function loadProfiles(path = PROFILES_PATH) {
  return JSON.parse(readFileSync(path, "utf8"));
}

/** Exact inventory: every shipping profile present, nothing else. Returns error strings. */
export function checkInventory(files, table) {
  const errors = [];
  const shipping = Object.entries(table.profiles).filter(([, p]) => p.shipping);
  const expected = new Set(shipping.map(([, p]) => p.basename));
  const present = new Set(files.filter((f) => f.endsWith(".wasm")));
  for (const f of expected) if (!present.has(f)) errors.push(`missing shipped binary: ${f}`);
  for (const f of present) if (!expected.has(f)) errors.push(`unbudgeted binary: ${f}`);
  return errors;
}

/** Inclusive ceilings. Returns error strings. */
export function checkBudget(name, profile, raw, gzip9) {
  const errors = [];
  if (raw > profile.ceiling.raw) errors.push(`${name}: raw ${raw} exceeds ceiling ${profile.ceiling.raw}`);
  if (gzip9 > profile.ceiling.gzip9) errors.push(`${name}: gzip-9 ${gzip9} exceeds ceiling ${profile.ceiling.gzip9}`);
  return errors;
}

/** Each profile's expected masks: base masks OR the bits of its features. Returns error strings. */
export function checkProfileMasks(table) {
  const errors = [];
  for (const [name, p] of Object.entries(table.profiles)) {
    const want = { ...table.baseMasks };
    for (const f of p.features) {
      const bits = table.features[f];
      if (!bits) { errors.push(`${name}: unmapped feature ${f}`); continue; }
      for (const [k, b] of Object.entries(bits)) want[k] |= b;
    }
    for (const k of Object.keys(table.baseMasks)) {
      if (p.masks?.[k] !== want[k]) errors.push(`${name}: ${k} mask ${p.masks?.[k]} != ${want[k]} implied by its features`);
    }
  }
  return errors;
}

/** Instantiate `bytes` (no imports) and compare its ABI version and masks with `profile`. */
export async function checkModuleMasks(name, profile, bytes) {
  const got = moduleMasks((await WebAssembly.instantiate(bytes, {})).instance.exports);
  const errors = [];
  if (got.abi !== WASM_ABI_VERSION) errors.push(`${name}: ABI version ${got.abi}, expected ${WASM_ABI_VERSION}`);
  for (const k of ["analysis", "source", "target"]) {
    if (got[k] !== profile.masks[k]) errors.push(`${name}: ${k} mask ${got[k]}, expected ${profile.masks[k]} (swapped or mis-built binary?)`);
  }
  return errors;
}

// Shell out to gzip so sizes match `gzip -9nc` baselines exactly (zlib output differs by KBs).
export const gzip9Size = (bytes) =>
  execFileSync("gzip", ["-9nc"], { input: bytes, maxBuffer: 1 << 30 }).length;
export const isValidWasm = (bytes) => WebAssembly.validate(bytes);

const signed = (n) => (n >= 0 ? `+${n}` : `${n}`);

export function renderTable(rows, table) {
  const lines = [
    "| Profile | Binary | Metric | Bytes | vs baseline | vs ceiling | Ceiling |",
    "|---|---|---|---:|---:|---:|---:|",
  ];
  for (const r of rows) {
    for (const [metric, key, actual] of [["raw", "raw", r.raw], ["gzip-9", "gzip9", r.gzip9]]) {
      const rev = r.profile.baselineRevision ?? table.baselineRevision;
      lines.push(`| ${r.name} | ${r.basename} | ${metric} | ${actual} | ${signed(actual - r.profile.baseline[key])} (${rev}) | ${signed(actual - r.profile.ceiling[key])} | ${r.profile.ceiling[key]} |`);
    }
  }
  return lines.join("\n");
}

function tool(cmd, args) {
  try {
    return execFileSync(cmd, args, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).split("\n")[0].trim();
  } catch {
    return "unavailable";
  }
}

function usage() {
  console.error("usage: check-wasm-size.mjs [--dir DIR] | --profile NAME PATH");
  process.exit(2);
}

async function main(argv) {
  const table = loadProfiles();
  let dir = "dist/wasm", profileName = null, path = null;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--dir" && argv[i + 1]) dir = argv[++i];
    else if (argv[i] === "--profile" && argv[i + 2]) { profileName = argv[++i]; path = argv[++i]; }
    else usage();
  }
  const errors = checkProfileMasks(table);
  let targets;
  if (profileName) {
    const p = table.profiles[profileName];
    if (!p) { console.error(`unknown profile: ${profileName}`); process.exit(2); }
    targets = [[profileName, p, path]];
  } else {
    let files;
    try { files = readdirSync(dir); } catch { console.error(`cannot read directory: ${dir}`); process.exit(2); }
    errors.push(...checkInventory(files, table));
    targets = Object.entries(table.profiles)
      .filter(([, p]) => p.shipping && files.includes(p.basename))
      .map(([n, p]) => [n, p, join(dir, p.basename)]);
  }

  const rows = [];
  for (const [name, profile, file] of targets) {
    const bytes = readFileSync(file);
    if (!isValidWasm(bytes)) { errors.push(`${name}: WebAssembly.validate failed for ${file}`); continue; }
    try {
      execFileSync("python3", [join(here, "verify_simd.py"), file], { stdio: ["ignore", "ignore", "pipe"] });
    } catch (e) {
      errors.push(`${name}: SIMD verification failed for ${file}: ${String(e.stderr || e.message).trim().split("\n").pop()}`);
    }
    const raw = bytes.length, gzip9 = gzip9Size(bytes);
    errors.push(...await checkModuleMasks(name, profile, bytes));
    errors.push(...checkBudget(name, profile, raw, gzip9));
    rows.push({ name, basename: basename(file), profile, raw, gzip9 });
  }

  const versions = `rustc: ${tool("rustc", ["--version"])}\nwasm-opt: ${tool("wasm-opt", ["--version"])}\ngzip: ${tool("gzip", ["--version"])}`;
  const md = [renderTable(rows, table), "", errors.length ? errors.map((e) => `- FAIL: ${e}`).join("\n") : "All shipped WASM profiles within budget."].join("\n");
  console.log(versions + "\n\n" + md);
  if (process.env.GITHUB_STEP_SUMMARY) {
    appendFileSync(process.env.GITHUB_STEP_SUMMARY, `### WASM size gate\n\n\`\`\`\n${versions}\n\`\`\`\n\n${md}\n`);
  }
  for (const e of errors) console.error(e);
  process.exit(errors.length ? 1 : 0);
}

function isMain() {
  if (!process.argv[1]) return false;
  try {
    return realpathSync(fileURLToPath(import.meta.url)) === realpathSync(process.argv[1]);
  } catch {
    return false;
  }
}

if (isMain()) await main(process.argv.slice(2));
