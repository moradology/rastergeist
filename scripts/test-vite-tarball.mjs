#!/usr/bin/env node
// Real Vite production build against the packed npm tarball.
//   node scripts/test-vite-tarball.mjs [--wasm-dir dist/wasm]
// Packs with scripts/pack-npm.sh, installs the .tgz + vite into a throwaway consumer app, runs
// `vite build --base /maps/`, then asserts every shipping WASM profile is emitted as an asset and
// the bundled worker chunks have no unresolved relative ./host/, ./gl/ or ./scheduler.js imports.

import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = fileURLToPath(new URL("..", import.meta.url));
const wasmDir = resolve(process.argv[2] === "--wasm-dir" ? process.argv[3] : "dist/wasm");
const profiles = JSON.parse(readFileSync(join(REPO, "scripts/wasm-profiles.json"), "utf8")).profiles;
const shipping = Object.values(profiles).filter((p) => p.shipping).map((p) => p.basename);

const tmp = mkdtempSync(join(tmpdir(), "rg-vite-"));
const run = (cmd, args, cwd) => {
  const r = spawnSync(cmd, args, { cwd, encoding: "utf8", maxBuffer: 1 << 26 });
  if (r.status !== 0) throw new Error(`${cmd} ${args.join(" ")} failed (${r.status})\n${r.stdout}\n${r.stderr}`);
  return r.stdout;
};
const walk = (d) => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)]));

try {
  const out = join(tmp, "out");
  const tgz = run("bash", [join(REPO, "scripts/pack-npm.sh"), "--wasm-dir", wasmDir, "--out", out], REPO).trim().split("\n").pop();

  const app = join(tmp, "app");
  mkdirSync(join(app, "src"), { recursive: true });
  writeFileSync(join(app, "package.json"), JSON.stringify({ name: "rg-vite-smoke", private: true, type: "module" }));
  writeFileSync(join(app, "index.html"), '<!doctype html><div id="map"></div><script type="module" src="/src/main.js"></script>\n');
  writeFileSync(join(app, "src/main.js"), [
    'import { RastergeistClient } from "rastergeist";',
    'import { RastergeistLayer } from "rastergeist/maplibre";',
    "window.__rg = { RastergeistClient, RastergeistLayer };",
    "",
  ].join("\n"));
  run("npm", ["install", "--no-audit", "--no-fund", "--ignore-scripts", tgz, "vite"], app);
  run("npx", ["vite", "build", "--base", "/maps/"], app);

  const assets = join(app, "dist/assets");
  const files = walk(assets).map((f) => f.slice(assets.length + 1));
  const problems = [];
  for (const base of shipping) {
    const stem = base.replace(/\.wasm$/, "");
    if (!files.some((f) => f.startsWith(stem) && f.endsWith(".wasm"))) problems.push(`dist/assets has no ${base}`);
  }
  const workers = files.filter((f) => /worker.*\.js$/i.test(f));
  if (workers.length === 0) problems.push("no bundled worker JS in dist/assets");
  for (const f of walk(join(app, "dist")).filter((f) => f.endsWith(".js"))) {
    const m = readFileSync(f, "utf8").match(/(?:from|import)\s*\(?\s*["']\.\/(?:host\/|gl\/|scheduler\.js)[^"']*["']/g);
    if (m) problems.push(`${f.slice(app.length + 1)}: unresolved relative imports ${[...new Set(m)].join(", ")}`);
  }
  if (problems.length) throw new Error(`Vite smoke FAILED:\n  - ${problems.join("\n  - ")}\nassets: ${files.join(", ")}`);
  console.log(`OK vite build: ${shipping.length} wasm profiles, ${workers.length} worker chunk(s): ${files.join(", ")}`);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
