#!/usr/bin/env node
// Copies the runtime files rastergeist loads by URL (planner and decoder workers, their module
// graph and all WASM profiles) into a same-origin, versioned folder. Use it with bundlers that
// do not follow `new Worker(new URL(...))`, such as esbuild, and pass the printed URLs to the
// client:
//
//   npx rastergeist-copy-assets --out public --base /
//   new RastergeistClient({ workerUrl: "/rastergeist/0.1.0/host/worker.js",
//                           decodeWorkerUrl: "/rastergeist/0.1.0/host/decode_worker.js" })
//
// Options: --out <dir> (required; your static root), --base <public URL of --out> (default "/"),
// --prefix <folder under --out> (default "rastergeist"), --version <folder name> (default: the
// package version), --from <package dir> (default: this package). Zero dependencies; Node >= 18.

import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, renameSync, rmSync } from "node:fs";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DIRS = ["host", "geo", "stac", "wasm"];
const REQUIRED = ["host/worker.js", "host/decode_worker.js", "wasm/rg_wasm.wasm", "wasm/rg_analysis.wasm", "wasm/rg_full.wasm"];

// A folder-name component must be a plain relative segment: no empty/`.`/`..`, separators,
// drive letters, or control characters.
function segments(value, what, { multi }) {
  if (typeof value !== "string" || value === "") throw new Error(`rastergeist: invalid ${what}: must be a non-empty string`);
  if (/[\u0000-\u001f\u007f\\:]/.test(value) || isAbsolute(value) || value.startsWith("/")) {
    throw new Error(`rastergeist: invalid ${what}: ${JSON.stringify(value)}`);
  }
  const parts = value.split("/");
  if ((!multi && parts.length > 1) || parts.some((p) => p === "" || p === "." || p === "..")) {
    throw new Error(`rastergeist: invalid ${what}: ${JSON.stringify(value)}`);
  }
  return parts;
}

const inside = (parent, child) => {
  const rel = relative(parent, child);
  return rel !== "" && !rel.startsWith("..") && !isAbsolute(rel);
};

export function copyRastergeistAssets({ out, base = "/", prefix = "rastergeist", from, version } = {}) {
  if (!out) throw new TypeError("copyRastergeistAssets: `out` is required");
  const root = from ?? fileURLToPath(new URL("../", import.meta.url));
  version ??= JSON.parse(readFileSync(join(root, "package.json"), "utf8")).version;
  for (const f of REQUIRED) {
    if (!existsSync(join(root, f))) throw new Error(`rastergeist asset missing: ${join(root, f)}`);
  }
  const parts = [...segments(prefix, "prefix", { multi: true }), ...segments(version, "version", { multi: false })];
  const rel = parts.join("/");
  const outDir = resolve(out);
  const dest = resolve(outDir, ...parts);
  if (!inside(outDir, dest)) throw new Error(`rastergeist: destination escapes --out: ${dest}`);
  const src = resolve(root);
  if (dest === src || inside(src, dest) || inside(dest, src) || inside(src, outDir)) {
    throw new Error(`rastergeist: source (${src}) and output (${dest}) overlap`);
  }
  // Copy into a sibling staging directory and swap it in only once everything succeeded, so a
  // failed copy never destroys the previous deployment.
  mkdirSync(dirname(dest), { recursive: true });
  const staging = mkdtempSync(join(dirname(dest), `.${parts[parts.length - 1]}.tmp-`));
  const backup = `${staging}.old`;
  let swapped = false;
  try {
    for (const dir of DIRS) {
      cpSync(join(root, dir), join(staging, dir), {
        recursive: true,
        filter: (p) => !p.endsWith(".d.ts") && !/\.test\.mjs$/.test(p),
      });
    }
    const had = existsSync(dest);
    if (had) renameSync(dest, backup);
    try {
      renameSync(staging, dest);
    } catch (e) {
      if (had) renameSync(backup, dest);
      throw e;
    }
    swapped = true;
    if (had) rmSync(backup, { recursive: true, force: true });
  } finally {
    if (!swapped) rmSync(staging, { recursive: true, force: true });
  }
  const at = `${base.endsWith("/") ? base : `${base}/`}${rel}`;
  return { dir: dest, workerUrl: `${at}/host/worker.js`, decodeWorkerUrl: `${at}/host/decode_worker.js` };
}

// npm links bins through node_modules/.bin, so compare real paths.
if (process.argv[1] && fileURLToPath(import.meta.url) === realpathSync(process.argv[1])) {
  const args = {};
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i]?.replace(/^--/, "");
    if (!["out", "base", "prefix", "from", "version"].includes(key) || argv[i + 1] === undefined) {
      console.error("usage: rastergeist-copy-assets --out <dir> [--base /] [--prefix rastergeist] [--version v] [--from dir]");
      process.exit(2);
    }
    args[key] = argv[i + 1];
  }
  try {
    console.log(JSON.stringify(copyRastergeistAssets(args), null, 2));
  } catch (e) {
    console.error(e.message);
    process.exit(1);
  }
}
