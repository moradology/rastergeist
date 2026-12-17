#!/usr/bin/env node
// Copies the runtime files rastergeist loads by URL (planner and decoder workers, their module
// graph and both WASM variants) into a same-origin, versioned folder. Use it with bundlers that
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

import { cpSync, existsSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const DIRS = ["host", "geo", "stac", "wasm"];
const REQUIRED = ["host/worker.js", "host/decode_worker.js", "wasm/rg_wasm.wasm", "wasm/rg_analysis.wasm"];

export function copyRastergeistAssets({ out, base = "/", prefix = "rastergeist", from, version } = {}) {
  if (!out) throw new TypeError("copyRastergeistAssets: `out` is required");
  const root = from ?? fileURLToPath(new URL("../", import.meta.url));
  version ??= JSON.parse(readFileSync(join(root, "package.json"), "utf8")).version;
  for (const f of REQUIRED) {
    if (!existsSync(join(root, f))) throw new Error(`rastergeist asset missing: ${join(root, f)}`);
  }
  const rel = `${prefix}/${version}`;
  const dest = join(out, ...rel.split("/"));
  rmSync(dest, { recursive: true, force: true });
  for (const dir of DIRS) {
    cpSync(join(root, dir), join(dest, dir), {
      recursive: true,
      filter: (src) => !src.endsWith(".d.ts") && !/\.test\.mjs$/.test(src),
    });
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
