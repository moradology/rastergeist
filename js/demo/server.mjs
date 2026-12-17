// Zero-dependency Node HTTP server with full HTTP 206 Partial Content + Content-Range + ETag
// support for streaming local COG fixtures into the Rastergeist WASM browser demo.
//
//   node js/demo/server.mjs               source mode: js/ modules + target/ WASM (demo, page suites)
//   node js/demo/server.mjs --dist [dir]  the built bundle (default dist/) exactly as shipped, plus
//                                         generated fixtures and the cross-browser smoke page
//                                         (/__rg_test__/, see js/tests/cross_browser_smoke.mjs)

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");
const FIXTURES = path.resolve(ROOT, "../cogzilla/benches/fixtures");
// Every profile in scripts/wasm-profiles.json, as built by scripts/build-pages.sh.
const WASM_DIR = path.resolve(ROOT, "target/wasm32-unknown-unknown/release");
const WASM_ROUTES = new Map(Object.values(JSON.parse(fs.readFileSync(path.join(ROOT, "scripts/wasm-profiles.json"), "utf8")).profiles)
  .map(({ basename }) => [`/wasm/${basename}`, path.join(WASM_DIR, basename)]));
const PORT = Number(process.env.PORT || 8787);
const SMOKE_PAGES = path.resolve(ROOT, "js/tests/cross_browser");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".tif": "image/tiff",
  ".json": "application/json",
  ".ts": "application/typescript; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
};

// Resolve `rel` under `root`, or null when it escapes it (`..`, absolute or encoded paths).
function inside(root, rel) {
  let decoded;
  try { decoded = decodeURIComponent(rel); } catch { return null; }
  const target = path.resolve(root, "." + path.posix.normalize("/" + decoded));
  return target === root || target.startsWith(root + path.sep) ? target : null;
}

function serveFile(req, res, filePath) {
  let stat;
  try {
    stat = fs.statSync(filePath);
  } catch {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  const ext = path.extname(filePath);
  const contentType = MIME[ext] || "application/octet-stream";
  const etag = `"${stat.size}-${Math.floor(stat.mtimeMs)}"`;

  const commonHeaders = {
    "Content-Type": contentType,
    "Accept-Ranges": "bytes",
    "ETag": etag,
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Expose-Headers": "Content-Range, ETag, Content-Length",
    "Cache-Control": "no-store",
  };

  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    if (!m) {
      res.writeHead(416, { "Content-Range": `bytes */${stat.size}` });
      res.end();
      return;
    }
    const start = Number(m[1]);
    const end = m[2] ? Math.min(Number(m[2]), stat.size - 1) : stat.size - 1;
    if (start > end || start >= stat.size) {
      res.writeHead(416, { "Content-Range": `bytes */${stat.size}` });
      res.end();
      return;
    }
    const chunkLen = end - start + 1;
    res.writeHead(206, {
      ...commonHeaders,
      "Content-Range": `bytes ${start}-${end}/${stat.size}`,
      "Content-Length": String(chunkLen),
    });
    fs.createReadStream(filePath, { start, end, highWaterMark: 16 * 1024 }).pipe(res);
    return;
  }

  res.writeHead(200, {
    ...commonHeaders,
    "Content-Length": String(stat.size),
  });
  fs.createReadStream(filePath).pipe(res);
}

// The built bundle: every path maps into `dist`; extensionless page routes (/map) get `.html`.
// Fixtures fall back to js/demo/fixtures, where CI generates the mosaic set.
function distHandler(dist) {
  return (req, res) => {
    const urlPath = new URL(req.url, "http://localhost").pathname;
    if (urlPath.startsWith("/__rg_test__/")) {
      const target = inside(SMOKE_PAGES, urlPath.slice("/__rg_test__/".length));
      if (target) return serveFile(req, res, target);
    } else if (urlPath.startsWith("/fixtures/")) {
      const name = path.basename(urlPath);
      const local = [path.join(dist, "fixtures", name), path.join(__dirname, "fixtures", name), path.join(FIXTURES, name)];
      return serveFile(req, res, local.find((f) => fs.existsSync(f)) ?? local[0]);
    } else {
      const target = inside(dist, urlPath === "/" ? "index.html" : urlPath);
      if (target) {
        const page = !path.extname(target) && fs.existsSync(target + ".html") ? target + ".html" : target;
        return serveFile(req, res, page);
      }
    }
    res.writeHead(404);
    res.end("Not found");
  };
}

function sourceHandler(req, res) {
  const urlPath = new URL(req.url, `http://localhost:${PORT}`).pathname;
  if (urlPath === "/" || urlPath === "/index.html" || urlPath === "/stream" || urlPath === "/stream.html") {
    return serveFile(req, res, path.join(__dirname, "index.html"));
  }
  if (urlPath === "/map" || urlPath === "/map.html") {
    return serveFile(req, res, path.join(__dirname, "map.html"));
  }
  if (urlPath === "/maplibre" || urlPath === "/maplibre.html") {
    return serveFile(req, res, path.join(__dirname, "maplibre.html"));
  }
  if (urlPath.startsWith("/maplibre/")) {
    // The MapLibre custom layer module (js/maplibre/*); basename() keeps requests inside it.
    return serveFile(req, res, path.join(ROOT, "js/maplibre", path.basename(urlPath)));
  }
  if (urlPath === "/rastergeist.js" || urlPath === "/rastergeist.d.ts") {
    return serveFile(req, res, path.join(ROOT, "js", path.basename(urlPath)));
  }
  if (urlPath.startsWith("/geo/")) {
    return serveFile(req, res, path.join(ROOT, "js/geo", path.basename(urlPath)));
  }
  if (urlPath === "/stac-mosaic" || urlPath === "/stac-mosaic.html") {
    return serveFile(req, res, path.join(__dirname, "stac-mosaic.html"));
  }
  if (urlPath.startsWith("/host/")) {
    // Nested host modules (js/host/gl/*); the resolved path must stay inside js/host.
    const hostRoot = path.join(ROOT, "js/host");
    const target = path.resolve(hostRoot, urlPath.slice("/host/".length));
    if (target.startsWith(hostRoot + path.sep)) return serveFile(req, res, target);
  }
  if (urlPath.startsWith("/stac/")) {
    const name = path.basename(urlPath);
    return serveFile(req, res, path.join(ROOT, "js/stac", name));
  }
  if (WASM_ROUTES.has(urlPath)) {
    return serveFile(req, res, WASM_ROUTES.get(urlPath));
  }
  if (urlPath.startsWith("/fixtures/")) {
    const name = path.basename(urlPath);
    const local = path.join(__dirname, "fixtures", name);
    return serveFile(req, res, fs.existsSync(local) ? local : path.join(FIXTURES, name));
  }
  res.writeHead(404);
  res.end("Not found");
}

/**
 * Create (but do not start) the demo server. `{ dist }` serves a built bundle directory
 * instead of the source tree. Listen on port 0 for an ephemeral loopback port.
 */
export function createDemoServer({ dist = null } = {}) {
  if (dist && !fs.existsSync(path.join(dist, "host/worker.js"))) {
    throw Error(`${dist} is not a built bundle (missing host/worker.js): run scripts/build-pages.sh`);
  }
  return http.createServer(dist ? distHandler(path.resolve(dist)) : sourceHandler);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const flag = process.argv.indexOf("--dist");
  const next = flag >= 0 ? process.argv[flag + 1] : undefined;
  const dist = flag < 0 ? null : path.resolve(next && !next.startsWith("--") ? next : path.join(ROOT, "dist"));
  const server = createDemoServer({ dist });
  server.listen(PORT, "127.0.0.1", () => {
    const { port } = server.address();
    console.log(`Rastergeist demo server listening at http://127.0.0.1:${port}` + (dist ? ` (bundle ${dist})` : ""));
    console.log(`  TMS Map:     http://127.0.0.1:${port}/map`);
    console.log(`  STAC Mosaic: http://127.0.0.1:${port}/stac-mosaic`);
    console.log(`  MapLibre:    http://127.0.0.1:${port}/maplibre`);
    console.log(`  Stream:      http://127.0.0.1:${port}/stream`);
    if (dist) console.log(`  Smoke page:  http://127.0.0.1:${port}/__rg_test__/smoke.html?autorun=1`);
  });
}
