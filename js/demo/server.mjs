// Zero-dependency Node HTTP server with full HTTP 206 Partial Content + Content-Range + ETag
// support for streaming local COG fixtures into the Rastergeist WASM browser demo.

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

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".tif": "image/tiff",
  ".json": "application/json",
  ".ts": "application/typescript; charset=utf-8",
};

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

const server = http.createServer((req, res) => {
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
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Rastergeist demo server listening at http://127.0.0.1:${PORT}`);
  console.log(`  TMS Map:     http://127.0.0.1:${PORT}/map`);
  console.log(`  STAC Mosaic: http://127.0.0.1:${PORT}/stac-mosaic`);
  console.log(`  MapLibre:    http://127.0.0.1:${PORT}/maplibre`);
  console.log(`  Stream:      http://127.0.0.1:${PORT}/stream`);
});
