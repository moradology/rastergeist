// Opt-in live network benchmark. Build dist first, then node js/tests/nlcd_bench.mjs.
// Use the real worker and WebGL2 layer on a transparent canvas to isolate raster coverage.
import { chromium } from "playwright";
import http from "node:http";
import { readFileSync } from "node:fs";
import { resolve, extname } from "node:path";
const url = readFileSync("js/demo/maplibre.html", "utf8").match(/const NLCD_2024 = "([^"]+)/)[1];
const root = resolve(process.env.RG_DIST ?? "dist");
const server = http.createServer((req, res) => {
  if (req.url === "/") return res.end("<!doctype html><canvas width=1024 height=640></canvas>");
  const file =
    req.url === "/tests/maplibre_harness.mjs"
      ? "js/tests/maplibre_harness.mjs"
      : resolve(root, "." + req.url.split("?")[0]);
  if (file.startsWith(root + "/") || file === "js/tests/maplibre_harness.mjs") {
    try {
      const bytes = readFileSync(file);
      res.setHeader("Content-Type", extname(file) === ".wasm" ? "application/wasm" : "text/javascript");
      return res.end(bytes);
    } catch {}
  }
  res.writeHead(404).end();
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
let browser;
try {
  browser = await chromium.launch({
    args: process.platform === "darwin" ? ["--use-angle=metal", "--enable-gpu"] : ["--enable-unsafe-swiftshader"],
  });
  const page = await browser.newPage();
  let ranges = [];
  const seen = new Set();
  page.on("request", (req) => {
    if (req.url() === url) ranges.push(req.headers().range);
  });
  page.on("console", (msg) => {
    if (msg.type() !== "log" || !msg.text().startsWith("{")) return;
    let repeats = 0;
    for (const range of ranges) {
      if (seen.has(range)) repeats++;
      seen.add(range);
    }
    console.log(JSON.stringify({ ...JSON.parse(msg.text()), requests: ranges.length, repeats, ranges }));
    ranges = [];
  });
  page.on("pageerror", console.error);
  await page.goto("http://127.0.0.1:" + server.address().port);
  await page.evaluate(async (url) => {
    const { FakeMap, maplibreMatrix } = await import("/tests/maplibre_harness.mjs");
    const { RastergeistLayer } = await import("/maplibre/rastergeist-layer.js");
    const map = new FakeMap({ zoom: 6.31 });
    let moving = false;
    map.isMoving = () => moving;
    const canvas = document.querySelector("canvas"),
      { width, height } = canvas;
    const gl = canvas.getContext("webgl2", { stencil: true, antialias: false });
    const layer = new RastergeistLayer({
      id: "bench",
      url,
      range: [0, 255],
      colormap: "nlcd",
      filter: "nearest",
      opacity: 0.85,
    });
    let error,
      done = 0,
      last;
    layer.on("done", (m) => {
      done++;
      last = m;
    });
    layer.on("error", (e) => (error = e.message));
    layer.onAdd(map, gl);
    const rgba = new Uint8Array(width * height * 4);
    const a = -118;
    for (const [name, lng, zoom] of [
      ["cold", a, 6.31],
      ["pan", a + 3, 6.31],
      ["back", a, 6.31],
      ["zoomIn", a, 8.8],
      ["east", a + 1, 8.8],
      ["west", a, 8.8],
      ["zoomOut", a, 6.31],
      ["newArea", a + 12, 6.31],
      ["home", a, 6.31],
    ]) {
      map.zoom = zoom;
      map.transform.worldSize = 512 * 2 ** zoom;
      const { matrix } = maplibreMatrix({ lng, lat: 44, width, height, zoom });
      const start = performance.now(),
        before = done;
      const frames = [];
      let prev = -1;
      for (;;) {
        if (error || performance.now() - start > 90000) throw Error(error || "timeout " + name);
        await new Promise(requestAnimationFrame);
        gl.clear(gl.COLOR_BUFFER_BIT);
        layer.render(gl, matrix);
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
        let n = 0;
        for (let i = 3; i < rgba.length; i += 4) if (rgba[i]) n++;
        const pct = Math.round((n * 1000) / (width * height)) / 10;
        const t = layer.getTelemetry(),
          ms = Math.round(performance.now() - start);
        if (pct !== prev) frames.push([ms, pct]);
        prev = pct;
        if (done > before && t.state === "idle") {
          const { httpGets, totalBytesIn: bytes, elapsedMs } = last;
          if (gl.getError() !== gl.NO_ERROR || pct === 0) throw Error("Invalid raster for " + name);
          const hash = await crypto.subtle.digest("SHA-256", rgba);
          const sha256 = Array.from(new Uint8Array(hash), (v) => v.toString(16).padStart(2, "0")).join("");
          console.log(
            JSON.stringify({ name, ms, httpGets, bytes, worker: Math.round(elapsedMs), frames, sha256 }),
          );
          break;
        }
      }
    }
    // Sweep across cached terrain in both directions, then into an unseen area.
    // Count actual HTTP requests separately because plans can be superseded.
    for (const [from, to, name] of [
      [a, a + 9, "sweep"],
      [a + 9, a, "returnSweep"],
      [a, a + 22, "longSweep"],
      [a + 22, a, "longReturn"],
    ]) {
      const start = performance.now(),
        plans = layer.getTelemetry().plans;
      const coverage = [];
      let settledAt, fullAt;
      for (;;) {
        if (error || performance.now() - start > 90000) throw Error(error || "timeout sweep");
        await new Promise(requestAnimationFrame);
        const fraction = Math.min(1, (performance.now() - start) / 1200);
        moving = fraction < 1;
        if (!moving) settledAt ??= performance.now();
        const { matrix } = maplibreMatrix({
          lng: from + (to - from) * fraction,
          lat: 44,
          width,
          height,
          zoom: map.zoom,
        });
        gl.clear(gl.COLOR_BUFFER_BIT);
        layer.render(gl, matrix);
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
        let n = 0;
        for (let i = 3; i < rgba.length; i += 4) if (rgba[i]) n++;
        const pct = (100 * n) / (width * height);
        if (moving) coverage.push(pct);
        else if (pct >= 99.9) fullAt ??= performance.now();
        const t = layer.getTelemetry();
        if (!moving && t.state === "idle") {
          console.log(
            JSON.stringify({
              name,
              plans: t.plans - plans,
              samples: coverage.length,
              min: Math.min(...coverage),
              mean: coverage.reduce((a, b) => a + b, 0) / coverage.length,
              full: fullAt ? Math.round(fullAt - settledAt) : null,
              settle: Math.round(performance.now() - settledAt),
            }),
          );
          break;
        }
      }
    }
    layer.onRemove(map, gl);
  }, url);
} finally {
  await browser?.close();
  server.close();
}
