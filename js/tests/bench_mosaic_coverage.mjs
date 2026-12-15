// Live end-to-end Auto coverage trace. Run from a built checkout with Playwright installed.
// Pass JS checkout roots as arguments to compare them against the same local WASM.
import { chromium } from "playwright";
import { createServer } from "node:http";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import assert from "node:assert/strict";
import { measureCoverage } from "./mosaic_coverage.mjs";

const roots = process.argv.slice(2);
if (!roots.length) roots.push(".");
const viewport = { width: Number(process.env.WIDTH || 1440), height: Number(process.env.HEIGHT || 900) };
const steps = ["cold", "pan", "return", "zoomIn", "zoomOut", "zoomIn",
  "alps", "zoomOut", "zoomIn", "grand-canyon", "zoomOut", "zoomIn"];
const wasm = resolve("target/wasm32-unknown-unknown/release/rg_wasm.wasm");
const server = createServer(async (req, res) => {
  const [, index, name] = new URL(req.url, "http://localhost").pathname.match(
    /^\/(\d+)\/(stac-mosaic|wasm\/rg_wasm\.wasm|[\w-]+(?:\/[\w-]+)*\.m?js)$/,
  ) ?? [];
  try {
    if (!roots[index]) throw Error();
    const html = name === "stac-mosaic";
    const bytes = await readFile(name.endsWith(".wasm") ? wasm : resolve(roots[index], "js", html ? "demo/stac-mosaic.html" : name));
    res.setHeader("Content-Type", html ? "text/html" : name.endsWith(".wasm") ? "application/wasm" : "text/javascript");
    res.end(html ? bytes.toString().replace("</script>", `
      let measurement;
      client.on("done", m => {
        if (m.viewportId !== client.renderId) return;
        const proof = m.proof;
        measurement = {
          firstPaintMs: m.firstPaintMs, fetchedBytes: m.totalBytesIn, uploadedBytes: m.stripBytes,
          peakArenaBytes: m.stats?.peakArenaBytes, sessionPeakGpuBytes: proof?.peakGpuBytes,
          ledgerDiff: proof?.pagedLedger ? proof.pagedLedger.gpuBytes - proof.gpuBytes : null,
        };
      });
      window.probe = () => ({
        measurement, footprintCoverage: currentMosaic?.footprintCoverage,
        seq: controller.seq, searching: controller.searching, bounds: getBounds(),
        rendered: client.lastRenderOpts?.bounds, complete: lastDone?.renderId === client.renderId,
        scenes: currentMosaic?.scenes.length, status: $("status").textContent,
        error: $("alert").hidden ? "" : $("alert").textContent,
      });
    </script>`) : bytes);
  } catch { res.writeHead(404).end(); }
});

// Decode the actual composited screen outside the timed section. The renderer clears to #0b0f17.
async function gaps(page, png) {
  const pixels = await page.evaluateHandle(async encoded => {
    const bitmap = await createImageBitmap(await (await fetch("data:image/png;base64," + encoded)).blob());
    const { width, height } = bitmap;
    const ctx = new OffscreenCanvas(width, height).getContext("2d");
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    return ctx.getImageData(0, 0, width, height);
  }, png.toString("base64"));
  try {
    return await pixels.evaluate(measureCoverage);
  } finally {
    await pixels.dispose();
  }
}

async function trace(browser, index) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const directory = resolve(process.env.OUT || "target/coverage", String(index));
  await mkdir(directory, { recursive: true });
  const seen = new Set(), rows = [];
  let counts, seq = 0;
  page.on("request", req => {
    if (req.method() === "POST") counts.searches++;
    const range = req.headers().range;
    if (!range) return;
    const key = req.url() + " " + range;
    counts.ranges++;
    if (seen.has(key)) counts.repeats++;
    seen.add(key);
  });
  page.on("pageerror", err => console.error(err.message));
  try {
    for (const [n, step] of steps.entries()) {
      counts = { searches: 0, ranges: 0, repeats: 0 };
      const start = performance.now();
      if (!n) {
        await page.goto("http://127.0.0.1:" + server.address().port + "/" + index + "/stac-mosaic?preset=wide");
        await page.addStyleTag({ content: ".hud,.zoom-ctrl,#gridOverlay{visibility:hidden!important}" });
        await page.evaluate(() => { const m = document.getElementById("showMesh"); if (m.checked) m.click(); });
      } else if (step === "pan" || step === "return") {
        const x = viewport.width / 2, y = viewport.height / 2;
        await page.mouse.move(x, y);
        await page.mouse.down();
        await page.mouse.move(x + (step === "pan" ? -200 : 200), y, { steps: 8 });
        await page.mouse.up();
      } else if (step.startsWith("zoom")) {
        await page.evaluate(id => document.getElementById(id).click(), step);
      } else {
        await page.evaluate(value => {
          const jump = document.getElementById("jumpPreset");
          jump.value = value;
          jump.dispatchEvent(new Event("change"));
        }, step);
      }
      const state = await (await page.waitForFunction(prev => {
        const s = window.probe?.();
        if (s?.error) return s;
        if (s && s.seq > prev && !s.searching && s.complete && s.status.startsWith("Done") &&
            s.bounds.every((v, i) => v === s.rendered?.[i])) return s;
      }, seq, { timeout: 120000 })).jsonValue();
      const ms = Math.round(performance.now() - start);
      assert.ok(!state.error, state.error);
      seq = state.seq;
      const png = await page.screenshot();
      await writeFile(resolve(directory, n + "-" + step + ".png"), png);
      // Live imagery can contain genuine nodata. The deterministic footprint
      // assertions live in mosaic_pixel_coverage_oracle.test.mjs.
      assert.ok(state.scenes > 0, "No scenes");
      const coverage = await gaps(page, png);
      assert.notEqual(coverage.uncovered, viewport.width * viewport.height, "Entire screenshot is clear");
      const row = { index, n, step, ms, ...coverage, scenes: state.scenes, ...counts, bounds: state.bounds,
        footprintCoverage: state.footprintCoverage, ...state.measurement };
      rows.push(row);
      console.log(JSON.stringify(row));
    }
    const sum = k => rows.reduce((s, r) => s + r[k], 0);
    const summary = { root: roots[index], viewport, ms: sum("ms"), meanGap: sum("gap") / rows.length,
      worstGap: Math.max(...rows.map(r => r.gap)), repeats: sum("repeats"), ranges: sum("ranges"), searches: sum("searches") };
    console.log(JSON.stringify(summary));
    await writeFile(resolve(directory, "trace.json"), JSON.stringify({ summary, rows }, null, 2));
    return rows.map(r => r.bounds);
  } catch (error) {
    console.error(await page.evaluate(() => window.probe?.()));
    throw error;
  } finally { await page.close(); }
}

await new Promise(done => server.listen(0, "127.0.0.1", done));
let browser, reference;
try {
  browser = await chromium.launch({ args: process.platform === "darwin" ?
    ["--use-angle=metal", "--enable-gpu"] : ["--enable-unsafe-swiftshader"] });
  for (const index of roots.keys()) {
    const bounds = await trace(browser, index);
    reference ??= bounds;
    assert.deepEqual(bounds, reference, "Viewport path changed");
  }
} finally {
  await browser?.close();
  server.close();
}
