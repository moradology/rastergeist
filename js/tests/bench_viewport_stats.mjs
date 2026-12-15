// node js/tests/bench_viewport_stats.mjs
// Paired resident R32UI mosaic microbench. Same pool and scene coverage, full
// page per scene (optimistic baseline, no row splitting) vs one async grid.
// Times include fence latency in the sampled path, exclude CPU reduction.
import test from "node:test";
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { runInChrome, sandbox } from "./swiftshader.mjs";

async function bench(root) {
  const { NativeRenderer, createTexture } = await import(root + "host/gl_native.js");
  const { PagedFixture, V4, encodeV4, encodeR32ui } = await import(root + "tests/paged_harness.mjs");
  const { sampleSize, readGrid, summarizeGrid } = await import(root + "host/gl/viewport_stats.js");
  const gl = document.createElement("canvas").getContext("webgl2", { antialias: false });
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), { pagedNative: true });
  r.layer("src", "b0", false);
  const cols = 18, rows = 10, n = cols * rows, p = 256;
  const commands = [[V4.POOL, 8, n, 1 | 4 << 16, Math.ceil(n / 16)]];
  const scenes = [];
  for (let i = 0; i < n; i++) {
    const fixture = new PagedFixture({ group: i, pageLog2: 8, origin: [i % cols * p, -Math.floor(i / cols) * p],
      levels: [{ ifd: 0, dims: [p, p], tile: [p, p] }] });
    const scene = fixture.scene();
    scene.index = scene.levels[0].window = i;
    scenes.push(scene);
    commands.push([V4.WIN, i, i, 0, 0], [V4.MAP, i, 0, 0, i]);
  }
  r.manifest(encodeV4({ seq: 1, flags: 5, scenes, commands }));
  for (let i = 0; i < n; i++) {
    r.upload(Uint32Array.of(1, 0, 0, 0, 0, 0, p, p, p, 3, i), new Uint32Array(p * p).fill(encodeR32ui(i)));
  }
  const bounds = [0, -rows * p, cols * p, 0], [w, h] = sampleSize(cols * p, rows * p);
  const { signal } = new AbortController();
  let calls, pixels, readMs;
  for (const method of ["readPixels", "getBufferSubData"]) {
    const original = gl[method].bind(gl);
    gl[method] = (...args) => {
      if (method === "readPixels") { calls++; pixels += args[2] * args[3]; }
      const start = performance.now();
      original(...args);
      readMs += performance.now() - start;
    };
  }
  const rounds = 21;
  const times = [[], []], sync = [[], []], api = [[], []], result = [];
  for (let round = -1; round < rounds; round++) {
    for (const k of round % 2 ? [1, 0] : [0, 1]) {
      calls = pixels = readMs = 0;
      const start = performance.now();
      let pending;
      if (k) pending = readGrid(r, bounds, w, h, signal);
      else for (let i = 0; i < n; i++) {
        if (!r.readAnalytics([i, 0, 0, 0], 0, p, p)) throw Error("missing page");
      }
      const submitted = performance.now() - start;
      const grid = pending && await pending;
      const elapsed = performance.now() - start;
      if (round < 0) continue;
      times[k].push(elapsed);
      sync[k].push(submitted);
      api[k].push(readMs);
      result[k] = { calls, pixels };
      if (k) {
        const { sketch } = summarizeGrid(grid, w, h, { vmin: 0, vmax: n });
        // Equal-area scenes have full-data percentiles 3, 89.5, 176.
        if (sketch.valid !== w * h || sketch.min !== 0 || sketch.max !== n - 1 ||
            sketch.p2 !== 3 || sketch.p50 !== 89.5 || sketch.p98 !== 176) throw Error(JSON.stringify(sketch));
      }
    }
  }
  const median = a => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
  result.forEach((v, i) => Object.assign(v, { readApiMs: median(api[i]), submitMs: median(sync[i]), elapsedMs: median(times[i]) }));
  return { error: gl.getError(), scenes: n, rounds, full: result[0], sampled: result[1] };
}

test("paired SwiftShader readback, 180 resident pages", async t => {
  const box = await sandbox(t);
  if (!box) return t.skip("set CHROME_BIN");
  const page = join(box.dir, "bench.html");
  await writeFile(page, `<script type="module">
    try { console.log("RG_GRID " + JSON.stringify(await (${bench})("${new URL("../", import.meta.url)}"))); }
    catch (err) { console.log("RG_GRID " + JSON.stringify({error:String(err.stack ?? err)})); }
  </script>`);
  const result = await runInChrome(t, box.chrome, box.dir, page, "RG_GRID");
  t.diagnostic(JSON.stringify(result));
  assert.equal(result?.error, 0);
  assert.equal(result.full.pixels, 180 * 256 * 256);
  assert.equal(result.sampled.calls, 1);
  assert.equal(result.sampled.pixels, 256 * 142);
});
