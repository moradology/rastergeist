import test from "node:test";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { runInChrome, sandbox } from "./swiftshader.mjs";
import { MockWebGL2 } from "./maplibre_harness.mjs";
import { readGrid, sampleBins, sampleSize, summarizeGrid } from "../host/gl/viewport_stats.js";

test("binary sample bins match linear binning at ties, clipped tails and degenerate stretches", () => {
  const values = Float32Array.from({ length: 65536 }, (_, i) => (i % 1025 - 512) / 256).sort();
  for (const [vmin, vmax] of [[-1, 1], [-.3, .9], [0, 1e-40], [-1e30, 1e30], [1, 1], [1, -1], [0, Infinity], [NaN, 1]]) {
    const expected = Array(64).fill(0);
    for (const v of values) expected[Math.max(0, Math.min(63, Math.floor(64 * (v - vmin) / (vmax - vmin))))]++;
    assert.deepEqual(sampleBins(values, { vmin, vmax }), expected);
  }
  assert.deepEqual(sampleBins([], { vmin: 0, vmax: 1 }), Array(64).fill(0));
});

test("bounded grid and linear P2/P50/P98 exclude nodata and uncovered points", () => {
  assert.deepEqual(sampleSize(5600, 2200), [256, 101]);
  assert.deepEqual(sampleSize(1, 8192), [1, 256]);
  assert.deepEqual(sampleSize(4096, 2048, 8 * 64 ** 2), [64, 32]);
  assert.deepEqual(sampleSize(63, 64), [63, 64]);
  const values = Float32Array.from([...Array.from({ length: 101 }, (_, i) => 50 - i), Infinity, NaN]);
  const { sketch: s } = summarizeGrid(values, 103, 1, { vmin: -1, vmax: 1 });
  assert.deepEqual([s.valid, s.invalid, s.min, s.p2, s.p50, s.p98, s.max], [101, 1, -50, -48, 0, 48, 50]);
  assert.equal(s.bins.reduce((a, b) => a + b), 101);
  const empty = summarizeGrid(Float32Array.of(Infinity), 1, 1, {}).sketch;
  assert.equal(empty.valid, 0);
  assert.ok(Number.isNaN(empty.p50));
});

for (const failedCall of ["readPixels", "getBufferSubData"]) {
  test(`viewport sample rejects INVALID_OPERATION from ${failedCall} instead of returning zeros`, async () => {
    const gl = new MockWebGL2();
    let error = gl.NO_ERROR, reserved = 0;
    Object.assign(gl, {
      clearBufferfv() {}, bufferData() {}, readPixels() {}, getBufferSubData() {},
      fenceSync: () => ({}), deleteSync() {}, flush() {}, clientWaitSync: () => 0x911a,
      [failedCall]() { error = gl.INVALID_OPERATION; },
      getError() {
        const result = error;
        error = gl.NO_ERROR;
        return result;
      },
    });
    const renderer = {
      gl, drawsPaged: true, frame: {}, pagedScenes: [], dataPass() {},
      passContext: { beginFrame() {}, endFrame() {} },
      accountFixed(bytes) { reserved += bytes; },
    };
    await assert.rejects(readGrid(renderer, [0, 0, 1, 1], 1, 1, new AbortController().signal), /0x502/);
    assert.equal(reserved, 0);
  });
}

test("shipped worker skips full analytics, cancels before readback and samples once after done", async t => {
  const root = new URL("../../dist/", import.meta.url);
  if (!existsSync(new URL("host/worker.js", root))) return t.skip("run scripts/build-pages.sh");
  const box = await sandbox(t);
  if (!box) return t.skip("set CHROME_BIN");
  const page = join(box.dir, "stats.html");
  await writeFile(join(box.dir, "worker.mjs"), `
    const proto = WebGL2RenderingContext.prototype, read = proto.readPixels;
    proto.readPixels = function(x, y, w, h, ...args) {
      self.postMessage({ type: "read", w, h });
      return read.call(this, x, y, w, h, ...args);
    };
    import "${root}host/worker.js";
  `);
  await writeFile(page, `<canvas></canvas><script type="module">
    import { RastergeistClient } from "${root}rastergeist.js";
    const report = value => console.log("RG_STATS " + JSON.stringify(value));
    const reads = [], events = [], messages = [];
    const client = new RastergeistClient({ workerFactory() {
      const worker = new Worker("./worker.mjs", {type:"module"});
      worker.addEventListener("message", ({data}) => {
        messages.push(data.type);
        if (data.type === "read") reads.push([data.w, data.h]);
      });
      return worker;
    } });
    const timer = setTimeout(() => report({error:"timeout", messages, events, reads}), 20000);
    const once = type => new Promise(resolve => {
      const off = client.on(type, e => { off(); resolve(e); });
    });
    client.on("statsError", e => report({error:e.message}));
    client.on("error", e => report({error:e.message}));
    client.on("sketch", e => events.push(e.viewportId));
    try {
      await client.init(document.querySelector("canvas"));
      const tile = await (await fetch("${root}fixtures/seam_3857.tif")).blob();
      const opts = {mosaic:[URL.createObjectURL(tile), URL.createObjectURL(tile)], formula:"b0", env:{b0:0},
        bounds:[1000,1936,1064,2000], width:512, height:512, vmin:0, vmax:255, viewportStats:"sampled"};
      reads.length = 0;
      client.render(opts);
      const first = await once("done");
      client.cancelViewportStats();
      await new Promise(resolve => setTimeout(resolve, 225));
      const cancelled = reads.splice(0);
      client.render(opts);
      const done = await once("done");
      const before = reads.splice(0);
      const { sketch } = await once("sketch");
      const style = client.autoStretch();
      const styled = await once("sketch");
      const id = client.renderId, directEvents = events.slice(), directReads = reads.splice(0);
      client.render({...opts, overview:{maxBatchScenes:1}, forceReplay:true});
      await once("done");
      await once("sketch");
      const sampled = reads.splice(0);
      const ack = once("styled");
      client.autoStretch();
      const { bins, gets, uploads, rows } = await ack;
      const overview = { sampled, reads, bins, gets, uploads, rows, replays:messages.filter(m=>m==="replayStarted").length };
      report({cancelled, before, reads:directReads, events:directEvents, id, sketch, style, overview,
        bins:styled.sketch.bins, immediate:[first.sketch, done.sketch], histogram:done.histogram});
    } catch (err) { report({error:String(err.stack ?? err)}); }
    finally { clearTimeout(timer); client.dispose(); }
  </script>`);
  const out = await runInChrome(t, box.chrome, box.dir, page, "RG_STATS");
  assert.ok(out && !out.error, JSON.stringify(out));
  assert.deepEqual(out.immediate, [null, null]);
  assert.deepEqual(out.histogram, []);
  assert.deepEqual(out.cancelled, []);
  assert.deepEqual(out.before, []);
  assert.deepEqual(out.reads, [[256, 256]]);
  assert.deepEqual(out.events, [out.id, out.id]);
  const s = out.sketch;
  // seam_3857: 1+x+2y for 64² pixels except (31,31), each sampled 4×4 times.
  assert.deepEqual([s.valid, s.invalid, s.min, s.p2, s.p50, s.p98, s.max],
    [65520, 16, 1, 18, 96, 173, 190]);
  assert.deepEqual([out.style.vmin, out.style.vmax], [s.p2, s.p98]);
  assert.deepEqual(out.overview, { sampled: [[256, 256]], reads: [], bins: out.bins,
    gets: 0, uploads: 0, rows: 0, replays: 0 });
  assert.equal(out.bins.reduce((a, b) => a + b), s.valid);
});
