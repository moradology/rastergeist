import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { measureCoverage } from "./mosaic_coverage.mjs";
import { runInChrome, sandbox } from "./swiftshader.mjs";

async function render(base, measure, width, height) {
  const { NativeRenderer, GpuLedger, createTexture } = await import(base + "../host/gl_native.js");
  const { LazyStacCatalog, bboxTo3857 } = await import(base + "../stac/mosaic.js");
  const { mercator3857ToLonLat } = await import(base + "../geo/mercator.js");
  const { wideFixture } = await import(base + "stac_wide_fixture.mjs");
  const { utmForward } = await import(base + "utm_fixture.mjs");
  const { V4_FLAG_MOSAIC } = await import(base + "../host/gl/manifest_codec.js");
  const { PagedFixture, V4, encodeV4, takeSeq } = await import(base + "paged_harness.mjs");
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false });
  const caps = NativeRenderer.capabilities(gl, {}, new GpuLedger(), { pagedNative: true });
  if (!caps.pagedNative) throw Error(caps.pagedReason);
  const data = new Uint8Array(width * height * 4);

  // Sample a synthetic opaque UTM page on a mesh clipped to the STAC footprint.
  // Positions are local Mercator offsets, texture coordinates are UTM metres
  // relative to a padded square enclosing the footprint, in source texels.
  function mesh({ bounds3857: [left, bottom, right, top], epsg }, index) {
    const size = 16, cells = 4;
    const fixture = new PagedFixture({ group: index, origin: [left, top], cells,
      levels: [{ ifd: 0, dims: [size, size], tile: [size, size], value: () => 255 }] });
    const scene = fixture.scene();
    scene.index = scene.levels[0].window = index;
    scene.bounds = [0, bottom - top, right - left, 0];
    const project = (x, y) => utmForward(...mercator3857ToLonLat(x, y), epsg - 32600);
    const [e, n] = project((left + right) / 2, (bottom + top) / 2);
    const scale = (size - 2) / Math.hypot(right - left, top - bottom);
    const v = scene.vertices;
    for (let i = 0; i < v.length; i += 6) {
      const dx = v[i + 4] / size * (right - left), dy = v[i + 5] / size * (bottom - top);
      const [x, y] = project(left + dx, top + dy);
      v.set([dx, dy, dx - Math.fround(dx), dy - Math.fround(dy),
        size / 2 + (x - e) * scale, size / 2 + (n - y) * scale], i);
    }
    return { scene, strip: fixture.strip(0, 0, 0) };
  }

  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), caps, undefined, { pagedNative: true });
  r.layer("coverage", "b0", false);
  r.style(0, 255, false, new Uint8Array(1024).fill(255));

  function shoot(count, omit = false) {
    const start = performance.now();
    // Longitude is linear in Mercator. The seam starts exactly at width/2.
    const { items, bbox, options } = wideFixture(count, { seamWidthDegrees: 24 * 3 / width });
    if (items.length !== count) throw Error("Wrong fixture count");
    const catalog = new LazyStacCatalog();
    catalog.addItems(omit ? items.filter(item => !/^z13-\d+-0$/.test(item.id)) : items);
    const bounds = bboxTo3857(bbox);
    const plan = catalog.buildVisibleMosaic(bounds, options);
    const pages = plan.scenes.map(mesh), layers = pages.length;
    const commands = [[V4.POOL, 4, layers, 1 | 1 << 16, Math.ceil(layers / 2)]];
    pages.forEach((_, i) => commands.push([V4.WIN, i, i, 0, 0]));
    pages.forEach((_, i) => commands.push([V4.MAP, i, 0, 0, i]));
    r.manifest(encodeV4({ seq: takeSeq(), flags: V4_FLAG_MOSAIC | V4.FLAG_ROW_STREAMING, commands,
      scenes: pages.map(p => p.scene) }));
    for (const page of pages) r.upload(...page.strip);
    r.draw(bounds, width, height, false, true);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, data);
    const error = gl.getError();
    if (error || gl.isContextLost()) throw Error("WebGL readback failed " + error);
    const stats = measure({ data, width, height });
    // Check the exact mask too, including cracks with the right area in the wrong place.
    const background = [11, 15, 23, 255], painted = [255, 255, 255, 255];
    for (let i = 0; i < data.length; i += 4) {
      const x = (i / 4) % width;
      const missing = omit && x >= width / 2 && x < width / 2 + 3;
      const expected = missing ? background : painted;
      if (expected.some((v, c) => data[i + c] !== v)) {
        throw Error(`Unexpected RGBA at ${x},${Math.floor(i / 4 / width)}: ${data.slice(i, i + 4)}`);
      }
    }
    return { layers, ...stats, ms: performance.now() - start };
  }
  const result = { complete: [64, 170, 256, 1000, 1024].map(count => shoot(count)), missing: shoot(64, true) };
  r.dispose();
  return result;
}

test("coverage runs stop at painted pixels and row boundaries", () => {
  const rows = ["#..##", "##..#", "...#."];
  const data = Uint8Array.from([...rows.join("")].flatMap(c => c === "#" ? [11, 15, 23, 255] : [255, 255, 255, 255]));
  assert.deepEqual(measureCoverage({ data, width: 5, height: 3 }),
    { uncovered: 7, gap: 7 / 15, maxRowRun: 2, maxColumnRun: 2 });
});

test("SwiftShader wide UTM mosaics cover every pixel and expose a three-pixel seam", { timeout: 90000 }, async t => {
  const box = await sandbox(t);
  if (!box) return t.skip("Set CHROME_BIN to run the WebGL2 coverage oracle");
  const width = 512, height = 320;
  const page = join(box.dir, "coverage.html");
  const base = new URL("./", import.meta.url).href;
  await writeFile(page, `<script type="module">
    try {
      const result = await (${render})(${JSON.stringify(base)}, ${measureCoverage}, ${width}, ${height});
      console.log("RG_COVERAGE " + JSON.stringify(result));
    } catch (err) {
      console.log("RG_COVERAGE " + JSON.stringify({ error: String(err.stack ?? err) }));
    }
  </script>`);
  const result = await runInChrome(t, box.chrome, box.dir, page, "RG_COVERAGE");
  assert.ok(result, "Chrome exited before reporting coverage");
  assert.ok(!result.error, result.error);
  function check({ ms, ...stats }, layers, run) {
    t.diagnostic(`${layers} scenes: ${100 * (1 - stats.gap)}% covered, ${stats.uncovered}/${width * height} uncovered, ` +
      `max runs ${stats.maxRowRun}px horizontal, ${stats.maxColumnRun}px vertical in ${ms.toFixed(2)} ms`);
    assert.deepEqual(stats, { layers, uncovered: run * height, gap: run / width,
      maxRowRun: run, maxColumnRun: run ? height : 0 });
  }
  result.complete.forEach((stats, i) => check(stats, [64, 170, 256, 1000, 1024][i], 0));
  check(result.missing, 56, 3);
});
