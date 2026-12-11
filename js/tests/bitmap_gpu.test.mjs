import test from "node:test";
import assert from "node:assert/strict";
import {writeFile} from "node:fs/promises";
import {join} from "node:path";
import {sandbox, runInChrome} from "./swiftshader.mjs";

async function readback(poolUrl) {
  const {PagePool, UPLOAD_STATUS, poolGeometry} = await import(poolUrl);
  const gl = new OffscreenCanvas(64, 64).getContext("webgl2");
  let bytes = 0, mismatches = 0;
  const pool = new PagePool(gl, delta => { bytes += delta; });
  pool.create(poolGeometry([1, 4 | (1 << 16), 8, 2, 1]));
  pool.setScene(0, [{ifd: 0, dims: [64, 32], tile: [32, 32], window: 0}]);
  pool.windows[0] = {group: 0, ifd: 0, ox: 0, oy: 0};
  for (let i = 0; i < 8; i++) pool.map(0, i % 4, i >> 2, i, 0);
  const fb = gl.createFramebuffer();
  const check = async (tx, tile, side) => {
    const ctx = new OffscreenCanvas(side, side).getContext("2d");
    const pattern = ctx.createImageData(side, side);
    for (let i = 0; i < side * side; i++) pattern.data.set([i & 255, i >> 5, 87, 255], i * 4);
    ctx.putImageData(pattern, 0, 0);
    const bitmap = await createImageBitmap(ctx.canvas, {colorSpaceConversion: "none", premultiplyAlpha: "none"});
    gl.enable(0xdead); // The error belongs to the previous caller.
    const status = pool.uploadBitmap(0, tx, 0, tile, tile, bitmap, 0, 65536);
    bitmap.close();
    if (status !== UPLOAD_STATUS.WRITTEN) throw Error("bitmap upload failed: " + status);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fb);
    const pixel = new Uint8Array(4);
    for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) {
      const [sx, sy, layer] = pool.locate(0, tx * tile + x, y);
      gl.framebufferTextureLayer(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, pool.tex, 0, layer);
      gl.readPixels(sx, sy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      for (let c = 0; c < 4; c++) mismatches += Number(pixel[c] !== pattern.data[4 * (y * side + x) + c]);
    }
  };
  await check(0, 32, 48);
  const tex = pool._bitmapTex, fbo = pool._bitmapFbo;
  await check(1, 32, 48);
  const reused = tex === pool._bitmapTex && fbo === pool._bitmapFbo;
  pool.create(poolGeometry([1, 4 | (1 << 16), 8, 2, 1]));
  pool.setScene(0, [{ifd: 0, dims: [16, 16], tile: [16, 16], window: 0}]);
  pool.windows[0] = {group: 0, ifd: 0, ox: 0, oy: 0};
  pool.map(0, 0, 0, 0, 0);
  await check(0, 16, 16);
  const direct = !pool._bitmapTex && !pool._bitmapFbo;
  gl.deleteFramebuffer(fb);
  pool.dispose();
  return {mismatches, reused, direct, bytes, live: gl.isTexture(tex) || gl.isFramebuffer(fbo), error: gl.getError()};
}

test("SwiftShader reads exact single-page and padded bitmap texels and releases staging", async t => {
  const box = await sandbox(t);
  if (!box) return t.skip("Chromium unavailable");
  const page = join(box.dir, "bitmap.html");
  const url = new URL("../host/gl/page_pool.js", import.meta.url).href;
  await writeFile(page, `<script type="module">
    try { console.log("BITMAP", JSON.stringify(await (${readback})(${JSON.stringify(url)}))); }
    catch (error) { console.log("BITMAP", JSON.stringify({error:String(error.stack)})); }
  </script>`);
  assert.deepEqual(await runInChrome(t, box.chrome, box.dir, page, "BITMAP"),
    {mismatches: 0, reused: true, direct: true, bytes: 0, live: false, error: 0});
});
