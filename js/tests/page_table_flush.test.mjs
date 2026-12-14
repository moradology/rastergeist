import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { PagePool } from "../host/gl/page_pool.js";
import { gpu } from "./gl_mock.mjs";
import { sandbox, runInChrome } from "./swiftshader.mjs";

// Run the same trace on the mock and the driver. Read the entire table after
// each flush so stale texels, wrong strides and writes to neighbours all fail.
function trace(PagePool, gl, read) {
  const pool = new PagePool(gl, () => {});
  pool.create({ sideLog2: 6, colsLog2: 1, rows: 2, pageLog2: 4, atlasLog2: 0, layers: 1 });
  const upload = gl.texSubImage2D.bind(gl);
  let calls = 0;
  gl.texSubImage2D = (...args) => { calls++; upload(...args); };
  const results = {};
  function check(name) {
    const before = pool.stats.ptFlushBytes;
    calls = 0;
    const bytes = pool.flush();
    results[name] = [pool.stats.ptFlushBytes - before, calls];
    if (bytes !== results[name][0] || pool.flush() || calls !== results[name][1]) throw Error(name);
    const actual = read(pool.table);
    const mismatch = pool.mirror.findIndex((word, i) => word !== actual[i]);
    if (mismatch !== -1) throw Error(name + " mismatch at " + mismatch);
  }
  pool.write(3, 71, 129, 0x1ffffff);
  check("single");
  pool.write(3, 71, 129, 0x1ffffff);
  check("unchanged");
  for (let y = 7; y < 23; y++) pool.write(3, 31, y, 0x1000000 + y);
  check("column");
  for (let y = 4; y < 8; y++) for (let x = 30; x < 34; x++) pool.write(1, x, y, 0x1800000 + x + y);
  check("middle");
  for (let y = -2; y < 2; y++) for (let x = -1; x <= 1; x++) pool.write(3, x, y, 0x1100000 + x + 3*y);
  check("bothAxes");
  pool.write(3, 63, 63, 0);
  pool.write(3, 64, 63, 0);
  check("seam");
  pool.clearWindow(3);
  pool.write(3, 1, 1, 0x1800012);
  check("clearAndRemap");
  pool.release();
  return results;
}

const expected = {
  single: [4, 1], unchanged: [0, 0], column: [64, 1], middle: [64, 1],
  bothAxes: [48, 4], seam: [8, 2], clearAndRemap: [16384, 1],
};

test("sparse page table bytes and upload counts", t => {
  const result = trace(PagePool, gpu().gl, table => table.image);
  t.diagnostic(JSON.stringify(result));
  assert.deepEqual(result, expected);
});

test("SwiftShader reads back exact R32UI rectangles across both seams", async t => {
  const env = await sandbox(t);
  if (!env) return t.skip("Chrome unavailable");
  const page = join(env.dir, "flush.html");
  await writeFile(page, `<script type="module">
    try {
      const { PagePool } = await import("${new URL("../host/gl/page_pool.js", import.meta.url)}");
      const gl = document.createElement("canvas").getContext("webgl2");
      gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
      const result = (${trace})(PagePool, gl, table => {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, table, 0);
        const data = new Uint32Array(128 * 128);
        gl.readPixels(0, 0, 128, 128, gl.RED_INTEGER, gl.UNSIGNED_INT, data);
        if (gl.getError()) throw Error("R32UI readback failed");
        return data;
      });
      console.log("FLUSH " + JSON.stringify(result));
    } catch (e) { console.log("FLUSH " + JSON.stringify({ error: String(e) })); }
  </script>`);
  const result = await runInChrome(t, env.chrome, env.dir, page, "FLUSH");
  t.diagnostic(JSON.stringify(result));
  assert.deepEqual(result, expected);
});

test("mixed writes and clears match an independent table at every supported window size", () => {
  const pool = new PagePool(gpu().gl, () => {});
  let seed = 94;
  const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) >>> 8;
  for (let sideLog2 = 0; sideLog2 <= 6; sideLog2++) {
    const side = 2 ** sideLog2, width = 4 * side;
    pool.create({ sideLog2, colsLog2: 2, rows: 2, pageLog2: 4, atlasLog2: 0, layers: 1 });
    const reference = new Uint32Array(width * side * 2);
    for (let frame = 0; frame < 64; frame++) {
      for (let j = 0; j < 80; j++) {
        const win = next() % 8, left = (win % 4) * side, top = Math.floor(win / 4) * side;
        if (next() % 41 === 0) {
          pool.clearWindow(win);
          for (let y = top; y < top + side; y++) reference.fill(0, y * width + left, y * width + left + side);
        } else {
          const x = next() % (side * 5) - side, y = next() % (side * 5) - side;
          const value = next() % 5 ? 0x1000000 + next() : 0;
          pool.write(win, x, y, value);
          reference[(top + (y + side) % side) * width + left + (x + side) % side] = value;
        }
      }
      pool.flush();
      assert.deepEqual(pool.table.image, reference, "side " + side + ", frame " + frame);
    }
    pool.write(0, 0, 0, 1); // Recreating the pool must discard pending bounds.
  }
  pool.release();
});

test("ragged updates exceeding 8 rectangles coalesce into a single dirty-row-band upload", () => {
  const { gl } = gpu();
  const pool = new PagePool(gl, () => {});
  pool.create({ sideLog2: 6, colsLog2: 1, rows: 2, pageLog2: 4, atlasLog2: 0, layers: 1 });
  const upload = gl.texSubImage2D.bind(gl);
  let calls = 0;
  gl.texSubImage2D = (...args) => { calls++; upload(...args); };

  // 8 scattered diagonal entries stay below the cap (8 individual 4-byte uploads).
  for (let i = 0; i < 8; i++) pool.write(3, i * 2, i * 2, 0x1100000 + i);
  assert.equal(pool.flush(), 32);
  assert.equal(calls, 8);
  assert.deepEqual(pool.table.image, pool.mirror);

  // 20 scattered diagonal entries across rows 10..48 coalesce to 1 row-band upload.
  calls = 0;
  for (let i = 0; i < 20; i++) pool.write(3, i * 2, 10 + i * 2, 0x1200000 + i);
  assert.equal(pool.flush(), 64 * 39 * 4);
  assert.equal(calls, 1);
  assert.equal(pool.flush(), 0);
  assert.deepEqual(pool.table.image, pool.mirror);

  pool.release();
});
