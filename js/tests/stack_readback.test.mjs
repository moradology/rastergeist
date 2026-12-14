// Stack analytics readback (issue #93): PagePool.readRect reads the R32UI pool with the
// single-component RED_INTEGER pair when the driver offers it for the attachment (straight
// into the caller's band, PACK_ROW_LENGTH = band width) and falls back to the mandatory
// RGBA_INTEGER pair through one reusable scratch page. Both paths must return the same
// words bit for bit, leave PIXEL_PACK_BUFFER / PACK_* / READ_FRAMEBUFFER as they found them,
// and release the scratch page with the pool or on context loss.
//
//  * Mock: MockWebGL2 answers IMPLEMENTATION_COLOR_READ_FORMAT with either pair, refuses a
//    RED_INTEGER read it did not offer, and records every integer readback.
//  * SwiftShader: the same reads on a real WebGL2 context, against a CPU reference.
// Run: node --test js/tests/stack_readback.test.mjs
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import test, { describe } from "node:test";
import { NativeRenderer, createTexture } from "../host/gl_native.js";
import { V4_FLAG_STACK } from "../host/gl/manifest_codec.js";
import { withPackState } from "../host/gl/gl_scope.js";
import { GL, MockWebGL2 } from "./maplibre_harness.mjs";
import { PagedFixture, encodeR32ui, mosaicStack } from "./paged_harness.mjs";

/** Turn a mosaic manifest into a Min stack manifest (8-byte stack header after the commands). */
export function asStack(manifest) {
  const at = 32 + 20 * new DataView(manifest.buffer, manifest.byteOffset).getUint32(12, true);
  const out = new Uint8Array(manifest.length + 8);
  out.set(manifest.subarray(0, at));
  out.set(manifest.subarray(at), at + 8);
  const dv = new DataView(out.buffer);
  dv.setUint32(8, dv.getUint32(8, true) | V4_FLAG_STACK, true);
  dv.setUint32(at, 1, true);
  dv.setFloat32(at + 4, 0, true);
  return out;
}

/** mosaicStack's texel value, as the R32UI word the pool must hold. */
const stackWord = (count, index, x, y) => encodeR32ui(x && (x + y) % count >= index ? index + 1 : null);

function stackRenderer(count, readFormat) {
  const gl = new MockWebGL2({ readFormat }), first = gl.nextId;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), { pagedNative: true });
  r.layer("src", "b0", false);
  const stack = mosaicStack(count);
  r.manifest(asStack(stack.manifest));
  for (const strip of stack.strips) r.upload(...strip);
  assert.ok(r.paged && r.pagedScenes.length === count);
  return { gl, r, first };
}

// The CPU reference: the fixture's words for band rows [first, first + rows) of every scene, in manifest order.
function expectedStack(r, count, x, y, first, width, rows) {
  const n = width * rows, out = new Uint32Array(n * count);
  r.pagedScenes.forEach((scene, t) => {
    for (let j = 0; j < rows; j++) for (let i = 0; i < width; i++) {
      out[t * n + j * width + i] = stackWord(count, scene.group, x + i, y + first + j);
    }
  });
  return out;
}

const fixture = () => new PagedFixture({
  levels: [{ ifd: 0, dims: [64, 64], tile: [32, 32], value: (x, y) => (x === 21 && y === 37 ? null : 1 + x + 64 * y) }],
  pageLog2: 4, atlasLog2: 1, origin: [1000, 2000], res: 10,
});

function singleRenderer(readFormat) {
  const gl = new MockWebGL2({ readFormat }), first = gl.nextId;
  const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), { pagedNative: true });
  r.layer("src", "b0", false);
  const f = fixture();
  r.manifest(f.manifest());
  for (const [tx, ty] of f.tiles(0)) r.upload(...f.strip(0, tx, ty));
  return { gl, r, f, first };
}

describe("stack readback (mock WebGL2)", () => {
  for (const [name, format, comps] of [["RED_INTEGER fast path", GL.RED_INTEGER, 1], ["RGBA_INTEGER fallback", GL.RGBA_INTEGER, 4]]) {
    test(`${name}: bit-exact stack words, ${comps} word(s) per texel read back, one readPixels per scene page`, () => {
      const count = 8, { gl, r, first } = stackRenderer(count, format);
      try {
        const cpu = r.cpuBytes;
        const words = r.readAnalytics([0, 0, 0, 0], 3, 32, 20);
        assert.deepEqual(words, expectedStack(r, count, 0, 0, 3, 32, 20));
        assert.equal(r.pool.readFormat, format, "the probe asked the R32UI attachment once and cached its answer");
        assert.equal(gl.readbacks.length, count, "one readPixels per scene (one page each)");
        assert.ok(gl.readbacks.every((b) => b.format === format && b.w === 32 && b.h === 20));
        assert.equal(gl.readbacks.reduce((s, b) => s + b.bytes, 0), count * 32 * 20 * 4 * comps);
        if (comps === 1) {
          assert.deepEqual(gl.readbacks.map((b) => b.offset), Array.from({ length: count }, (_, t) => t * 640),
            "each scene lands in its own slice of the output: no per-scene array, no copy");
          assert.equal(r.pool.readScratch, null, "the fast path holds no scratch");
          assert.equal(r.cpuBytes, cpu);
        } else {
          assert.equal(r.pool.readScratch.length, 4 * 32 * 20, "one scratch rectangle, sized to the largest read");
          assert.equal(r.cpuBytes, cpu + 4 * 32 * 20 * 4, "the scratch page is counted while held");
        }
        assert.deepEqual(gl.violations, []);
      } finally {
        r.dispose();
        assert.deepEqual(gl.live(first), {});
      }
    });
  }

  test("RED and RGBA paths agree bit for bit on multi-page, unaligned rectangles and leave the rest of `out` alone", () => {
    const red = singleRenderer(GL.RED_INTEGER), rgba = singleRenderer(GL.RGBA_INTEGER);
    try {
      for (const [x, y, w, h] of [[0, 0, 64, 64], [5, 3, 40, 30], [15, 15, 2, 2], [17, 31, 1, 33], [0, 63, 64, 1]]) {
        const ref = new Uint32Array(w * h);
        for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
          const v = x + i === 21 && y + j === 37 ? null : 1 + x + i + 64 * (y + j);
          ref[j * w + i] = encodeR32ui(v);
        }
        for (const { r, gl } of [red, rgba]) {
          gl.readbacks.length = 0;
          const out = new Uint32Array(w * h + 10).fill(0xdeadbeef);
          assert.equal(r.pool.readRect(0, 0, x, y, w, h, out, 7), out);
          assert.deepEqual(out.subarray(7, 7 + w * h), ref, `${[x, y, w, h]}`);
          assert.ok(out.subarray(0, 7).every((v) => v === 0xdeadbeef) && out.subarray(7 + w * h).every((v) => v === 0xdeadbeef),
            "words outside [offset, offset + width * height) are untouched");
          const pages = (Math.floor((x + w - 1) / 16) - Math.floor(x / 16) + 1) * (Math.floor((y + h - 1) / 16) - Math.floor(y / 16) + 1);
          assert.equal(gl.readbacks.length, pages, "one readPixels per page rectangle");
          assert.deepEqual(r.pool.readRect(0, 0, x, y, w, h), ref, "and into a fresh array");
        }
      }
      assert.throws(() => red.r.pool.readRect(0, 0, 0, 0, 4, 4, new Uint32Array(15)), RangeError);
      assert.equal(red.r.pool.read(0, 5, 3), encodeR32ui(1 + 5 + 64 * 3), "single-texel inspection uses the same pair");
      assert.equal(rgba.r.pool.read(0, 5, 3), encodeR32ui(1 + 5 + 64 * 3));
      assert.deepEqual([red.gl.readbacks.at(-1).format, rgba.gl.readbacks.at(-1).format], [GL.RED_INTEGER, GL.RGBA_INTEGER]);
      assert.deepEqual([...red.gl.violations, ...rgba.gl.violations], []);
    } finally {
      for (const { r, gl, first } of [red, rgba]) {
        r.dispose();
        assert.deepEqual(gl.live(first), {});
      }
    }
  });

  test("the RGBA scratch page is reused across reads and scenes, and never grows past one page", () => {
    const { gl, r, first } = singleRenderer(GL.RGBA_INTEGER);
    try {
      r.pool.readRect(0, 0, 0, 0, 4, 4);
      const small = r.pool.readScratch;
      assert.equal(small.length, 4 * 16);
      r.pool.readRect(0, 0, 0, 0, 2, 2);
      assert.equal(r.pool.readScratch, small, "a smaller read reuses it");
      r.pool.readRect(0, 0, 0, 0, 64, 64);
      const page = r.pool.readScratch;
      assert.equal(page.length, 4 * 16 * 16, "grown once, to one page");
      for (let k = 0; k < 5; k++) r.pool.readRect(0, 0, 3, 5, 50, 40);
      assert.equal(r.pool.readScratch, page, "then reused by every later read");
      assert.deepEqual(gl.violations, []);
    } finally {
      r.dispose();
      assert.deepEqual(gl.live(first), {});
    }
  });

  test("pack state, PIXEL_PACK_BUFFER and READ_FRAMEBUFFER are restored exactly on both paths and on a throw", () => {
    for (const format of [GL.RED_INTEGER, GL.RGBA_INTEGER]) {
      const { gl, r, first } = singleRenderer(format);
      try {
        // Foreign state a host (MapLibre) may leave behind.
        const pbo = gl.createBuffer(), fbo = gl.createFramebuffer();
        gl.bindBuffer(GL.PIXEL_PACK_BUFFER, pbo);
        gl.bindFramebuffer(GL.READ_FRAMEBUFFER, fbo);
        gl.pixelStorei(GL.PACK_ALIGNMENT, 1);
        gl.pixelStorei(GL.PACK_ROW_LENGTH, 7);
        gl.pixelStorei(GL.PACK_SKIP_PIXELS, 2);
        gl.pixelStorei(GL.PACK_SKIP_ROWS, 3);
        const snapshot = () => [gl.getParameter(GL.PIXEL_PACK_BUFFER_BINDING), gl.getParameter(GL.READ_FRAMEBUFFER_BINDING),
          ...["PACK_ALIGNMENT", "PACK_ROW_LENGTH", "PACK_SKIP_PIXELS", "PACK_SKIP_ROWS"].map((k) => gl.getParameter(GL[k]))];
        const before = snapshot();
        assert.deepEqual(before.slice(2), [1, 7, 2, 3]);
        r.pool.readRect(0, 0, 5, 3, 40, 30);
        assert.deepEqual(snapshot(), before);
        assert.equal(r.pool.read(0, 1, 1), encodeR32ui(1 + 1 + 64));
        assert.deepEqual(snapshot(), before);
        // Leave the first page mapped and unmap the second so the throw occurs inside
        // withPackState after a partial read, exercising pack-state restoration mid-read.
        const secondSlot = r.pool.pages.get("0/0/1/0");
        assert.notEqual(secondSlot, undefined);
        r.pool.slots[secondSlot] = null;
        r.pool.pages.delete("0/0/1/0");
        const beforeReads = gl.readbacks.length;
        assert.throws(() => r.pool.readRect(0, 0, 0, 0, 20, 4), /unmapped page/);
        assert.equal(gl.readbacks.length, beforeReads + 1, "first page was read inside withPackState before throwing");
        assert.deepEqual(snapshot(), before);
        assert.deepEqual(gl.violations, [], "no read with a pack buffer bound, skips set or a RED read the driver refused");
        gl.bindBuffer(GL.PIXEL_PACK_BUFFER, null);
        gl.bindFramebuffer(GL.READ_FRAMEBUFFER, null);
        gl.deleteBuffer(pbo);
        gl.deleteFramebuffer(fbo);
      } finally {
        r.dispose();
        assert.deepEqual(gl.live(first), {});
      }
    }
  });

  test("foreign PACK_ALIGNMENT = 8 with odd width (3x2) does not corrupt rows and restores alignment", () => {
    for (const format of [GL.RED_INTEGER, GL.RGBA_INTEGER]) {
      const { gl, r, first } = singleRenderer(format);
      try {
        gl.pixelStorei(GL.PACK_ALIGNMENT, 8);
        const ref = new Uint32Array(3 * 2);
        for (let j = 0; j < 2; j++) for (let i = 0; i < 3; i++) {
          ref[j * 3 + i] = encodeR32ui(1 + (1 + i) + 64 * (2 + j));
        }
        assert.deepEqual(r.pool.readRect(0, 0, 1, 2, 3, 2), ref);
        assert.equal(gl.getParameter(GL.PACK_ALIGNMENT), 8);
        assert.equal(r.pool.read(0, 1, 2), encodeR32ui(1 + 1 + 64 * 2));
        assert.equal(gl.getParameter(GL.PACK_ALIGNMENT), 8);
        assert.deepEqual(gl.violations, []);
      } finally {
        r.dispose();
        assert.deepEqual(gl.live(first), {});
      }
    }
  });

  test("a probe the driver cannot answer is not cached; release() forgets the probe and frees the scratch", () => {
    const { gl, r, first } = singleRenderer(GL.RED_INTEGER);
    try {
      const get = gl.getParameter.bind(gl);
      let refuse = 1;
      gl.getParameter = (p) => (p === GL.IMPLEMENTATION_COLOR_READ_FORMAT && refuse-- > 0 ? null : get(p));
      const ref = r.pool.readRect(0, 0, 0, 0, 8, 8);
      assert.equal(gl.readbacks.at(-1).format, GL.RGBA_INTEGER, "unanswered probe: the mandatory pair");
      assert.equal(r.pool.readFormat, 0, "and nothing cached");
      assert.deepEqual(r.pool.readRect(0, 0, 0, 0, 8, 8), ref);
      assert.equal(gl.readbacks.at(-1).format, GL.RED_INTEGER, "the next read probes again");
      assert.equal(r.pool.readFormat, GL.RED_INTEGER);
      const cpu = r.cpuBytes, held = r.pool.readScratch.byteLength;
      r.pool.release();
      assert.equal(r.pool.readFormat, 0);
      assert.equal(r.pool.readScratch, null);
      assert.equal(r.cpuBytes, cpu - held, "the scratch bytes leave the CPU count");
      assert.deepEqual(gl.violations, []);
    } finally {
      r.dispose();
      assert.deepEqual(gl.live(first), {});
    }
  });

  test("context loss: readRect returns null, frees the scratch page, and dispose leaves no CPU bytes", () => {
    const count = 4, { gl, r } = stackRenderer(count, GL.RGBA_INTEGER);
    const base = r.cpuBytes;
    r.readAnalytics([0, 0, 0, 0], 0, 32, 32);
    assert.equal(r.cpuBytes, base + 4 * 32 * 32 * 4);
    gl.loseContext();
    assert.equal(r.readAnalytics([0, 0, 0, 0], 0, 32, 32), null);
    assert.equal(r.pool.readScratch, null, "the scratch page does not outlive the context");
    assert.equal(r.cpuBytes, base);
    assert.equal(r.pool.read(0, 1, 1, r.pagedScenes[0].group), null);
    r.dispose();
    assert.equal(r.cpuBytes, 0);
  });

  test("a context lost between page reads yields null, never a band with zeros; empty bands read nothing", () => {
    for (const format of [GL.RED_INTEGER, GL.RGBA_INTEGER]) {
      const { gl, r } = singleRenderer(format);
      assert.equal(r.pool.readRect(0, 0, 0, 0, 0, 8).length, 0);
      assert.equal(gl.readbacks.length, 0);
      const readPixels = gl.readPixels.bind(gl);
      gl.readPixels = (...a) => { readPixels(...a); gl.loseContext(); };
      assert.equal(r.pool.readRect(0, 0, 0, 0, 64, 64), null, "four pages requested, the context died after the first");
      assert.equal(r.pool.readScratch, null);
      r.dispose();
      assert.equal(r.cpuBytes, 0);
    }
  });

  test("mid-read context loss in single-texel read() returns null instead of 0", () => {
    for (const format of [GL.RED_INTEGER, GL.RGBA_INTEGER]) {
      const { gl, r } = singleRenderer(format);
      gl.readPixels = () => { gl.loseContext(); };
      assert.equal(r.pool.read(0, 1, 1), null);
      r.dispose();
      assert.equal(r.cpuBytes, 0);
    }
  });

  test("withPackState touches only the keys it is given and restores them in reverse", () => {
    const gl = new MockWebGL2();
    gl.pixelStorei(GL.PACK_ROW_LENGTH, 9);
    const calls = gl.calls.length;
    assert.equal(withPackState(gl, { rowLength: 9 }, () => 42), 42);
    assert.equal(gl.calls.slice(calls).filter((c) => c[0] === "pixelStorei").length, 0, "an equal value is not re-set");
    assert.throws(() => withPackState(gl, { rowLength: 3, skipRows: 0, packBuffer: null }, () => {
      assert.equal(gl.getParameter(GL.PACK_ROW_LENGTH), 3);
      throw Error("boom");
    }), /boom/);
    assert.equal(gl.getParameter(GL.PACK_ROW_LENGTH), 9);
    assert.equal(gl.getParameter(GL.PACK_ALIGNMENT), 4, "untouched");
    // A setup exception restores any already-mutated pack parameters.
    const pbo = gl.createBuffer();
    gl.bindBuffer(GL.PIXEL_PACK_BUFFER, pbo);
    const bindBuffer = gl.bindBuffer.bind(gl);
    gl.bindBuffer = () => { throw Error("bind failed"); };
    assert.throws(() => withPackState(gl, { alignment: 1, rowLength: 3, packBuffer: null }, () => {}), /bind failed/);
    gl.bindBuffer = bindBuffer;
    assert.equal(gl.getParameter(GL.PACK_ALIGNMENT), 4);
    assert.equal(gl.getParameter(GL.PACK_ROW_LENGTH), 9);
    assert.equal(gl.getParameter(GL.PIXEL_PACK_BUFFER_BINDING), pbo);
    gl.bindBuffer(GL.PIXEL_PACK_BUFFER, null);
    gl.deleteBuffer(pbo);
  });
});

// ---- SwiftShader: the same reads on a real WebGL2 context --------------------------------------

async function swiftshaderReadback(nativeUrl, harnessUrl, testUrl) {
  const { NativeRenderer, createTexture } = await import(nativeUrl);
  const { mosaicStack, encodeR32ui, PagedFixture } = await import(harnessUrl);
  const { asStack } = await import(testUrl);
  const canvas = Object.assign(document.createElement("canvas"), { width: 4, height: 4 });
  const gl = canvas.getContext("webgl2", { antialias: false, depth: false, stencil: false });
  const out = { probe: null, stack: {}, single: {}, state: {}, lost: {} };
  const make = () => {
    const r = new NativeRenderer(gl, (...args) => createTexture(gl, ...args), { pagedNative: true });
    r.layer("src", "b0", false);
    return r;
  };
  const diff = (a, b) => { let n = a.length === b.length ? 0 : Infinity; for (let i = 0; i < a.length; i++) n += a[i] !== b[i]; return n; };

  // 1. Stack of 8 scenes: the driver's pair against the forced fallback against the CPU words.
  const count = 8, stack = mosaicStack(count), r = make();
  r.manifest(asStack(stack.manifest));
  for (const strip of stack.strips) r.upload(...strip);
  const ref = new Uint32Array(count * 32 * 32);
  r.pagedScenes.forEach((scene, t) => {
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
      ref[t * 1024 + y * 32 + x] = encodeR32ui(x && (x + y) % count >= scene.group ? scene.group + 1 : null);
    }
  });
  const native = r.readAnalytics([0, 0, 0, 0], 0, 32, 32);
  out.probe = { format: r.pool.readFormat, red: r.pool.readFormat === gl.RED_INTEGER,
    impl: [gl.RED_INTEGER, gl.RGBA_INTEGER].indexOf(r.pool.readFormat) };
  out.stack.nativeDiffs = diff(native, ref);
  out.stack.nativeScratch = r.pool.readScratch?.length ?? 0;
  r.pool.readFormat = gl.RGBA_INTEGER;
  const fallback = r.readAnalytics([0, 0, 0, 0], 0, 32, 32);
  out.stack.fallbackDiffs = diff(fallback, ref);
  out.stack.fallbackScratch = r.pool.readScratch?.length ?? 0;
  r.pool.readFormat = gl.RED_INTEGER;
  // Force RED only where the probe offered it: an unoffered pair is INVALID_OPERATION.
  if (out.probe.red) out.stack.redDiffs = diff(r.readAnalytics([0, 0, 0, 0], 0, 32, 32), ref);
  out.stack.error = gl.getError();
  r.dispose();

  // 2. Multi-page unaligned rectangles of one scene, both pairs, into an offset in a larger band.
  const f = new PagedFixture({ levels: [{ ifd: 0, dims: [64, 64], tile: [32, 32], value: (x, y) => 1 + x + 64 * y }],
    pageLog2: 4, atlasLog2: 1, origin: [1000, 2000], res: 10 });
  const s = make();
  s.manifest(f.manifest());
  for (const [tx, ty] of f.tiles(0)) s.upload(...f.strip(0, tx, ty));
  out.single.diffs = 0;
  out.single.sentinels = 0;
  for (const format of out.probe.red ? [gl.RED_INTEGER, gl.RGBA_INTEGER] : [gl.RGBA_INTEGER]) {
    s.pool.readFormat = format;
    for (const [x, y, w, h] of [[0, 0, 64, 64], [5, 3, 40, 30], [15, 15, 2, 2], [17, 31, 1, 33]]) {
      const band = new Uint32Array(w * h + 6).fill(0xdeadbeef);
      s.pool.readRect(0, 0, x, y, w, h, band, 3);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) out.single.diffs += band[3 + j * w + i] !== encodeR32ui(1 + x + i + 64 * (y + j));
      for (const k of [0, 1, 2, w * h + 3, w * h + 4, w * h + 5]) out.single.sentinels += band[k] !== 0xdeadbeef;
    }
  }

  // 3. GL state hygiene with foreign pack state, a foreign pack buffer and a foreign read framebuffer.
  const pbo = gl.createBuffer(), fbo = gl.createFramebuffer();
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
  gl.bufferData(gl.PIXEL_PACK_BUFFER, 64, gl.STREAM_READ);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fbo);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ROW_LENGTH, 7);
  gl.pixelStorei(gl.PACK_SKIP_PIXELS, 2);
  gl.pixelStorei(gl.PACK_SKIP_ROWS, 3);
  const snap = () => [gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING) === pbo, gl.getParameter(gl.READ_FRAMEBUFFER_BINDING) === fbo,
    gl.getParameter(gl.PACK_ALIGNMENT), gl.getParameter(gl.PACK_ROW_LENGTH), gl.getParameter(gl.PACK_SKIP_PIXELS), gl.getParameter(gl.PACK_SKIP_ROWS)];
  out.state.before = snap();
  s.pool.readFormat = 0;
  const words = s.pool.readRect(0, 0, 5, 3, 40, 30);
  out.state.diffs = 0;
  for (let j = 0; j < 30; j++) for (let i = 0; i < 40; i++) out.state.diffs += words[j * 40 + i] !== encodeR32ui(1 + 5 + i + 64 * (3 + j));
  out.state.inspect = s.pool.read(0, 5, 3) === encodeR32ui(1 + 5 + 64 * 3);
  out.state.after = snap();
  out.state.error = gl.getError();
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
  gl.deleteBuffer(pbo);
  gl.deleteFramebuffer(fbo);
  for (const k of ["PACK_ALIGNMENT", "PACK_ROW_LENGTH", "PACK_SKIP_PIXELS", "PACK_SKIP_ROWS"]) gl.pixelStorei(gl[k], k === "PACK_ALIGNMENT" ? 4 : 0);

  // 4. Context loss: the fallback scratch page is held, then freed; reads answer null.
  s.pool.readFormat = gl.RGBA_INTEGER;
  s.pool.readRect(0, 0, 0, 0, 16, 16);
  out.lost.scratchBefore = s.pool.readScratch?.length ?? 0;
  const cpuBefore = s.cpuBytes;
  const ext = gl.getExtension("WEBGL_lose_context");
  ext.loseContext();
  out.lost.isLost = gl.isContextLost();
  out.lost.rect = s.readAnalytics([0, 0, 0, 0], 0, 8, 8);
  out.lost.scratchAfter = s.pool.readScratch;
  out.lost.cpuDelta = cpuBefore - s.cpuBytes;
  s.dispose();
  out.lost.cpuAfterDispose = s.cpuBytes;
  return out;
}

test("SwiftShader WebGL2: RED_INTEGER and RGBA_INTEGER stack readback are bit-exact and restore GL state", { timeout: 120000 }, async (t) => {
  const { sandbox, runInChrome } = await import("./swiftshader.mjs");
  const box = await sandbox(t);
  if (!box) return t.skip("Set CHROME_BIN to run the WebGL2 readback oracle");
  const urls = ["../host/gl_native.js", "./paged_harness.mjs", "./stack_readback.test.mjs"].map((u) => new URL(u, import.meta.url).href);
  const page = join(box.dir, "readback.html");
  // node:test is not loadable in the page; stub it so importing this file only yields asStack.
  await writeFile(page, `<script type="importmap">{"imports":{"node:assert/strict":"data:text/javascript,export default {}",
    "node:fs/promises":"data:text/javascript,export const writeFile=0","node:path":"data:text/javascript,export const join=0",
    "node:test":"data:text/javascript,const t=()=>{};t.skip=t;export default t;export const describe=()=>{}"}}</script>
    <script type="module">
    try {
      const result = await (${swiftshaderReadback})(...${JSON.stringify(urls)});
      console.log("RG_READBACK " + JSON.stringify(result));
    } catch (err) {
      console.log("RG_READBACK " + JSON.stringify({ error: String(err.stack ?? err) }));
    }
  </script>`);
  const out = await runInChrome(t, box.chrome, box.dir, page, "RG_READBACK");
  t.diagnostic(JSON.stringify(out));
  assert.ok(out, "Chrome exited before reporting");
  assert.ok(!out.error, out.error);
  assert.ok(out.probe.impl >= 0, "the probe settled on RED_INTEGER or RGBA_INTEGER");
  assert.equal(out.stack.nativeDiffs, 0, "the driver's pair returns the CPU words");
  assert.equal(out.stack.fallbackDiffs, 0, "the RGBA_INTEGER fallback returns the CPU words");
  if (out.probe.red) {
    assert.equal(out.stack.redDiffs, 0);
    assert.equal(out.stack.nativeScratch, 0, "the RED path holds no scratch");
  }
  assert.equal(out.stack.fallbackScratch, 4 * 32 * 32, "one page of RGBA scratch");
  assert.equal(out.stack.error, 0);
  assert.equal(out.single.diffs, 0);
  assert.equal(out.single.sentinels, 0, "words outside the rectangle's band are untouched");
  assert.deepEqual(out.state.before, [true, true, 1, 7, 2, 3]);
  assert.deepEqual(out.state.after, out.state.before, "PIXEL_PACK_BUFFER, PACK_* and READ_FRAMEBUFFER restored");
  assert.equal(out.state.diffs, 0, "correct words despite foreign pack state");
  assert.equal(out.state.inspect, true);
  assert.equal(out.state.error, 0);
  assert.equal(out.lost.scratchBefore, 4 * 16 * 16);
  assert.equal(out.lost.isLost, true);
  assert.equal(out.lost.rect, null);
  assert.equal(out.lost.scratchAfter, null, "context loss frees the scratch page");
  assert.equal(out.lost.cpuDelta, 4 * 16 * 16 * 4);
  assert.equal(out.lost.cpuAfterDispose, 0);
});
