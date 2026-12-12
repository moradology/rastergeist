import assert from "node:assert/strict";
import {readFile, writeFile} from "node:fs/promises";
import {join} from "node:path";
import test from "node:test";
import {Abi, POLL} from "../host/abi.js";
import {compileFormula} from "../host/expr.js";
import {readV4} from "../host/gl/manifest_codec.js";
import {buildRegisteredTiff128} from "./registered_tiff.mjs";
import {sandbox, runInChrome} from "./swiftshader.mjs";

const operations = [[1, 0], [6, 0], [2, 0], [4, 0], [7, .25], [7, .75], [7, .9], [7, 1], [7, 2 ** -149]];
const size = 128;

async function engine(bytes, limit, sceneCount = 8) {
  const {instance} = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports, abi = new Abi(wasm, wasm.rg_engine_new(32 << 20, 16));
  abi.setNativeGpuBudget(64 << 20);
  abi.setNativeResidencyCap(64 << 20);
  abi.setGpuLimits(4096, 256);
  abi.setPagedNative(true, 64);
  abi.setStackLimit(limit);
  const files = new Map(), bindings = [];
  const extremes =
      [-3.4028234663852886e38, 3.4028234663852886e38, -0, 0, 2 ** -149, -(2 ** -149), 1, 1 + 2 ** -23];
  for (let t = 0; t < sceneCount; t++) {
    const id = abi.resolveSource("https://stack.test/" + t);
    files.set(id, buildRegisteredTiff128((x, y) => {
                if (x % 19 < t || (x + y) % 17 === 0) return -9999;
                if (y < 32) return extremes[(x + t) % extremes.length];
                const bits = (Math.imul(x + 123 * t, 0x4b4f137) ^ Math.imul(y + 987 * t, 0x79612453)) >>> 0;
                return new Float32Array(Uint32Array.of(bits).buffer)[0];
              }, "f32", -9999));
    bindings.push(id, 0);
  }
  const scratch = wasm.rg_alloc(65536);
  return {
    limit(k) {
      abi.setStackLimit(k);
    },
    inspectWord(x, y) {
      const hit = abi.inspect(x + .5, size - y - .5);
      assert.ok(hit, "expected a warm engine readout");
      if (!hit.values[0]) return 0;
      return (new Uint32Array(Float32Array.of(hit.values[1]).buffer)[0] ^ 0x7f800000) >>> 0;
    },
    run(kind, op, q, {histogram = null, shadow = null, scenes = sceneCount, customBindings = null} = {}) {
      const activeBindings = customBindings ?? bindings.slice(0, 2 * scenes);
      const count = customBindings ? customBindings.length / 2 : scenes;
      const query = abi.submit(
          kind, {
            bindings: activeBindings,
            nScenes: count,
            counts: Array(count).fill(1),
            bounds: [0, 0, size, size],
            width: size,
            height: size,
            ir: compileFormula("b0", {b0: 0}),
            op,
            q,
            keyIr: op === 5 ? compileFormula("b0", {b0: 0}) : undefined
          },
          {lutOpaque: false, histogram, residentAnalytics: !!shadow});
      const words = new Uint32Array(size * size), strips = [], manifests = [];
      let gets = 0;
      for (let i = 0; i < 100000; i++) {
        const r = abi.poll(1e6);
        if (r.code === POLL.done) return {words, strips, manifests, gets, summary: abi.sketchSummary(query)};
        if (r.code === POLL.failed) throw Error(r.message);
        if (r.code === POLL.fetch) {
          gets++;
          const file = files.get(r.source), start = Number(r.offset);
          const data = file.subarray(start, start + Number(r.len));
          abi.responseBegin(r.fetchId, 206, r.offset);
          for (let j = 0; j < data.length; j += 65536) {
            const part = data.subarray(j, j + 65536);
            new Uint8Array(wasm.memory.buffer, scratch, part.length).set(part);
            wasm.rg_ingest_bytes(abi.handle, r.fetchId, scratch, part.length);
          }
          abi.fetchEnd(r.fetchId, true);
        } else if (r.code === POLL.residentAnalytics) {
          const [tile, y, rows, width] = r.request;
          const [, , left, top] = r.address;
          const data = new Uint32Array(width * rows * scenes);
          shadow.forEach((plane, t) => {
            for (let j = 0; j < rows; j++) {
              const p = (top + y + j) * size + left;
              data.set(plane.subarray(p, p + width), (t * rows + j) * width);
            }
          });
          abi.supplyResidentAnalytics(query, tile, y, data);
        } else if (r.code === POLL.view)
          manifests.push(Array.from(abi.view(r.query)));
        else if (r.code === POLL.strip) {
          const values = new Uint32Array(wasm.memory.buffer, abi.fragmentPtr(r.token), r.len / 4).slice();
          const [, , , tx, ty, start, rows, w] = r.desc;
          for (let j = 0; j < rows; j++)
            words.set(values.subarray(j * w, (j + 1) * w), (64 * ty + start + j) * size + 64 * tx);
          strips.push([r.desc, Array.from(values)]);
          abi.releaseFrag(r.token);
        }
      }
      throw Error("WASM stack did not complete");
    },
    bindings,
    dispose() {
      wasm.rg_free(scratch, 65536);
      wasm.rg_engine_free(abi.handle);
    },
  };
}

async function draw(base, data) {
  const {NativeRenderer, GpuLedger, createTexture, initPagedPass} = await import(base + "gl_native.js");
  const {GLStateGuard, SharedTileRenderer} = await import(new URL("../maplibre/internals.js", base));
  const {PAGED_STACK_FS, PAN_COPY_VS, program} = await import(base + "gl/programs.js");
  const gl = Object.assign(document.createElement("canvas"), {width: 128, height: 128}).getContext("webgl2", {
    antialias: false
  });
  const guard = new GLStateGuard(gl), ledger = new GpuLedger(), mismatch = [];
  guard.run(() => {
    guard.prepareUploads();
    guard.prepareReadback();
    const caps = NativeRenderer.capabilities(gl, {}, ledger, {pagedNative: true});
    // Surface the real link log on drivers that reject the int-only program.
    const fs = PAGED_STACK_FS;
    const integer = fs.slice(0, fs.indexOf("void main()"))
                        .replace("out vec4 color;", "layout(location=0) out highp uint color;") +
        "void main(){uint word; texelState(0,ivec2(gl_FragCoord.xy),word);color=word;}";
    const pass = initPagedPass(gl, program(gl, integer, PAN_COPY_VS));
    if (caps.stackLimit !== 16) throw Error("stack probe failed, limit=" + caps.stackLimit);
    const create = (f, w, h) => createTexture(gl, f, w, h);
    const r = new NativeRenderer(gl, create, caps, ledger, {pagedNative: true});
    const cpu = new NativeRenderer(gl, create, caps, ledger);
    cpu.beginViewportComposite([0, 0, 128, 128], 128, 128);
    const lut = Uint8Array.from({length: 1024}, (_, i) => i % 4 === 3 ? 255 : Math.floor(i / 4));
    r.style(-50, 50, false, lut);
    cpu.style(-50, 50, false, lut);
    const shared = new SharedTileRenderer(gl, caps, ledger);
    shared.layer("mosaic", "values");
    shared.style(-50, 50, false, lut);
    const matrix = new Float64Array(16);
    matrix[0] = matrix[5] = 1 / 64;
    matrix[10] = matrix[15] = 1;
    const frame = {
      u64: matrix,
      u32: Float32Array.from(matrix),
      center: [64, 64],
      x0: 0,
      x1: 128,
      opacity: 1,
      hillshade: {enabled: false, strength: 0, exaggeration: 1},
      light: [0, 0, 1],
      showMesh: false,
      maxCopies: 0
    };
    r.layer("mosaic", "values");
    for (const renderer of [r, shared]) {
      for (const m of data.cold.manifests) renderer.manifest(Uint8Array.from(m));
      for (const [d, v] of data.cold.strips) renderer.upload(d, Uint32Array.from(v));
    }
    const tex = createTexture(gl, gl.R32UI, 128, 128), fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.viewport(0, 0, 128, 128);
    for (const {manifest, expected} of data.reductions) {
      r.manifest(Uint8Array.from(manifest));
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.disable(gl.BLEND);
      gl.useProgram(pass.p);
      r.bindPagedPass(pass);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      const pixels = new Uint32Array(128 * 128 * 4);
      gl.readPixels(0, 0, 128, 128, gl.RGBA_INTEGER, gl.UNSIGNED_INT, pixels);
      for (let i = 0; i < expected.length; i++)
        if (pixels[4 * i] !== expected[i]) {
          mismatch.push([r.stack.op, i, pixels[4 * i], expected[i]]);
          break;
        }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      cpu.uploadCompositePatch([0, 0, 128, 128], Uint32Array.from(expected));
      const display = renderer => {
        renderer.draw([0, 0, 128, 128], 128, 128, false);
        const rgba = new Uint8Array(128 * 128 * 4);
        gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
        return rgba;
      };
      const reference = display(cpu), actual = display(r);
      if (r.frame.draws !== 1 || r.frame.scenesDrawn !== 1) throw Error("stack must use one scene draw");
      const bad = actual.findIndex((x, i) => x !== reference[i]);
      if (bad >= 0) mismatch.push(["display", r.stack.op, bad, actual[bad], reference[bad]]);
      shared.manifest(Uint8Array.from(manifest));
      guard.prepareDraw();
      gl.clearColor(.043, .059, .090, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const stats = shared.drawLayer(frame);
      if (stats.draws !== 1 || stats.scenesDrawn !== 1) throw Error("MapLibre must use one scene draw");
      const mapPixels = new Uint8Array(reference.length);
      gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, mapPixels);
      const mapBad = mapPixels.findIndex((x, i) => x !== reference[i]);
      if (mapBad >= 0) mismatch.push(["maplibre", r.stack.op, mapBad, mapPixels[mapBad], reference[mapBad]]);
      if (r.lookup(1, 1) !== null) throw Error("display-only stack produced an inspection");
    }
    gl.deleteTexture(tex);
    gl.deleteFramebuffer(fbo);
    gl.deleteProgram(pass.p);
    r.dispose();
    cpu.dispose();
    shared.dispose();
  }, {full: true, verify: true});
  return {mismatch, leaks: guard.lastLeak ?? [], remaining: ledger.bytes, error: gl.getError()};
}

test("resident scene switches issue zero GETs and match CPU WASM words on SwiftShader", async t => {
  const bytes =
      await readFile(new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url));
  const cpu = await engine(bytes, 0, 16), gpu = await engine(bytes, 16, 16);
  t.after(() => {
    cpu.dispose();
    gpu.dispose();
  });
  const cold = gpu.run("nativeMosaic", 0, 0);
  assert.ok(cold.gets > 0 && cold.strips.length > 0);
  const reductions = operations.map(([op, q]) => {
    const {words} = cpu.run("composite", op, q);
    const run = gpu.run("composite", op, q), manifest = run.manifests.at(-1);
    assert.ok(manifest);
    assert.deepEqual(readV4(Uint8Array.from(manifest), 0).stack, {op, q: op === 6 ? .5 : Math.fround(q)});
    assert.equal(run.gets, 0);
    assert.equal(run.strips.length, 0);
    for (const [x, y] of [[18, 22], [0, 17], [91, 72]])
      assert.equal(gpu.inspectWord(x, y), words[y * size + x]);
    return {manifest, expected: Array.from(words)};
  });
  const browser = await sandbox(t);
  if (!browser) return t.skip("Chromium unavailable");
  const page = join(browser.dir, "stack.html"), base = new URL("../host/", import.meta.url).href;
  const payload = {cold: {manifests: cold.manifests, strips: cold.strips}, reductions};
  await writeFile(
      page,
      `<script type="module">try{console.log("STACK "+JSON.stringify(await (${draw})(${JSON.stringify(base)},${
          JSON.stringify(
              payload)})))}catch(e){console.log("STACK "+JSON.stringify({error:String(e.stack)}))}</script>`);
  const result = await runInChrome(t, browser.chrome, browser.dir, page, "STACK");
  assert.deepEqual(result, {mismatch: [], leaks: [], remaining: 0, error: 0});
});


test(
    "warm analytics fold resident scene words in WASM, with CPU fallback on a missing page set or unsupported op",
    async t => {
      const bytes =
          await readFile(new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url));
      const cpu = await engine(bytes, 0), gpu = await engine(bytes, 16);
      t.after(() => {
        cpu.dispose();
        gpu.dispose();
      });
      const histogram = {min: -100, max: 100, bins: 32};
      const planes = Array.from({length: 8}, () => new Uint32Array(size * size));
      const cold = gpu.run("nativeMosaic", 0, 0);
      const {scenes} = readV4(Uint8Array.from(cold.manifests.at(-1)), 0);
      for (const [desc, words] of cold.strips) {
        const [, , , tx, ty, y, rows, width, , , group] = desc, t = scenes.find(s => s.group === group).index;
        for (let j = 0; j < rows; j++)
          planes[t].set(words.slice(j * width, (j + 1) * width), (ty * 64 + y + j) * size + tx * 64);
      }
      for (const [op, q] of [[1, 0], [6, 0], [7, .75]]) {
        const reference = cpu.run("composite", op, q, {histogram});
        const run = gpu.run("composite", op, q, {histogram, shadow: planes});
        assert.equal(run.gets, 0);
        assert.deepEqual(Array.from(run.summary), Array.from(reference.summary));
      }
      for (const op of [3, 5]) {
        const run = gpu.run("composite", op, 0);
        assert.equal(readV4(Uint8Array.from(run.manifests.at(-1)), 0).stack, undefined);
        assert.ok(run.strips.length);
      }
      const partial = await engine(bytes, 16, 17);
      t.after(() => partial.dispose());
      partial.run("nativeMosaic", 0, 0, {scenes: 7});
      const missing = partial.run("composite", 6, 0, {scenes: 8});
      assert.ok(missing.gets > 0 && missing.strips.length > 0);
      partial.run("nativeMosaic", 0, 0);
      const tooLarge = partial.run("composite", 6, 0);
      assert.equal(readV4(Uint8Array.from(tooLarge.manifests.at(-1)), 0).stack, undefined);
      assert.ok(tooLarge.strips.length);
      gpu.run("nativeMosaic", 0, 0);
      gpu.limit(0);
      assert.ok(gpu.run("composite", 6, 0).strips.length);
    });

test("duplicate resident bindings participate in GPU small-k zero-GET composite switch", async t => {
  const bytes =
      await readFile(new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url));
  const cpu = await engine(bytes, 0, 4), gpu = await engine(bytes, 16, 4);
  t.after(() => {
    cpu.dispose();
    gpu.dispose();
  });
  // Logical scenes 0 and 2 share one physical resident binding; scene 1 is distinct.
  const dupBindings = [gpu.bindings[0], 0, gpu.bindings[2], 0, gpu.bindings[0], 0];
  const cold = gpu.run("nativeMosaic", 0, 0, {customBindings: dupBindings});
  assert.ok(cold.gets > 0 && cold.strips.length > 0);
  for (const [op, q] of [[1, 0], [4, 0], [6, 0], [7, 0.25]]) {
    const {words} = cpu.run("composite", op, q, {customBindings: dupBindings});
    const run = gpu.run("composite", op, q, {customBindings: dupBindings});
    const manifest = run.manifests.at(-1);
    assert.ok(manifest);
    const parsed = readV4(Uint8Array.from(manifest), 0);
    assert.deepEqual(parsed.stack, {op, q: op === 6 ? .5 : Math.fround(q)});
    assert.equal(parsed.scenes.length, 3);
    assert.equal(run.gets, 0);
    assert.equal(run.strips.length, 0);
    for (const [x, y] of [[18, 22], [0, 17], [91, 72]])
      assert.equal(gpu.inspectWord(x, y), words[y * size + x]);
  }
});
