import test from "node:test";
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { sandbox, runInChrome } from "./swiftshader.mjs";

async function compare(root) {
  const mod = p => import(new URL(p, root));
  const { NativeRenderer, GpuLedger, createTexture } = await mod("../host/gl_native.js");
  const { NativeSession, bounds } = await mod("./raw_expr_harness.mjs");
  const { buildRegisteredTiff128 } = await mod("./registered_tiff.mjs");
  const { TILE_VS, PAGED_SCALAR_FS, PAGED_RGBA_FS } = await mod("../host/gl/programs.js");
  const wasm = (
    await WebAssembly.instantiate(
      await (await fetch(new URL("../../dist/wasm/rg_wasm.wasm", root))).arrayBuffer()
    )
  ).instance.exports;
  const canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 128 });
  const gl = canvas.getContext("webgl2", { antialias: false, stencil: true });
  const ledger = new GpuLedger(),
    caps = NativeRenderer.capabilities(gl, {}, ledger, { pagedNative: true });
  if (!caps.gpuExpr) throw Error("Raw probe failed: " + JSON.stringify(caps));
  const live = new Set();
  for (const kind of [
    "Texture",
    "Framebuffer",
    "Renderbuffer",
    "Program",
    "Shader",
    "Buffer",
    "VertexArray",
    "TransformFeedback",
    "Query",
  ]) {
    const create = gl["create" + kind].bind(gl),
      release = gl["delete" + kind].bind(gl);
    gl["create" + kind] = (...args) => {
      const obj = create(...args);
      if (obj) live.add(obj);
      return obj;
    };
    gl["delete" + kind] = obj => {
      live.delete(obj);
      release(obj);
    };
  }
  const counts = {};
  for (const key of ["texSubImage3D", "texStorage3D", "linkProgram"]) {
    counts[key] = 0;
    const fn = gl[key].bind(gl);
    gl[key] = (...args) => {
      counts[key]++;
      return fn(...args);
    };
  }
  // Only the colour port differs. Production geometry, addressing, input
  // reconstruction, interpreter/codegen, UBO layout and binding are retained.
  const fs =
    PAGED_SCALAR_FS.slice(0, PAGED_SCALAR_FS.lastIndexOf("void main()")).replace(
      "out vec4 color;",
      "layout(location=0) out highp uint color;"
    ) +
    `
    void main() {
      vec2 dx=dFdx(v_px),dy=dFdy(v_px);
      color=prefetch(0,v_px,dx,dy,false)?evaluate().x:0u;
    }`;
  const tex = createTexture(gl, gl.R32UI, 128, 128),
    fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
    throw Error("integer framebuffer");
  const results = {
    words: [0, 0],
    formulas: 0,
    differences: [],
    bytes: {},
    totalGpuBytes: {},
    cpuSampleBytes: {},
    slider: null,
    change: null,
    inspect: 0,
    resampled: 0,
  };
  const seen = new Set();
  const specials = [0, -0, NaN, Infinity, -Infinity, -1, 1, 4, 8, 16, 0.5, -0.5, 16777216, 1.25];
  const ndvi = "(y-x)/(y+x)";
  const cases = [
    ["u8", "u8", null, null],
    ["u16", "u16", null, null],
    ["i16", "i16", null, null],
    ["f32", "f32", null, null],
    ["i16", "u8", -13, 256],
    ["f32", "i16", "NaN", -23],
    ["f32", "u32", -0, 4294967295],
  ];
  for (const [first, second, nd0, nd1] of cases) {
    const dtype = first === second ? first : first + "/" + second;
    const value = (type, i, x, y) =>
      type === "f32"
        ? specials[(x + 3 * y + 5 * i) % specials.length]
        : type === "u32"
          ? 4294967295 - ((x + 7 * y + 3 * i) % 93)
          : type === "i16"
            ? ((x + 7 * y + 3 * i) % 93) - 46
            : (x + 7 * y + 3 * i) % 93;
    const files = [first, second].map((type, i) =>
      buildRegisteredTiff128((x, y) => value(type, i, x, y), type, i === 0 ? nd0 : nd1)
    );
    const cpu = new NativeSession(wasm, files, false),
      raw = new NativeSession(wasm, files, true);
    const r = new NativeRenderer(gl, (f, w, h) => createTexture(gl, f, w, h), caps, ledger);
    const evaluated = new NativeRenderer(
      gl,
      (f, w, h) => createTexture(gl, f, w, h),
      caps,
      new GpuLedger()
    );
    cpu.abi.setNativeFixedGpuBytes(evaluated.fixedGpuBytes());
    const inputShader =
      dtype === "u16"
        ? fs
            .replace("void main()", "uniform bool u_fractional; void main()")
            .replace(
              "prefetch(0,v_px,dx,dy,false)",
              "prefetch(0,v_px+(u_fractional?vec2(.25):vec2(0)),dx,dy,u_fractional)"
            )
        : fs;
    r.rawSources = [TILE_VS, inputShader, PAGED_RGBA_FS];
    r.enableRaw();
    raw.abi.setNativeFixedGpuBytes(r.fixedGpuBytes());
    r.fixedLevel = 0;
    r.bilinear = false;
    function shoot(pass, read, fractional = false) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, 128, 128);
      gl.disable(gl.BLEND);
      gl.clearBufferuiv(gl.COLOR, 0, new Uint32Array([1234, 0, 0, 0]));
      r._beginPagedPass(pass, 128, 128);
      if (pass.u_fractional) gl.uniform1i(pass.u_fractional, +fractional);
      r.drawScenesInView(pass, pass, 64, 64, bounds, 0);
      if (!read) return;
      const pixels = new Uint32Array(128 * 128);
      gl.readPixels(0, 0, 128, 128, gl.RED_INTEGER, gl.UNSIGNED_INT, pixels);
      if (gl.getError()) throw Error("integer readback failed");
      return pixels;
    }
    const formulas = [
      "x",
      ndvi,
      "(y-x)/(y+x+0.5)",
      "clamp(x,3,1)",
      "where(x<y,coalesce(x/y,y),is_valid(sqrt(x))*abs(x))",
      "is_valid(log10(x))",
      "where(x>y,1,0)",
      "is_valid(sqrt(x*y))",
      "(x*1.0000001192092896)-x",
    ];
    for (const [j, formula] of formulas.entries()) {
      const slots = j === 0 ? [0] : [0, 1];
      const expected = await cpu.run(formula, slots, evaluated, {
        collectWords: true,
        histogram: { min: 0, max: 255, bins: 32 },
      });
      const before = { ...counts, fetch: raw.fetches };
      const start = performance.now();
      await raw.run(formula, slots, r);
      if (raw.abi.pagePoolStats().gpuBytes !== ledger.bytes) throw Error("manifest GPU byte drift");
      const engine = r.rawPass;
      if (!engine) throw Error("No raw layer for " + dtype + "/" + formula);
      if (!engine.cache.ext) {
        if (engine.pass() !== engine.tiers.get(engine.signature) || engine.cache.links)
          throw Error("unavailable extension started a link");
        // Test-only completion poll for SwiftShader builds without KHR.
        engine.cache.ext = { COMPLETION_STATUS_KHR: gl.LINK_STATUS };
        results.testCompletion = true;
      }
      const tier1 = engine.tiers.get(engine.signature);
      for (const seg of r.gpuLayer.segments)
        for (const w of seg.words.slice(4, 4 + seg.words[0])) seen.add(w & 255);
      for (let tier = 0; tier < 2; tier++) {
        let pass = tier1;
        if (tier === 1) {
          for (let attempt = 0; attempt < 600; attempt++) {
            pass = engine.pass();
            if (pass !== tier1) break;
            await new Promise(resolve => setTimeout(resolve, 5));
          }
          if (pass === tier1) {
            const p = engine.cache.entries.get(engine.shape)?.program;
            throw Error("Tier 2 failed to link " + formula + " " + (p ? gl.getProgramInfoLog(p) : ""));
          }
        }
        const pixels = shoot(pass, true);
        if (tier === 0 && j === 2 && dtype === "u16")
          results.change = {
            fetch: raw.fetches - before.fetch,
            upload: counts.texSubImage3D - before.texSubImage3D,
            storage: counts.texStorage3D - before.texStorage3D,
            ms: performance.now() - start,
          };
        for (let y = 0; y < 128; y++)
          for (let x = 0; x < 128; x++) {
            const got = pixels[(127 - y) * 128 + x],
              want = expected[y * 128 + x];
            results.words[tier]++;
            if (got !== want && results.differences.length < 20)
              results.differences.push({ dtype, formula, tier, x, y, got, want });
          }
      }
      for (let i = 0; i < 300; i++) {
        const x = (73 * i) % 128,
          y = (51 * i + Math.floor(i / 128)) % 128,
          hit = r.lookup(x + 0.5, 127.5 - y);
        const bits = hit?.valid
          ? (new Uint32Array(new Float32Array([hit.value]).buffer)[0] ^ 0x7f800000) >>> 0
          : 0;
        if (!hit || bits !== expected[y * 128 + x])
          throw Error(
            "cursor mismatch " + JSON.stringify({ dtype, formula, x, y, bits, want: expected[y * 128 + x] })
          );
        results.inspect++;
      }
      if (j <= 1) {
        const installed = r.pagedStats.bandPools.reduce((n, p) => n + p.storageBytes, 0);
        if (installed !== raw.abi.pagePoolStats().poolBytes) throw Error("raw storage ledger mismatch");
        results.bytes[dtype + "/" + slots.length] = installed;
        const key = dtype + "/" + slots.length;
        results.totalGpuBytes[key] = ledger.bytes;
        results.cpuSampleBytes[key] = r.pagedStats.bandPools.reduce((n, p) => n + p.cpuSampleBytes, 0);
        if (j === 0) {
          results.bytes.evaluated = cpu.abi.pagePoolStats().poolBytes;
          results.totalGpuBytes.evaluated = evaluated.gpuBytes;
          if (evaluated.gpuBytes !== cpu.abi.pagePoolStats().gpuBytes)
            throw Error("evaluated storage ledger mismatch");
        }
      }
      results.formulas++;
    }
    if (dtype === "u16") {
      // Compare a nonlinear expression on fractional pixel centres, including tile seams
      // and outer edges. The reference reconstructs each raw input before multiplying.
      await raw.run("x*y", [0, 1], r, { nearestFilter: false });
      const interp = (i, x, y) => {
        let sum = 0,
          weight = 0;
        for (let k = 0; k < 4; k++) {
          const xx = x + (k & 1),
            yy = y + (k >> 1);
          if (xx >= 128 || yy >= 128) continue;
          const w = [0.5625, 0.1875, 0.1875, 0.0625][k];
          sum += value("u16", i, xx, yy) * w;
          weight += w;
        }
        return Math.fround(sum / weight);
      };
      const tier1 = r.rawPass.tiers.get(r.rawPass.signature);
      for (let t = 0; t < 2; t++) {
        let pass = tier1;
        for (let poll = 0; t === 1 && pass === tier1 && poll < 300; poll++) {
          pass = r.rawPass.pass();
          if (pass === tier1) await new Promise(resolve => setTimeout(resolve, 5));
        }
        if (t === 1 && pass === tier1) throw Error("no resampling specialization");
        const pixels = shoot(pass, true, true);
        const bits = new Uint32Array(1),
          floats = new Float32Array(bits.buffer);
        for (let y = 0; y < 128; y++)
          for (let x = 0; x < 128; x++) {
            floats[0] = interp(0, x, y) * interp(1, x, y);
            const want = (bits[0] ^ 0x7f800000) >>> 0;
            if (pixels[(127 - y) * 128 + x] !== want)
              throw Error("resample-before-eval mismatch at " + [t, x, y]);
            results.resampled++;
          }
      }
      const switched = [];
      const b = { ...counts, fetch: raw.fetches };
      for (let i = 0; i < 32; i++) {
        const t = performance.now();
        await raw.run(i % 2 ? ndvi : "(y-x)/(y+x+0.5)", [0, 1], r);
        shoot(r.dataPass(), true);
        switched.push(performance.now() - t);
      }
      switched.sort((a, b) => a - b);
      results.warm = {
        n: switched.length,
        p50Ms: switched[15],
        p95Ms: switched[30],
        links: counts.linkProgram - b.linkProgram,
        fetch: raw.fetches - b.fetch,
        upload: counts.texSubImage3D - b.texSubImage3D,
        storage: counts.texStorage3D - b.texStorage3D,
      };
      await raw.run("where(x>0,y,0)", [0, 1], r);
      shoot(r.dataPass(), true);
      // Complete the warmed threshold specialization before changing its UBO parameters.
      for (let i = 0; i < 300 && !r.rawPass.cache.entries.get(r.rawPass.shape)?.ready; i++) {
        shoot(r.dataPass(), false);
        await new Promise(resolve => setTimeout(resolve, 5));
      }
      if (!r.rawPass.cache.entries.get(r.rawPass.shape)?.ready) throw Error("threshold warmup");
      const before = { ...counts, fetch: raw.fetches },
        latencies = [];
      for (let i = 1; i <= 120; i++) {
        const t = performance.now();
        await raw.run("where(x>" + i + ",y,0)", [0, 1], r);
        shoot(r.dataPass(), false);
        latencies.push(performance.now() - t);
      }
      latencies.sort((a, b) => a - b);
      results.slider = {
        links: counts.linkProgram - before.linkProgram,
        fetch: raw.fetches - before.fetch,
        upload: counts.texSubImage3D - before.texSubImage3D,
        storage: counts.texStorage3D - before.texStorage3D,
        p95Ms: latencies[113],
      };
    }
    raw.dispose();
    cpu.dispose();
    r.dispose();
    evaluated.dispose();
  }
  gl.deleteFramebuffer(fbo);
  gl.deleteTexture(tex);
  results.objectLeaks = live.size;
  results.opcodes = seen.size;
  return results;
}

test(
  "both expression tiers match WASM native words and reuse their resident inputs",
  { timeout: 180000 },
  async t => {
    const browser = await sandbox(t);
    if (!browser) return t.skip("Chromium unavailable");
    const file = join(browser.dir, "differential.html"),
      root = new URL("./", import.meta.url).href;
    await writeFile(
      file,
      `<script type=module>try { console.log("DIFFERENTIAL "+JSON.stringify(await (${compare})(${JSON.stringify(root)}))); }
    catch(e){console.log("DIFFERENTIAL "+JSON.stringify({error:e.stack}));}</script>`
    );
    const result = await runInChrome(t, browser.chrome, browser.dir, file, "DIFFERENTIAL");
    assert.ok(result && !result.error, result?.error);
    t.diagnostic(JSON.stringify(result));
    assert.deepEqual(result.differences, []);
    assert.equal(result.opcodes, 15);
    assert.equal(result.objectLeaks, 0);
    assert.deepEqual(result.words, [1032192, 1032192]);
    assert.equal(result.inspect, 18900);
    assert.equal(result.resampled, 32768);
    for (const key of ["fetch", "upload", "storage"]) {
      assert.equal(result.change[key], 0, key);
      assert.equal(result.slider[key], 0, key);
      assert.equal(result.warm[key], 0, key);
    }
    assert.equal(result.slider.links, 0);
    const b = result.bytes;
    assert.deepEqual(
      [b["u8/1"], b["u16/1"], b["u16/2"]].map(x => x / b.evaluated),
      [0.25, 0.5, 1]
    );
  }
);
