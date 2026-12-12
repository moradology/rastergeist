// Build WASM, start js/demo/server.mjs, then run:
// node js/tests/deep_zoom_precision.mjs http://127.0.0.1:8787
// The renderer executes the paged Manifest v4 from Rust.
// Re-georeference the existing gradient in memory. Its compressed tiles stay intact.
function coarseFixture(fixture, scale, x, y) {
  const bytes = fixture.slice(), tiff = new DataView(bytes.buffer);
  const ifd = tiff.getUint32(4, true), count = tiff.getUint16(ifd, true);
  for (let i = 0; i < count; i++) {
    const at = ifd + 2 + 12 * i, tag = tiff.getUint16(at, true), p = tiff.getUint32(at + 8, true);
    if (tag === 33550) {
      // 32 source pixels per tile. Non-binary scales require low words on both axes.
      tiff.setFloat64(p, scale[0], true);
      tiff.setFloat64(p + 8, scale[1], true);
    } else if (tag === 33922) {
      tiff.setFloat64(p + 24, x, true);
      tiff.setFloat64(p + 32, y, true);
    }
  }
  tiff.setUint32(ifd + 2 + 12 * count, 0, true); // isolate the base IFD
  return bytes;
}

// Drive the production WASM planner and decoder, serving its range requests
// from the rescaled fixture. Count every fetch and strip, including metadata.
function submit(wasm, abi, scratch, fixture, ir, renderer, bounds, w, h) {
  const mem = () => wasm.memory.buffer;
  // Rust's residency ledger decides every evict/alloc/commit: give it the renderer's real cap and fixed bytes.
  abi.setNativeResidencyCap(renderer.byteCap);
  abi.setNativeFixedGpuBytes(renderer.fixedGpuBytes());
  abi.submit("nativeCamera", { bindings: [1, 0], bounds, width: w, height: h, ir });
  let gets = 0, strips = 0;
  for (;;) {
    const rec = abi.poll(1000000);
    switch (rec.code) {
      case 1: {
        gets++;
        const chunk = fixture.subarray(Number(rec.offset), Number(rec.offset + rec.len));
        new Uint8Array(mem(), scratch, chunk.length).set(chunk);
        abi.responseBegin(rec.fetchId, 206, rec.offset);
        if (wasm.rg_ingest_bytes(abi.handle, rec.fetchId, scratch, chunk.length)) throw Error("range ingest failed");
        abi.fetchEnd(rec.fetchId, true);
        break;
      }
      case 6: {
        renderer.manifest(abi.view(rec.query));
        break;
      }
      case 7: {
        strips++;
        // Native strips are R32UI words (finite f32 bits ^ 0x7f800000, 0 = nodata).
        renderer.upload(rec.desc,
          new Uint32Array(mem(), abi.fragmentPtr(rec.token), rec.len / 4));
        abi.releaseFrag(rec.token);
        break;
      }
      case 4: break;
      case 3:
        renderer.commit();
        return { gets, strips };
      default: throw Error("unexpected WASM poll result");
    }
  }
}

export function verifyDeepZoom(gl, NativeRenderer, wasm, fixture, ir, Abi) {
  const w = 192, h = 160;
  const cap = Math.PI * 6378137, x = -cap + 1000.123456, y = cap - 500.654321;
  const assert = (ok, msg) => { if (!ok) throw Error(msg); };
  let uploads = 0;
  // Capture the actual linked production shader. After each normal indexed
  // draw, replay a selected vertex with the same VAO, program and uniforms.
  // Count geometry uploads (bufferData): every frame streams its world-copy
  // origins with bufferSubData, which is not resident data.
  const observedGL = new Proxy(gl, {
    get(target, key) {
      if (key === "linkProgram") return (program) => {
        gl.transformFeedbackVaryings(program, ["gl_Position"], gl.INTERLEAVED_ATTRIBS);
        gl.linkProgram(program);
      };
      if (key === "bufferData") return (...args) => {
        uploads++;
        gl[key](...args);
      };
      const value = target[key];
      return typeof value === "function" ? value.bind(target) : value;
    },
  });
  function texture(format, width, height) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, width, height);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return t;
  }
  const renderer = new NativeRenderer(observedGL, texture);
  assert(renderer.df64Verified === true, "runtime TwoSum probe failed");
  renderer.style(0, 255, false, new Uint8Array(256 * 4).fill(255));
  const feedback = gl.createBuffer();
  gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, feedback);
  gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, 16, gl.STREAM_READ);
  gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, feedback);
  const clip = new Float32Array(4);
  // The tile is alone in its scene, so its vertices start the scene's buffer, and the
  // last draw left the scene's instance pointer on the one world copy it drew.
  function screenVertex(tile, index) {
    assert(tile.geometry.tiles.size === 1, "corner fixture shares its scene");
    gl.bindVertexArray(tile.geometry.vao);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, index, 1);
    gl.endTransformFeedback();
    gl.disable(gl.RASTERIZER_DISCARD);
    gl.bindVertexArray(null);
    gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, clip);
    assert(clip[3] === 1, "missing transform feedback");
    return [(clip[0] + 1) * w / 2, (clip[1] + 1) * h / 2];
  }
  const pixel = new Uint8Array(4);
  function covered(i, j) {
    gl.readPixels(i, j, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    return pixel[0] === 255;
  }
  const results = [];
  for (const span of [5120, 100000, 1000000]) {
    const scale = [span * 1.000001234567 / 32, span * 0.999998765431 / 32];
    const bytes = coarseFixture(fixture, scale, x, y);
    const engine = wasm.rg_engine_new(1 << 24, 8), scratch = wasm.rg_alloc(bytes.length);
    const abi = new Abi(wasm, engine);
    renderer.clear();
    renderer.resetSequence();
    let resident;
    try {
      for (const z of [16, 18, 20, 22]) {
        const res = 2 * cap / (256 * 2 ** z);
        // Place the known world corner at framebuffer coordinates (px, py).
        const bounds = (px, py, vx = x, vy = y) => [
          vx - px * res, vy - py * res, vx + (w - px) * res, vy + (h - py) * res,
        ];
        const row = { z, tileMeters: span, screenErrorPx: 0, stepErrorPx: 0, frozenSteps: 0, panGets: 0, panStrips: 0, panBufferUploads: 0 };
        let prev;
        for (let step = 0; step <= (z === 22 ? 40 : 0); step++) {
          const px = 85.173 - step * 0.5, py = 91.731 + step * 0.5;
          const camera = bounds(px, py), before = uploads;
          const { gets, strips } = submit(wasm, abi, scratch, bytes, ir, renderer, camera, w, h);
          const [tile] = renderer.pagedScenes;
          assert(renderer.pagedScenes.length === 1 && tile.levels[0].ifd === 0, "corner fixture selection changed");
          if (resident) {
            assert(renderer.pool.tex === resident.tex && tile.geometry.vbo === resident.vbo, "resident GL object replaced");
            row.panGets += gets;
            row.panStrips += strips;
            row.panBufferUploads += uploads - before;
          } else {
            assert(gets && strips && uploads > before, "cold query did no work");
            resident = { tex: renderer.pool.tex, vbo: tile.geometry.vbo };
          }
          assert(renderer.draw(camera, w, h, false).scenesDrawn === 1, "corner culled");
          const p = screenVertex(tile, 0);
          row.screenErrorPx = Math.max(row.screenErrorPx, Math.hypot(p[0] - px, p[1] - py));
          if (prev) {
            const sx = prev[0] - p[0], sy = p[1] - prev[1];
            row.stepErrorPx = Math.max(row.stepErrorPx, Math.abs(sx - 0.5), Math.abs(sy - 0.5));
            if (sx <= 0 || sy <= 0) row.frozenSteps++;
          }
          prev = p;
        }
        if (z === 22) {
          // Move exactly 6,000 display pixels east of the last half-pixel step.
          const camera = bounds(85.173 - 20 - 6000, 91.731 + 20);
          const before = uploads;
          const { gets, strips } = submit(wasm, abi, scratch, bytes, ir, renderer, camera, w, h);
          const [tile] = renderer.pagedScenes;
          assert(renderer.pagedScenes.length === 1 && renderer.pool.tex === resident.tex && tile.geometry.vbo === resident.vbo &&
            renderer.draw(camera, w, h, false).scenesDrawn === 1, "6,000 px pan lost the resident tile");
          assert(!gets && !strips && uploads === before, "6,000 px pan fetched or uploaded resident data");
        }
        // For each row-major mesh vertex, aim the camera at its independent
        // GeoTIFF position. Odd rows exercise the adjoining Mercator world copy.
        const tile = renderer.pagedScenes[0], n = tile.cells;
        for (let j = 0; j <= n; j++) {
          for (let i = 0; i <= n; i++) {
            const v = 6 * (j * (n + 1) + i);
            const vx = x + tile.vertices[v + 4] * scale[0] + (j % 2) * 2 * cap;
            const vy = y - tile.vertices[v + 5] * scale[1];
            const px = 17.123 + i / n * 151, py = 12.987 + j / n * 133;
            const draw = renderer.draw(bounds(px, py, vx, vy), w, h, false);
            assert(draw.scenesDrawn === 1, "resident mesh vertex culled");
            const p = screenVertex(tile, j * (n + 1) + i);
            row.screenErrorPx = Math.max(row.screenErrorPx, Math.hypot(p[0] - px, p[1] - py));
          }
        }
        // Magnify the viewport 8x and read its lower-left corner. This resolves
        // 0.009 display pixels even on a 4-subpixel-bit rasterizer. Probe the
        // white tile against the clear color on both sides of each boundary.
        for (const delta of [-0.009, 0.009]) {
          renderer.draw(bounds(85.5 / 8 + delta, 91.5 / 8 + delta), 8 * w, 8 * h, false);
          assert(covered(85, 83) === (delta < 0) && covered(93, 91) === (delta > 0),
            `raster coverage at ${span}m z${z}, phase ${delta}`);
        }
        assert(gl.getError() === gl.NO_ERROR, "GL error during precision probe");
        assert(row.screenErrorPx <= 0.01 && row.stepErrorPx <= 0.01 && !row.frozenSteps &&
          !row.panGets && !row.panStrips && !row.panBufferUploads, JSON.stringify(row));
        results.push(row);
      }
    } finally {
      wasm.rg_free(scratch, bytes.length);
      wasm.rg_engine_free(engine);
    }
  }
  gl.deleteBuffer(feedback);
  renderer.dispose();
  return results;
}

if (typeof process !== "undefined" && import.meta.url === new URL("file://" + process.argv[1]).href) {
  const { chromium } = await import("playwright");
  const base = process.argv[2] ?? "http://127.0.0.1:8787";
  const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  try {
    const page = await browser.newPage();
    await page.goto(base + "/host/expr.js");
    await page.addScriptTag({ content: [coarseFixture, submit, verifyDeepZoom].map(f => f.toString()).join("\n") });
    const report = await page.evaluate(async (base) => {
      const { NativeRenderer } = await import(base + "/host/gl_native.js");
      const { compileFormula } = await import(base + "/host/expr.js");
      const { Abi } = await import(base + "/host/abi.js");
      const { instance } = await WebAssembly.instantiateStreaming(fetch(base + "/wasm/rg_wasm.wasm"));
      const fixture = await (await fetch(base + "/fixtures/seam_3857.tif")).arrayBuffer();
      const canvas = document.createElement("canvas");
      canvas.width = 192;
      canvas.height = 160;
      const gl = canvas.getContext("webgl2", { antialias: false });
      if (!gl) throw Error("WebGL2 unavailable");
      return window.verifyDeepZoom(gl, NativeRenderer, instance.exports, new Uint8Array(fixture), compileFormula("b0", { b0: 0 }), Abi);
    }, base);
    console.table(report);
  } finally {
    await browser.close();
  }
}
