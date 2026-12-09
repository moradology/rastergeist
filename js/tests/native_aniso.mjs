// From the repository root, serve dist/ after scripts/build-pages.sh and run
// node js/tests/native_aniso.mjs http://127.0.0.1:8787 (requires Playwright).
export async function verifyAniso(base) {
  const { NativeRenderer } = await import(base + "/host/gl_native.js");
  const size = 256, half = size / 2;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false });
  const assert = (ok, message) => {
    if (!ok) throw Error(message);
  };
  assert(gl, "WebGL2 unavailable");
  assert(gl.getExtension("OES_texture_float_linear") === null, "float-linear extension enabled");
  function checkGL(label) {
    const error = gl.getError();
    assert(error === gl.NO_ERROR, `${label}: GL error ${error}`);
  }
  function texture(format, w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return tex;
  }
  const lut = Uint8Array.from({ length: 1024 }, (_, i) => i % 4 === 3 ? 255 : i >> 2);
  const tilt = (angle, major, minor = 1) => {
    const t = angle * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    return [c * major, -s * minor, s * major, c * minor];
  };

  // A regular manifest with four vertices and six indices per tile.
  // Every quad uses the same global affine map, including its corner gutters.
  // Vertices are 24 B: offset high.xy, offset low.xy, pixel.xy (rg_plan::MeshVertex).
  const VERTEX_BYTES = 24, VERTEX_FLOATS = VERTEX_BYTES / 4;
  function manifest([a, b, c, d], side, [u, v]) {
    const det = a * d - b * c, cols = size / side, count = cols * cols;
    const vertexBase = 24 + 80 * count, indexBase = vertexBase + 4 * VERTEX_BYTES * count;
    const bytes = new Uint8Array(indexBase + 12 * count), view = new DataView(bytes.buffer);
    const word = (offset, value) => view.setUint32(offset, value, true);
    word(0, count);
    word(4, 1);
    word(12, 1);
    word(20, 4 * count);
    for (let id = 0; id < count; id++) {
      const p = 24 + id * 80, tx = id % cols, ty = Math.floor(id / cols);
      word(p, id);
      word(p + 8, tx);
      word(p + 12, ty);
      word(p + 16, side);
      word(p + 20, side);
      word(p + 40, id * 4);
      word(p + 44, 4);
      word(p + 48, id * 6);
      word(p + 52, 6);
      word(p + 76, 1);
      const verts = new Float32Array(bytes.buffer, vertexBase + id * 4 * VERTEX_BYTES, 4 * VERTEX_FLOATS);
      const xs = [], ys = [];
      for (let k = 0; k < 4; k++) {
        const x = (k % 2) * side, y = (k >> 1) * side;
        const du = tx * side + x - u, dv = ty * side + y - v;
        const wx = (d * du - b * dv) / det, wy = (a * dv - c * du) / det;
        xs.push(wx);
        ys.push(wy);
        const hx = Math.fround(wx), hy = Math.fround(wy);
        verts.set([hx, hy, wx - hx, wy - hy, x, y], k * VERTEX_FLOATS);
      }
      const box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
      box.forEach((n, i) => view.setFloat32(p + 56 + 4 * i, n, true));
      new Uint16Array(bytes.buffer, indexBase + id * 12, 6).set([0, 1, 3, 0, 3, 2]);
    }
    return bytes;
  }

  // The five competition fixtures use the same 12x12 screen-space midpoint
  // reference and 10-source-texel exterior margin as anisotropy_bench.mjs.
  const tau = 2 * Math.PI;
  const chirp = (x, y) =>
    Math.max(
      5,
      Math.min(
        250,
        127.5 +
          55 * Math.sin(tau * (.28 * x + .09 * y)) + 45 * Math.sin(tau * (.07 * x - .31 * y)) +
          20 * Math.cos(tau * .41 * (x + y)),
      ),
    );
  const land = (x, y) => 175 + 50 * Math.sin(tau * .27 * x) * Math.cos(tau * .23 * y);
  function field(sample) {
    const data = new Float32Array(size * size * 2);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const value = sample(x, y), i = 2 * (y * size + x);
        data[i] = value ?? 1e6; // poison makes any invalid contribution visible
        data[i + 1] = +(value != null);
      }
    }
    return data;
  }
  // R32UI strip ABI: a valid texel is its binary32 bits XOR 0x7f800000, nodata is 0.
  const bits = new Uint32Array(new Float32Array([0]).buffer);
  const word = (value, valid) => {
    if (!valid) return 0;
    new Float32Array(bits.buffer)[0] = value;
    return (bits[0] ^ 0x7f800000) >>> 0;
  };
  const wave = field(chirp), checker = field((x, y) => (x + y) % 2 ? 230 : 25);
  const coast = field((x, y) => {
    const dx = x - half, dy = y - half;
    return dx * dx + dy * dy < 38 * 38 || (Math.abs(.7 * dx - .7 * dy) < 8 && dx > 0) ||
        (x >= 60 && x < 64 && y >= 170 && y < 174)
      ? null
      : land(x, y);
  });
  // Each draw uses the public manifest/upload path. Poison controls also write
  // the unarrived interior directly, preserving exactly the published frontier.
  function render(
    data,
    J,
    {
      side = size,
      ready = size,
      focus = [half, half],
      offset = 0,
      poison,
      finiteProbe = false,
      filtered = true,
      timed = false,
    } = {},
  ) {
    // RGBA8 cannot represent NaN. For stress cases, flag a non-finite scalar
    // before the production shader turns it into an integer palette index.
    const shaderSource = gl.shaderSource;
    let probes = 0, textureBytes = 0, renderer;
    try {
      if (finiteProbe) {
        gl.shaderSource = function (shader, source) {
          const marker = "int index =";
          if (source.includes(marker)) {
            source = source.replace(
              marker,
              "if (isnan(value) || isinf(value)) { color = vec4(1,0,1,1); return; }\n  " + marker,
            );
            probes++;
          }
          shaderSource.call(gl, shader, source);
        };
      }
      renderer = new NativeRenderer(gl, (format, w, h) => {
        assert(format === gl.RGBA8 || format === gl.R32UI, "unexpected texture format");
        textureBytes += w * h * 4;
        return texture(format, w, h);
      });
    } finally {
      if (finiteProbe) gl.shaderSource = shaderSource;
    }
    try {
      assert(!finiteProbe || probes === 1, "finite-value probe was not installed");
      renderer.layer("test", "b0");
      renderer.style(0, 255, filtered, lut);
      const raw = manifest(J, side, focus);
      const v3 = new Uint8Array(12 + raw.byteLength);
      const v3dv = new DataView(v3.buffer);
      v3dv.setUint32(0, 0x52474d33, true);
      v3dv.setUint32(4, 1, true);
      v3dv.setUint32(8, 0, true);
      v3.set(raw, 12);
      renderer.manifest(v3);
      for (const t of renderer.visible) {
        const rows = Math.max(0, Math.min(side, ready - t.ty * side));
        if (!rows) continue;
        const strip = new Uint32Array(rows * side);
        for (let y = 0; y < rows; y++) {
          for (let x = 0; x < side; x++) {
            const i = 2 * ((y + t.ty * side) * size + t.tx * side + x);
            strip[y * side + x] = word(data[i], data[i + 1]);
          }
        }
        const id = t.ty * (size / side) + t.tx;
        renderer.upload([0, id, 0, t.tx, t.ty, 0, rows, side, side, 3], strip);
        if (poison !== undefined && rows < side) {
          const tail = new Uint32Array(side * (side - rows)).fill(word(poison, true));
          gl.bindTexture(gl.TEXTURE_2D, t.tex);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 1, rows + 1, side, side - rows, gl.RED_INTEGER, gl.UNSIGNED_INT, tail);
        }
      }
      if (ready === size) renderer.commit();
      const tileBytes = renderer.visible.length * 4 * (side + 2) ** 2;
      const overheadPct = 100 * (textureBytes - lut.byteLength - tileBytes) / tileBytes;
      // The scene's merged geometry: every tile's four vertices and six 16-bit indices.
      assert(
        overheadPct === 0 && renderer.bytes === tileBytes + (4 * VERTEX_BYTES + 6 * 2) * renderer.visible.length,
        `unexpected allocation: ${textureBytes} texture bytes, ${renderer.bytes} resident bytes`,
      );
      const bounds = [offset - half, offset - half, offset + half, offset + half];
      const draw = () => renderer.draw(bounds, size, size, false);
      draw();
      const pixels = new Uint8Array(4 * size * size);
      gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      if (finiteProbe) {
        for (let i = 0; i < pixels.length; i += 4) {
          assert(pixels[i] !== 255 || pixels[i + 1] !== 0, `non-finite scalar at ${i / 4}`);
        }
      }
      let drawMs;
      if (timed) {
        // Median of three 30-draw batches. The readback fences actual GL work.
        const fence = new Uint8Array(4), batches = [];
        const finish = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, fence);
        for (let i = 0; i < 4; i++) draw();
        finish();
        for (let batch = 0; batch < 3; batch++) {
          const start = performance.now();
          for (let i = 0; i < 30; i++) draw();
          finish();
          batches.push((performance.now() - start) / 30);
        }
        drawMs = batches.sort((a, b) => a - b)[1];
      }
      return { pixels, overheadPct, drawMs };
    } finally {
      renderer.dispose();
      checkGL("render/readback/dispose");
    }
  }

  function bilinear(data, u, v, ready) {
    const ix = Math.floor(u - .5), iy = Math.floor(v - .5);
    const fx = u - .5 - ix, fy = v - .5 - iy;
    let sum = 0, weight = 0;
    for (let dy = 0; dy <= 1; dy++) {
      const y = iy + dy;
      if (y < 0 || y >= ready) continue;
      for (let dx = 0; dx <= 1; dx++) {
        const x = ix + dx, i = 2 * (y * size + x);
        if (x < 0 || x >= size || !data[i + 1]) continue;
        const w = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
        sum += data[i] * w;
        weight += w;
      }
    }
    return weight ? sum / weight : NaN;
  }
  const isBG = (p, i) => p[i] === 11 && p[i + 1] === 15 && p[i + 2] === 23;
  function measure(
    data,
    J,
    { pixels, overheadPct, drawMs },
    { ready = size, focus = [half, half], offset = 0, ss = 12, nearest, region = () => true } = {},
  ) {
    const [a, b, c, d] = J, shifts = [];
    for (let y = 0; y < ss; y++) {
      for (let x = 0; x < ss; x++) {
        const dx = (x + .5) / ss - .5, dy = (y + .5) / ss - .5;
        shifts.push([a * dx + b * dy, c * dx + d * dy]);
      }
    }
    let samples = 0, invalid = 0, dilation = 0, erosion = 0, sq = 0, baseSq = 0, maxError = 0;
    if (nearest) {
      for (let i = 0; i < pixels.length; i += 4) {
        if (isBG(nearest.pixels, i) && !isBG(pixels, i)) erosion++;
        if (!isBG(nearest.pixels, i) && isBG(pixels, i)) dilation++;
      }
    }
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const dx = x + .5 + offset - half, dy = y + .5 + offset - half;
        const u = focus[0] + a * dx + b * dy, v = focus[1] + c * dx + d * dy;
        if (Math.min(u, v, size - u, size - v) <= 10 || !region(u, v)) continue;
        const own = 2 * (Math.floor(v) * size + Math.floor(u)), i = 4 * (y * size + x);
        const cpuInvalid = v >= ready || !data[own + 1];
        const gpuInvalid = nearest ? isBG(nearest.pixels, i) : cpuInvalid;
        if (gpuInvalid) {
          invalid++;
          if (!nearest && !isBG(pixels, i)) erosion++;
          continue;
        }
        if (!nearest && isBG(pixels, i)) dilation++;
        // The ideal affine and rasterized quad can straddle a texel edge.
        // Compare colors only where both own data, as in the competition oracle.
        if (cpuInvalid) continue;
        let integral = 0, count = 0;
        for (const [du, dv] of shifts) {
          const val = bilinear(data, u + du, v + dv, ready);
          if (Number.isFinite(val)) {
            integral += val;
            count++;
          }
        }
        const ref = Math.trunc(count ? integral / count : data[own]);
        const error = pixels[i] - ref;
        sq += error * error;
        baseSq += (Math.trunc(bilinear(data, u, v, ready)) - ref) ** 2;
        maxError = Math.max(maxError, Math.abs(error));
        samples++;
      }
    }
    assert(samples > 0, "empty valid-pixel control");
    assert(!dilation && !erosion, `nodata dilation=${dilation}, erosion=${erosion}`);
    const rmse = Math.sqrt(sq / samples), baseRMSE = Math.sqrt(baseSq / samples);
    const db = (error) => error ? 20 * Math.log10(255 / error) : null; // null = exact
    return {
      samples,
      invalid,
      drawMs,
      rmse,
      maxError,
      psnr: db(rmse),
      bilinearPSNR: db(baseRMSE),
      nodataDilation: dilation,
      nodataErosion: erosion,
      vramOverheadPct: overheadPct,
    };
  }

  const results = {}, polar = tilt(58, 4.8), long = tilt(58, 6.5);
  for (
    const [name, data, J, floor, options] of [
      ["polar_chirp_4_8x", wave, polar, 54.5],
      ["polar_checker_4_8x", checker, polar, 46],
      ["minified_0_55x_coast", coast, tilt(22, 1 / .55, 1 / .55), 50],
      ["midstream_polar_128", wave, polar, 54.5, { ready: 128 }],
      ["polar_coast_6_5x", coast, long, 51],
    ]
  ) {
    const nearest = render(data, J, { ...options, filtered: false });
    const m = measure(data, J, render(data, J, { ...options, timed: true }), { ...options, nearest });
    assert((m.psnr ?? Infinity) >= floor, `${name}: ${m.psnr} dB below ${floor}`);
    results[name] = m;
  }
  for (
    const [name, J] of [
      ["tilt75_12x", tilt(75, 12)],
      ["minified_0_25x", tilt(22, 4, 4)],
      ["near_parallel", [4, 3.999, 1, 1.001]],
    ]
  ) {
    const frame = render(wave, J), probe = render(wave, J, { finiteProbe: true });
    assert(frame.pixels.every((v, i) => v === probe.pixels[i]), `${name}: finite probe changed output`);
    const m = measure(wave, J, frame, { ss: 32 });
    assert(
      m.samples > 1000 && m.bilinearPSNR !== null && (m.psnr ?? Infinity) - m.bilinearPSNR > 20,
      `${name}: ${JSON.stringify(m)}`,
    );
    results[name] = m;
  }

  const mosaic = render(wave, polar, { side: 128 });
  // Perpendicular distance to each projected seam, in framebuffer pixels.
  const seamDistance = (u, v) =>
    Math.min(
      Math.abs(u - half) / Math.hypot(...polar.slice(0, 2)),
      Math.abs(v - half) / Math.hypot(...polar.slice(2)),
    );
  const seam = measure(wave, polar, mosaic, { region: (u, v) => seamDistance(u, v) <= 4 });
  const interior = measure(wave, polar, mosaic, { region: (u, v) => seamDistance(u, v) > 4 });
  assert(
    seam.samples > 500 && seam.rmse <= interior.rmse + 1.75 && seam.rmse < 2.25 && seam.maxError <= 24,
    `mosaic seam/interior RMSE: ${seam.rmse}/${interior.rmse}`,
  );
  results.mosaic = { seam, interior };

  const island = field((x, y) => x === half && y === half ? 192.5 : null);
  const fjord = field((x, y) => x === half && y >= half - 6 ? null : land(x, y));
  for (const [name, data] of [["island", island], ["fjord", fjord]]) {
    results[name] = [];
    for (const phase of [.2, .5, .8]) {
      const opts = {
        focus: [half + phase, half + phase],
        offset: -.5,
        ss: 32,
        region: (u, v) => Math.abs(u - half) <= 4 && Math.abs(v - half) <= 96,
      };
      const frame = render(data, long, opts), nearest = render(data, long, { ...opts, filtered: false });
      const center = 4 * (half * size + half);
      assert(
        name === "island" ? frame.pixels[center] === 192 : isBG(frame.pixels, center),
        `${name}: center`,
      );
      const m = measure(data, long, frame, { ...opts, nearest });
      assert(
        m.invalid > 0 && (name === "island" ? m.maxError === 0 : m.rmse < 1.5),
        `${name} phase ${phase}: ${JSON.stringify(m)}`,
      );
      results[name].push(m);
    }
  }

  results.frontiers = [];
  for (const ready of [1, 127, 255]) {
    const opts = { focus: [half + .5, ready - .5], offset: -.5, ready };
    const J = [1, 0, 0, 6.5];
    const clean = render(wave, J, opts).pixels, poisoned = render(wave, J, { ...opts, poison: 1e6 }).pixels;
    assert(clean.every((v, i) => v === poisoned[i]), `sentinel leaked at ready=${ready}`);
    const released = wave.slice();
    for (let x = 0; x < size; x++) released[2 * (ready * size + x)] = 1e6;
    const control = render(released, J, { ...opts, ready: ready + 1 }).pixels;
    let exposed = 0;
    for (let x = 8; x < size - 8; x++) {
      const i = 4 * (half * size + x);
      if (control[i] !== clean[i]) exposed++;
      assert(!isBG(clean, i), "arrived frontier row missing");
      assert(isBG(clean, 4 * ((half + 1) * size + x)), "unarrived row visible");
    }
    assert(exposed > 200, `released sentinel missed the footprint at ready=${ready}`);
    results.frontiers.push({ ready, differingBytes: 0, changedAfterRelease: exposed });
  }

  // Pin the center column in source space. Changing scale across a full image
  // would also measure texture translation, which can dwarf the filter change.
  let abs = 0, compared = 0;
  for (const phase of [.1, .35, .6, .85]) {
    const opts = { focus: [half + phase, half + .37], offset: -.5 };
    const frames = [1.04, 1.06].map((sigma) => render(wave, tilt(31, sigma, .82), opts).pixels);
    for (let y = 8; y < size - 8; y++) {
      const i = 4 * (y * size + half);
      assert(frames.every((p) => !isBG(p, i)), "empty threshold sample");
      abs += Math.abs(frames[0][i] - frames[1][i]);
      compared++;
    }
  }
  results.threshold = { samples: compared, meanAbsLSB: abs / compared };
  assert(abs / compared <= 1, `threshold mean absolute difference: ${abs / compared} LSB`);
  checkGL("suite");
  return results;
}

if (typeof process !== "undefined" && import.meta.url === new URL("file://" + process.argv[1]).href) {
  let browser;
  try {
    const { chromium } = await import("playwright");
    const base = (process.argv[2] ?? "http://127.0.0.1:8787").replace(/\/$/, "");
    browser = await chromium.launch({
      args: [
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--disable-gl-extensions=GL_OES_texture_float_linear",
      ],
    });
    const page = await browser.newPage();
    await page.goto(base + "/host/expr.js");
    console.log(JSON.stringify(await page.evaluate(verifyAniso, base), null, 2));
  } catch (e) {
    console.error(JSON.stringify({ error: e.message }));
    process.exitCode = 1;
  } finally {
    await browser?.close();
  }
}
