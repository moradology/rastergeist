// Run against js/demo/server.mjs with: node js/tests/native_raster.mjs
import { runBrowser } from "./native_stage3.mjs";

export function checkRaster(gl, NativeRenderer) {
  const tex = (format, w, h) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return t;
  };
  const renderer = new NativeRenderer(gl, tex);
  // R32UI words: finite binary32 bits XOR 0x7f800000, 0 = nodata.
  const encode = (v) => (new Uint32Array(Float32Array.of(v).buffer)[0] ^ 0x7f800000) >>> 0;
  // Scene 0 is offscreen. Scene 1 must paint its fine nodata over its overview.
  renderer.layer("mosaic", "b0");
  renderer.setScenes(["offscreen", "bottom", "upper"]);
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) lut.set([i, i, i, 255], 4 * i);
  renderer.style(0, 255, false, lut);

  // The upper edge oscillates across x=4.5 within one typical GL subpixel.
  // An 8-bit snapped rasterizer sees a vertical edge all eight rows.
  const xs = [4.5007, 4.4993, 4.5007];
  const indices = [0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4];
  const records = [];
  for (const scene of [1, 2]) {
    for (const ifd of [1, 0]) {
      const w = scene === 1 ? 8 : 4;
      const vertices = [];
      for (let row = 0; row < 3; row++) {
        vertices.push(scene === 1 ? 0 : xs[row], row * 4, 0, 8 - row * 4,
                      scene === 1 ? 8 : 7.5, row * 4, w, 8 - row * 4);
      }
      records.push({ scene, ifd, w, h: 8, vertices, indices });
    }
  }
  function manifest(records) {
    const header = 32, stride = 84;
    const vertexBase = header + records.length * stride;
    const nv = records.reduce((n, r) => n + r.vertices.length / 4, 0);
    const ni = records.reduce((n, r) => n + r.indices.length, 0);
    // 24 B df64 vertices: [off_hi.xy, off_lo.xy, px.uv].
    const indexBase = vertexBase + 24 * nv;
    const bytes = new Uint8Array(indexBase + ni * 2);
    const view = new DataView(bytes.buffer);
    const word = (offset, value) => view.setUint32(offset, value, true);
    [0x52474d32, 2, records.length, 1, 0, 1, 0, nv]
      .forEach((x, i) => word(i * 4, x));
    let vp = 0, ip = 0;
    records.forEach(({ scene, ifd, w, h, vertices, indices, origin = [0, 0], tx = 0 }, id) => {
      const p = header + id * stride;
      [id, ifd, tx, 0, w, h].forEach((x, i) => word(p + i * 4, x));
      origin.forEach((x, i) => view.setFloat64(p + 24 + i * 8, x, true));
      [vp, vertices.length / 4, ip, indices.length]
        .forEach((x, i) => word(p + 40 + i * 4, x));
      const xs = vertices.filter((_, i) => i % 4 === 0);
      const ys = vertices.filter((_, i) => i % 4 === 1);
      [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]
        .forEach((x, i) => view.setFloat32(p + 56 + i * 4, x, true));
      // High bit: an irregular mesh with its own indices.
      [ifd, 0x80000001, scene].forEach((x, i) => word(p + 72 + i * 4, x));
      const out = new Float32Array(bytes.buffer, vertexBase + 24 * vp, 1.5 * vertices.length);
      for (let v = 0; v < vertices.length / 4; v++) {
        const [x, y, u, t] = vertices.slice(4 * v, 4 * v + 4), hx = Math.fround(x), hy = Math.fround(y);
        out.set([hx, hy, x - hx, y - hy, u, t], 6 * v);
      }
      new Uint16Array(bytes.buffer, indexBase + 2 * ip, indices.length).set(indices);
      vp += vertices.length / 4;
      ip += indices.length;
    });
    renderer.manifest(bytes);
  }
  manifest(records);
  records.forEach(({ scene, ifd, w }, id) => {
    const values = new Uint32Array(w * 8);
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < w; x++) {
        const valid = ifd || (scene === 1 ? x !== 0 : y !== 2);
        values[y * w + x] = valid ? encode(ifd ? 42 : scene === 1 ? 95 : 160 + y) : 0;
      }
    }
    renderer.upload([0, id, ifd, 0, 0, 0, 8, w, 8, 3], values);
  });
  renderer.commit();
  renderer.draw([0, 0, 8, 8], 8, 8, false);
  const pixels = new Uint8Array(8 * 8 * 4);
  gl.readPixels(0, 0, 8, 8, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  for (let y = 0; y < 8; y++) {
    const half = y < 4 ? 0 : 1, frac = ((y % 4) + .5) / 4;
    const left = xs[half] * (1 - frac) + xs[half + 1] * frac;
    for (let x = 0; x < 8; x++) {
      const row = 7 - y;
      const upper = x + .5 >= left && x + .5 < 7.5 && row !== 2;
      const value = upper ? 160 + row : 95;
      const expected = x === 0 ? [11, 15, 23, 255] : [value, value, value, 255];
      const at = (y * 8 + x) * 4;
      if (expected.some((c, i) => c !== pixels[at + i])) {
        throw Error(`Curved seam (${x},${y}): got ${pixels.slice(at, at + 4)}, expected ${expected}`);
      }
    }
  }
  // The uniform origin of each tile used to round its common edge in opposite
  // directions. Exercise both sides of the half-open decision on a subpixel pan.
  renderer.clear();
  renderer.setScenes(["base", "twins"]);
  const tiles = [[0, 0, 512], [1, 0, 256], [1, 1, 256]].map(([scene, tx, w]) => ({
    scene, tx, w, ifd: 0, h: 1, origin: [(tx + .5) * w, .5],
    vertices: [-w/2, .5, 0, 0, w/2, .5, w, 0, -w/2, -.5, 0, 1, w/2, -.5, w, 1],
    indices: [0, 1, 3, 0, 3, 2],
  }));
  manifest(tiles);
  tiles.forEach(({ scene, tx, w }, id) => {
    const values = new Uint32Array(w).fill(encode(scene ? 160 + tx : 95));
    renderer.upload([0, id, 0, tx, 0, 0, 1, w, 1, 3], values);
  });
  renderer.commit();
  for (const delta of [-.00003, 0, .00003]) {
    const left = 155.5 + delta;
    renderer.draw([left, 0, left + 1024, 1], 1024, 1, false);
    const edge = new Uint8Array(12);
    gl.readPixels(99, 0, 3, 1, gl.RGBA, gl.UNSIGNED_BYTE, edge);
    const expected = [160, delta < 0 ? 160 : 161, 161];
    if (expected.some((c, i) => edge[4 * i] !== c)) {
      throw Error(`Shared tile edge at pan ${delta}: got ${edge}, expected ${expected}`);
    }
  }
  renderer.dispose();
  return { pixels: 64, endpointDeviationPx: .0007, tileEdgeChecks: 9 };
}

if (typeof process !== "undefined" && import.meta.url === new URL("file://" + process.argv[1]).href) {
  await runBrowser(async (worker, canvas, compileFormula, base) => {
    const { NativeRenderer } = await import(base + "/host/gl_native.js");
    canvas.width = 1024;
    canvas.height = 8;
    const gl = canvas.getContext("webgl2", { antialias: false });
    return window.checkRaster(gl, NativeRenderer);
  }, [checkRaster]);
}
