// Run against js/demo/server.mjs with: node js/tests/native_raster.mjs
import { runBrowser } from "./native_stage3.mjs";
import { encodeV4, V4 } from "./paged_harness.mjs";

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

  // GL snaps vertices to a subpixel grid (OpenGL ES 3.0 §3.6.1 fixes only that
  // exactly one of two polygons sharing an edge owns a centre on it). Pixel
  // centres within one subpixel step of an edge may legitimately go either way;
  // everything else, and the absence of cracks, is asserted exactly.
  const band = 2 ** -gl.getParameter(gl.SUBPIXEL_BITS);
  const indices = [0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4];
  let seq = 1;
  function manifest(records) {
    const commands = [], scenes = [];
    let window = 0, slot = 0;
    // The manifest lists upper scenes first and each scene's levels finest first.
    for (const group of [...new Set(records.map(r => r.scene))].reverse()) {
      const members = records.filter(r => r.scene === group), levels = [];
      for (const ifd of [...new Set(members.map(r => r.ifd))].sort((a, b) => a - b)) {
        const tiles = members.filter(r => r.ifd === ifd), {w, h} = tiles[0];
        const width = Math.max(...tiles.map(r => (1 + (r.tx ?? 0)) * w));
        levels.push({ ifd, dims: [width, h], tile: [w, h], anchor: [0, 0], phase: [0, 0],
          scale: [1, 1], octave: ifd, window });
        commands.push([V4.WIN, window | ifd << 16, group, 0, 0]);
        for (let x = 0; x < Math.ceil(width / 16); x++) commands.push([V4.MAP, window, x, 0, slot++]);
        window++;
      }
      const vertices = [], indices = [], xs = [], ys = [];
      for (const tile of members.filter(r => r.ifd === 0)) {
        const first = vertices.length / 6, [ox, oy] = tile.origin ?? [0, 0];
        for (let v = 0; v < tile.vertices.length; v += 4) {
          const [dx, dy, u, t] = tile.vertices.slice(v, v + 4);
          const x = dx + ox, y = dy + oy, hiX = Math.fround(x), hiY = Math.fround(y);
          vertices.push(hiX, hiY, x - hiX, y - hiY, u + (tile.tx ?? 0) * tile.w, t);
          xs.push(x); ys.push(y);
        }
        indices.push(...tile.indices.map(i => i + first));
      }
      scenes.push({ index: group, group, key: seq, origin: [0, 0], size: levels[0].dims, cells: 1, levels,
        bounds: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], vertices, indices });
    }
    commands.unshift([V4.POOL, 4, slot, 5 | 1 << 16, Math.ceil(window / 2)]);
    renderer.manifest(encodeV4({seq: seq++, flags: 1 | V4.FLAG_ROW_STREAMING, commands, scenes}));
  }

  // Scene 0 is offscreen. Scene 1 must paint its fine nodata over its overview.
  // The upper scene's right edge sits at 7.25, clear of every pixel centre.
  const RIGHT = 7.25;
  function curvedSeam(xs, tolerance) {
    renderer.clear();
    renderer.setScenes(["offscreen", "bottom", "upper"]);
    const records = [];
    for (const scene of [1, 2]) {
      for (const ifd of [1, 0]) {
        const w = scene === 1 ? 8 : 4;
        const vertices = [];
        for (let row = 0; row < 3; row++) {
          vertices.push(scene === 1 ? 0 : xs[row], row * 4, 0, 8 - row * 4,
                        scene === 1 ? 8 : RIGHT, row * 4, w, 8 - row * 4);
        }
        records.push({ scene, ifd, w, h: 8, vertices, indices });
      }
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
      renderer.upload([0, id, ifd, 0, 0, 0, 8, w, 8, 3, scene], values);
    });
    renderer.commit();
    renderer.draw([0, 0, 8, 8], 8, 8, false);
    const pixels = new Uint8Array(8 * 8 * 4);
    gl.readPixels(0, 0, 8, 8, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    let banded = 0;
    for (let y = 0; y < 8; y++) {
      const half = y < 4 ? 0 : 1, frac = ((y % 4) + .5) / 4;
      const left = xs[half] * (1 - frac) + xs[half + 1] * frac;
      for (let x = 0; x < 8; x++) {
        const row = 7 - y, at = (y * 8 + x) * 4;
        const got = pixels.slice(at, at + 4);
        const inside = x + .5 >= left && x + .5 < RIGHT;
        // Upper nodata (row 2) reveals the bottom scene, never its own overview (42).
        const upperValue = row !== 2 ? 160 + row : 95;
        let allowed;
        if (x === 0) {
          allowed = [[11, 15, 23]];
        } else if (Math.abs(x + .5 - left) <= tolerance) {
          allowed = [[upperValue, upperValue, upperValue], [95, 95, 95]];
          banded++;
        } else {
          const v = inside ? upperValue : 95;
          allowed = [[v, v, v]];
        }
        if (got[3] !== 255 || !allowed.some((rgb) => rgb.every((c, i) => c === got[i]))) {
          throw Error(`Curved seam ${xs} (${x},${y}): got ${got}, expected one of ${JSON.stringify(allowed)}`);
        }
      }
    }
    return banded;
  }
  // Oscillates across x=4.5 by 0.0007 px: inside one subpixel, so column 4 is banded.
  const bandedPixels = curvedSeam([4.5007, 4.4993, 4.5007], band);
  // Same topology but every sampled edge is >= 0.1 px from a centre: fully strict.
  curvedSeam([4.9, 4.1, 4.9], 0);

  // Two twins share an edge at screen x = 100.5 - delta. Clear of the snapping
  // band, ownership is exact; inside it, either twin may own pixel 100 but the
  // base (95) must never show through: that would be a crack.
  const tiles = [[0, 0, 512], [1, 0, 256], [1, 1, 256]].map(([scene, tx, w]) => ({
    scene, tx, w, ifd: 0, h: 1, origin: [(tx + .5) * w, .5],
    vertices: [-w/2, .5, 0, 0, w/2, .5, w, 0, -w/2, -.5, 0, 1, w/2, -.5, w, 1],
    indices: [0, 1, 3, 0, 3, 2],
  }));
  function edgeScene(subset) {
    renderer.clear();
    renderer.setScenes(["base", "twins"]);
    manifest(subset);
    subset.forEach(({ scene, tx, w }, id) => {
      const values = new Uint32Array(w).fill(encode(scene ? 160 + tx : 95));
      renderer.upload([0, id, 0, tx, 0, 0, 1, w, 1, 3, scene], values);
    });
    renderer.commit();
  }
  function readEdge(delta) {
    const left = 155.5 + delta;
    renderer.draw([left, 0, left + 1024, 1], 1024, 1, false);
    const edge = new Uint8Array(12);
    gl.readPixels(99, 0, 3, 1, gl.RGBA, gl.UNSIGNED_BYTE, edge);
    return [edge[0], edge[4], edge[8]];
  }
  edgeScene(tiles);
  let edgeChecks = 0;
  for (const delta of [-.125, -.00003, 0, .00003, .125]) {
    const got = readEdge(delta);
    const strict = Math.abs(delta) > band;
    const ok = got[0] === 160 && got[2] === 161 && (strict
      ? got[1] === (delta < 0 ? 160 : 161)
      : got[1] === 160 || got[1] === 161);
    if (!ok) {
      throw Error(`Shared tile edge at pan ${delta}: got ${got}, expected [160, ${
        strict ? (delta < 0 ? 160 : 161) : "160|161 (never 95)"}, 161]`);
    }
    edgeChecks += 3;
  }
  // Painter order can hide double coverage, so draw each twin alone over the
  // base at the exact tie: exactly one of them may cover pixel 100.
  const owners = [1, 2].filter((twin) => {
    edgeScene([tiles[0], tiles[twin]]);
    return readEdge(0)[1] !== 95;
  });
  if (owners.length !== 1) {
    throw Error(`Shared edge tie covered by ${owners.length} twins, expected exactly 1`);
  }
  renderer.dispose();
  return { pixels: 128, bandedPixels, subpixelBits: Math.log2(1 / band), tileEdgeChecks: edgeChecks, tieOwners: owners.length };
}

if (typeof process !== "undefined" && import.meta.url === new URL("file://" + process.argv[1]).href) {
  await runBrowser(async (worker, canvas, compileFormula, base) => {
    const { NativeRenderer } = await import(base + "/host/gl_native.js");
    canvas.width = 1024;
    canvas.height = 8;
    const gl = canvas.getContext("webgl2", { antialias: false });
    return window.checkRaster(gl, NativeRenderer);
  }, [checkRaster, encodeV4], { V4 });
}
