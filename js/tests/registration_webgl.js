// Embedded with the production renderer and Rust oracle in a standalone readback test.
// RG_REGISTRATION_HTML="$PWD/target/registration.html" cargo test -p rg-sim rotated_odd_overview
function checkRegistration({ name, width, height, bounds, manifest, strips, bilinear, reference }) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const gl = canvas.getContext("webgl2", { antialias: false });
  if (!gl) throw Error("WebGL2 context unavailable");

  const renderer = new NativeRenderer(gl, (...args) => createTexture(gl, ...args));
  renderer.manifest(Uint8Array.from(manifest));
  for (const [desc, values] of strips) renderer.upload(desc, Uint32Array.from(values));
  renderer.maxTaps = 1; // Screen Patch oracle uses the bilinear centre sample.
  renderer.fixedLevel = renderer.paged.refLevel;
  const lut = Uint8Array.from({ length: 1024 }, (_, i) => i % 4 === 3 ? 255 : i >> 2);
  renderer.style(0, 1024, bilinear, lut);
  renderer.draw(bounds, width, height, false);
  const frame = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, frame);
  renderer.dispose();
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = 4 * ((height - 1 - y) * width + x);
      const sample = 2 * (y * width + x);
      const expected = reference[sample + 1] ? Math.trunc(reference[sample] * (255 / 1024)) : null;
      const [r, g, b, a] = frame.subarray(i, i + 4);
      const matches = expected === null ? r === 11 && g === 15 && b === 23
        : r === g && g === b && Math.abs(r - expected) <= 1;
      if (!matches || a !== 255) throw Error(`${name} at (${x},${y}): GPU ${[r, g, b, a]}, CPU ${expected}`);
    }
  }
  return `${name} passed ${width * height} pixels`;
}
