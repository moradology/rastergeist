// Standalone worker context only. One screen-space grid for the entire mosaic,
// independent of source resolution, tile boundaries and number of scenes.
import { withPackState } from "./gl_scope.js";

export function sampleSize(width, height, availableBytes = Infinity) {
  // RGBA8 attachment and pack buffer. Never evict display data to take a sample.
  const side = Math.min(256, Math.floor(Math.sqrt(Math.max(0, availableBytes) / 8)));
  if (!side) throw Error("No GPU space for viewport sample");
  const scale = Math.min(1, side / Math.max(width, height));
  return [width, height].map(n => Math.max(1, Math.round(n * scale)));
}

export function sampleBins(values, { vmin, vmax }) {
  const bins = Array(64).fill(0);
  const span = vmax - vmin;
  const bin = v => Math.max(0, Math.min(63, Math.floor(64 * (v - vmin) / span)));
  if (!(span > 0) || !Number.isFinite(span)) {
    for (const v of values) bins[bin(v)]++;
    return bins;
  }
  // summarizeGrid retains sorted finite samples. Search using the original
  // predicate: solving for a threshold can round a boundary the other way.
  let start = 0;
  for (let i = 0; i < 63; i++) {
    let lo = start, hi = values.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (bin(values[mid]) <= i) lo = mid + 1;
      else hi = mid;
    }
    bins[i] = lo - start;
    start = lo;
  }
  bins[63] = values.length - start;
  return bins;
}

// Packed little-endian float bits. NaN is background, infinity is covered nodata.
export function summarizeGrid(bytes, width, height, style) {
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const samples = new Float32Array(width * height);
  let valid = 0, invalid = 0, mean = 0, m2 = 0;
  for (let i = 0; i < data.byteLength; i += 4) {
    const v = data.getFloat32(i, true);
    if (Number.isNaN(v)) continue;
    if (!Number.isFinite(v)) { invalid++; continue; }
    samples[valid++] = v;
    const delta = v - mean;
    mean += delta / valid;
    m2 += delta * (v - mean);
  }
  const values = samples.subarray(0, valid).sort();
  const percentile = p => {
    const rank = (valid - 1) * p, i = Math.floor(rank);
    return values[i] + (rank - i) * (values[Math.ceil(rank)] - values[i]);
  };
  return { values, sketch: {
    sampleWidth: width, sampleHeight: height, valid, invalid,
    min: values[0] ?? NaN, max: values[valid - 1] ?? NaN,
    mean: valid ? mean : NaN, stddev: Math.sqrt(m2 / valid),
    p2: percentile(.02), p50: percentile(.5), p98: percentile(.98), bins: sampleBins(values, style),
  } };
}

// The persistent grid claims front to back, including covered nodata.
// Single-pass grids draw back to front so even a nodata fragment from the first scene
// overwrites lower coverage. Use the same mesh, raw expressions and page tables
// as display, but no LUT, mesh overlay, pan cache or display telemetry.
export function drawGrid(renderer, bounds, w, h, accumulate = false) {
  const { gl, passContext, pagedScenes, frame } = renderer;
  const [x0, y0, x1, y1] = bounds;
  const { draws, instances, scenesDrawn } = frame;
  const pass = renderer.dataPass();
  gl.viewport(0, 0, w, h);
  gl.disable(gl.SCISSOR_TEST);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
  const dither = gl.isEnabled(gl.DITHER);
  gl.disable(gl.DITHER);
  if (accumulate) renderer.beginClaims("sample", false);
  else {
    gl.disable(gl.STENCIL_TEST);
    gl.clearBufferfv(gl.COLOR, 0, [1, 1, 1, 1]);
  }
  passContext.beginFrame({ scale: [2 / (x1 - x0), 2 / (y1 - y0)], viewport: [0, 0, w, h], sampleGrid: true });
  try {
    for (let i = 0; i < pagedScenes.length; i++) {
      renderer._drawSceneCopies(pagedScenes[accumulate ? i : pagedScenes.length - 1 - i], pass, pass, (x0 + x1) / 2, (y0 + y1) / 2, bounds, 0);
    }
  } finally {
    if (dither) gl.enable(gl.DITHER);
    gl.disable(gl.STENCIL_TEST);
    passContext.endFrame();
    gl.bindVertexArray(null);
    Object.assign(frame, { draws, instances, scenesDrawn });
  }
}

function checkSampleError(gl, stage) {
  const error = gl.getError();
  if (error !== gl.NO_ERROR) throw Error(`Viewport sample ${stage} failed (GL error 0x${error.toString(16)})`);
}

// Queue the transfer into a pack buffer. Never wait for the GPU in a frame,
// and release the temporary resources even if a camera message wins the race.
export async function readGrid(renderer, bounds, w, h, signal) {
  if (signal.aborted || !renderer.drawsPaged) return null;
  const { gl } = renderer;
  // Discard errors left by earlier display work before starting this pass.
  for (let i = 0; i < 16 && gl.getError() !== gl.NO_ERROR; i++) {}
  const fbo = gl.createFramebuffer(), color = gl.createRenderbuffer(), buffer = gl.createBuffer();
  let fence;
  const size = w * h * 4;
  // Cancellation must release the reservation before a replacement submit plans.
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    if (fence) gl.deleteSync(fence);
    gl.deleteBuffer(buffer);
    gl.deleteFramebuffer(fbo);
    gl.deleteRenderbuffer(color);
    renderer.accountFixed(-2 * size);
  };
  renderer.accountFixed(2 * size);
  signal.addEventListener("abort", release, { once: true });
  try {
    if (!fbo || !color || !buffer) throw Error("Could not allocate viewport sample");
    const dither = gl.isEnabled(gl.DITHER);
    try {
      gl.disable(gl.DITHER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.bindRenderbuffer(gl.RENDERBUFFER, color);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, color);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error("Incomplete viewport sample");
      drawGrid(renderer, bounds, w, h);
      withPackState(gl, { packBuffer: buffer, alignment: 4, rowLength: 0, skipRows: 0, skipPixels: 0 }, () => {
        gl.bufferData(gl.PIXEL_PACK_BUFFER, size, gl.STREAM_READ);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      });
      checkSampleError(gl, "draw/readPixels");
      fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      if (dither) gl.enable(gl.DITHER);
    }
    const deadline = performance.now() + 5000;
    while (fence && !signal.aborted && !gl.isContextLost() && performance.now() < deadline) {
      const status = gl.clientWaitSync(fence, 0, 0);
      if (status === gl.WAIT_FAILED) break;
      if (status !== gl.TIMEOUT_EXPIRED) {
        const bytes = new Uint8Array(size);
        withPackState(gl, { packBuffer: buffer }, () => gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, bytes));
        checkSampleError(gl, "getBufferSubData");
        return gl.isContextLost() ? null : bytes;
      }
      await new Promise(resolve => setTimeout(resolve, 4));
    }
    return null;
  } finally {
    signal.removeEventListener("abort", release);
    release();
  }
}
