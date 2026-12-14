import { CAP, WORLD } from "../../geo/mercator.js";
import { BG, PAN_COPY_FS, PAN_COPY_VS, program } from "./programs.js";

// GPU pan cache. The settled view lives in an RGBA8 ring texture the size of the
// drawable: view pixel (i, j) is stored at texel ((ox + i) mod W, (oy + j) mod H).
// A pure pan advances (ox, oy) by the integer pixel shift, re-shades only the newly
// exposed edge strips at their wrapped texels, and presents with one full-screen
// quad. texelFetch at integer coordinates copies exactly: no filtering, no blur.
//
// Shifts are integers on an f64 lattice anchored at the last full draw. Each frame
// recomputes its shift from that anchor (residuals never accumulate) and rounds it:
// a moving camera off the lattice by more than PAN_EPS pixels is shown snapped, at
// most half a pixel away, until an exact (settle) draw re-anchors at that camera.
const PAN_EPS = 2 ** -12;

const mod = (a, n) => ((a % n) + n) % n;

// Frames [x0, y0, x1, y1, width, height]: same drawable, same zoom, moved camera.
export function isPan(a, b) {
  if (!a || a[4] !== b[4] || a[5] !== b[5]) return false;
  const sx = a[2] - a[0], sy = a[3] - a[1];
  return Math.abs(b[2] - b[0] - sx) * b[4] <= PAN_EPS * sx && Math.abs(b[3] - b[1] - sy) * b[5] <= PAN_EPS * sy &&
    (a[0] !== b[0] || a[1] !== b[1]);
}

// Reference texel bounds that can contribute to the ring. Inside a triangle q is
// affine in screen space. Bound it over the intersection of the ring and triangle
// boxes, enlarged by one screen pixel for the anisotropic footprint and rounding.
// This runs lazily on a page change, never in the resident pan draw loop.
function sampledRefBounds(scene, pan) {
  const m = scene.mesh, idx = scene.indices, [ox, oy] = scene.origin;
  const [x0, y0, x1, y1] = pan.world;
  const dx = pan.spanX / pan.w, dy = pan.spanY / pan.h;
  const range = [Infinity, Infinity, -Infinity, -Infinity];
  for (let i = 0; i < idx.length; i += 3) {
    const a = 4 * idx[i], b = 4 * idx[i + 1], c = 4 * idx[i + 2];
    const x = m[a], y = m[a + 1], bx = m[b] - x, by = m[b + 1] - y;
    const cx = m[c] - x, cy = m[c + 1] - y, det = bx * cy - by * cx;
    if (!det) continue;
    const left = Math.min(0, bx, cx), right = Math.max(0, bx, cx);
    const bottom = Math.max(Math.min(0, by, cy), y0 - oy - y);
    const top = Math.min(Math.max(0, by, cy), y1 - oy - y);
    if (bottom > top) continue;
    const first = Math.ceil((x0 - ox - x - right) / WORLD);
    const last = Math.floor((x1 - ox - x - left) / WORLD);
    if (first > last) continue;
    // Every copy samples the same triangle. The last copy gives the smallest
    // contributing local x, and the first gives the largest.
    const lo = Math.max(left, x0 - ox - x - last * WORLD);
    const hi = Math.min(right, x1 - ox - x - first * WORLD);
    for (let axis = 0; axis < 2; axis++) {
      const q = m[a + 2 + axis], qb = m[b + 2 + axis] - q, qc = m[c + 2 + axis] - q;
      const sx = (qb * cy - qc * by) / det, sy = (qc * bx - qb * cx) / det;
      const pad = Math.abs(sx * dx) + Math.abs(sy * dy);
      range[axis] = Math.min(range[axis], q + Math.min(lo * sx, hi * sx) + Math.min(bottom * sy, top * sy) - pad);
      range[axis + 2] = Math.max(range[axis + 2], q + Math.max(lo * sx, hi * sx) + Math.max(bottom * sy, top * sy) + pad);
    }
  }
  return range;
}

// NativeRenderer methods for the ring, installed on its prototype by gl_native.js.
// `this` is the renderer; its state lives in `this.pan` and `this.panStats` (see the
// NativeRenderer constructor).
export class PanCache {
  // True when tile `t` paints pixels inside the cached view.
  // Record each window's last revision that changed addressable samples inside
  // the ring. POOL/CLEAR_LAYER and geometry/style changes invalidate separately.
  pagedPanChange(win, px, py, firstRow, endRow, version) {
    const pan = this.pan;
    const pagedReady = this.drawsPaged ||
      (this.installing && this._pagedView && !this.viewportComposite && !this.stale &&
        this.pagedScenes.length > 0 && Boolean(this.pool?.geometry));
    if (!pan?.valid || !pagedReady) return;
    const scene = this.pagedScenes.find(s => s.levels.some(l => l.window === win));
    const level = scene?.levels.find(l => l.window === win);
    if (!level || (this.fixedLevel >= 0 && level !== scene.levels[this.fixedLevel])) return;
    if (pan.sampledWorld !== pan.world || pan.sampledScene !== scene) {
      pan.sampledScene = scene;
      pan.sampledWorld = pan.world;
      pan.sampledRef = sampledRefBounds(scene, pan);
    }
    const r = pan.sampledRef;
    if (r[0] > r[2]) return;
    const size = this.pool.pageSize, x = px * size, y = py * size;
    const low = [x, y + firstRow], high = [x + size, y + endRow];
    for (let i = 0; i < 2; i++) {
      const f = level.scale[i], base = level.anchor[i] + level.phase[i];
      // Include the outer bilinear tap and the edge-clamped owning texel.
      const min = Math.min(level.dims[i] - 1, base + Math.min(f * r[i], f * r[i + 2]) - 1);
      const max = Math.max(0, base + Math.max(f * r[i], f * r[i + 2]) + 1);
      if (min >= high[i] || max < low[i]) return;
    }
    (pan.windowVersions ??= [])[win] = version;
    this.invalidatePan("page");
  }

  // The optional ring yields to memory already assigned by the Rust ledger.
  fitPanBeforeAllocation(delta) {
    if (this.panCacheBytes && this.gpuBytes + delta > this.byteCap) {
      this.panStats.budgetEvictions++;
      this.releasePan("budget");
    }
  }

  pagedSignature() {
    return this.drawsPaged
      ? [...this.pagedScenes.map(s => [s.key,s.group,s.levelKey].join("/")), this.fixedLevel, this.pan.windowVersions].join("|")
      : "v4|";
  }

  // Ring path: re-shade only what the ring lacks, then present it with one quad.
  drawCached(bounds, width, height, showMesh, exact, repaint, moved, now, target) {
    const gl = this.gl, pan = this.pan, stats = this.panStats;
    const shift = this.panMiss(bounds, width, height, showMesh, exact, repaint, moved);
    // A wrapped or diagonal dirty region splits into up to 4 ring pieces. Keep
    // damage-strip retention when the extra draws stay bounded (S * pieces <= 64)
    // and the dirty area is under half the viewport; otherwise re-anchor to <= S draws.
    let miss = shift.miss;
    if (!miss && this.pagedView && this.mosaicClaims) {
      const dx = shift.kx - pan.kx, dy = shift.ky - pan.ky;
      const dirtyPx = Math.abs(dx) * height + Math.abs(dy) * Math.max(0, width - Math.abs(dx));
      const crossed = (old, next, n) => Math.floor(old / n) !== Math.floor(next / n) && mod(old, n) && mod(next, n);
      const sx = dx ? (mod(shift.ky, height) ? 2 : 1) * (crossed(pan.kx, shift.kx, width) ? 2 : 1) : 0;
      const sy = dy ? (mod(shift.kx, width) ? 2 : 1) * (crossed(pan.ky, shift.ky, height) ? 2 : 1) : 0;
      const pieces = sx + sy;
      if (pieces > 1 && (this.pagedScenes.length * pieces > 64 || dirtyPx * 2 >= width * height)) miss = "wrap";
    }
    const rects = [];
    if (miss) {
      // Re-anchor the lattice at the exact camera and shade the whole view.
      const [x0, y0, x1, y1] = bounds;
      Object.assign(pan, { ax0: x0, ay0: y0, ax1: x1, ay1: y1, spanX: x1 - x0, spanY: y1 - y0,
        kx: 0, ky: 0, mesh: showMesh, maxTaps: this.maxTaps, snapped: false });
      const scale = height / (y1 - y0);
      pan.capLo = Math.ceil((-CAP - y0) * scale - 0.5);
      pan.capHi = Math.ceil((CAP - y0) * scale - 0.5);
      rects.push([0, 0, width, height]);
    } else {
      // Columns scrolled in on one side, then rows scrolled in above or below them.
      const dx = shift.kx - pan.kx, dy = shift.ky - pan.ky;
      const cx0 = dx < 0 ? -dx : 0, cx1 = dx > 0 ? width - dx : width;
      if (dx > 0) rects.push([width - dx, 0, width, height]);
      if (dx < 0) rects.push([0, 0, -dx, height]);
      if (dy > 0) rects.push([cx0, height - dy, cx1, height]);
      if (dy < 0) rects.push([cx0, 0, cx1, -dy]);
      pan.kx = shift.kx;
      pan.ky = shift.ky;
      pan.snapped = shift.subpixel;
      if (shift.subpixel) stats.subpixelSnaps++;
    }
    // The camera these pixels show: the anchor shifted by whole pixels. At the anchor
    // it is the requested camera, bit for bit.
    const pw = pan.spanX / width, ph = pan.spanY / height;
    const shiftX = pan.kx ? pan.kx * pan.spanX / width : 0, shiftY = pan.ky ? pan.ky * pan.spanY / height : 0;
    const view = [pan.ax0 + shiftX, pan.ay0 + shiftY, pan.ax1 + shiftX, pan.ay1 + shiftY];
    const mx = (view[0] + view[2]) / 2, my = (view[1] + view[3]) / 2;
    const ox = mod(pan.kx, width), oy = mod(pan.ky, height);
    const capLo = Math.max(0, Math.min(height, pan.capLo - pan.ky));
    const capHi = Math.max(0, Math.min(height, pan.capHi - pan.ky));
    pan.world = view;
    this.drawBounds = view;

    const dataPass = this.dataPass();
    let shaded = 0;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    if (rects.length) {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, pan.fbo);
      gl.enable(gl.SCISSOR_TEST);
      gl.clearColor(BG[0], BG[1], BG[2], 1);
      this.beginPass(dataPass, dataPass, pan.spanX, pan.spanY);
    }
    for (const [rx0, ry0, rx1, ry1] of rects) {
      shaded += (rx1 - rx0) * (ry1 - ry0);
      // View pixel (i, j) lives at ring texel (ox + i, oy + j) mod size, so a view
      // rectangle covers at most four ring pieces. Each piece draws the view with a
      // viewport offset by whole ring sizes.
      for (const py of [oy, oy - height]) {
        for (const px of [ox, ox - width]) {
          const sx0 = Math.max(rx0 + px, 0), sx1 = Math.min(rx1 + px, width);
          const sy0 = Math.max(ry0 + py, 0), sy1 = Math.min(ry1 + py, height);
          if (sx0 >= sx1 || sy0 >= sy1) continue;
          gl.viewport(px, py, width, height);
          this.passContext.setViewport(px, py, width, height);
          gl.scissor(sx0, sy0, sx1 - sx0, sy1 - sy0);
          gl.clear(gl.COLOR_BUFFER_BIT);
          // Shade only the pixel centers inside the display cap.
          const vy0 = Math.max(sy0 - py, capLo), vy1 = Math.min(sy1 - py, capHi);
          if (vy0 >= vy1) continue;
          gl.scissor(sx0, vy0 + py, sx1 - sx0, vy1 - vy0);
          // Cull tiles to this piece (one pixel of slack for float32 bounding boxes).
          const cull = [view[0] + (sx0 - px - 1) * pw, view[1] + (vy0 - 1) * ph,
            view[0] + (sx1 - px + 1) * pw, view[1] + (vy1 + 1) * ph];
          const claim = this.pagedView && this.mosaicClaims;
          if (claim) this.beginClaims("ring");
          try {
            this.drawScenesInView(dataPass, dataPass, mx, my, cull, now);
          } finally {
            if (claim) gl.disable(gl.STENCIL_TEST);
          }
        }
      }
    }

    if (rects.length) this.passContext.endFrame();

    // Present: one full-screen quad, integer texel fetches with wrap-around.
    const copy = pan.copy;
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(null);
    gl.useProgram(copy.p);
    gl.uniform1i(copy.u_ring, 0);
    gl.uniform2i(copy.u_ring_origin, ox, oy);
    gl.uniform2i(copy.u_ring_size, width, height);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, pan.tex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // Never leave the ring bound to a sampler while it is a render target.
    gl.bindTexture(gl.TEXTURE_2D, null);

    let flashing = false;
    if (showMesh && capHi > capLo) {
      gl.scissor(0, capLo, width, capHi - capLo);
      gl.enable(gl.SCISSOR_TEST);
      this.beginPass(this.overlay, dataPass, pan.spanX, pan.spanY);
      try {
        flashing = this.drawScenesInView(this.overlay, dataPass, mx, my, view, now);
      } finally {
        this.passContext.endFrame();
      }
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);

    pan.valid = true;
    pan.reason = null;
    pan.last = miss ? "full" : "pan";
    pan.signature = this.pagedSignature();
    stats.shadedPx += shaded;
    if (miss) {
      stats.fullDraws++;
      stats.misses[miss] = (stats.misses[miss] ?? 0) + 1;
    } else {
      stats.panBlits++;
      stats.panPx += width * height;
      stats.panShadedPx += shaded;
    }
    this.frame.miss = miss;
    return this.finishFrame(miss ? "full" : "pan", shaded, view, flashing, pan.snapped);
  }

  // Whole-pixel ring shift to `bounds`: { kx, ky, subpixel } (the view's offset from
  // the anchor, and whether the request lies off that lattice), or { miss } with the
  // reason the frame re-shades the whole view.
  panMiss(bounds, width, height, showMesh, exact, repaint, moved) {
    const pan = this.pan;
    if (!pan.valid) return { miss: pan.reason ?? "invalid" };
    if (this.pagedView && this.pagedSignature() !== pan.signature) return { miss: "pages" };
    if (showMesh !== pan.mesh) return { miss: "meshOverlay" };
    if (this.maxTaps !== pan.maxTaps) return { miss: "quality" };
    const [x0, y0, x1, y1] = bounds;
    // Same zoom: the spans may differ by at most PAN_EPS pixels across the view.
    if (!(Math.abs(x1 - x0 - pan.spanX) * width <= PAN_EPS * pan.spanX &&
          Math.abs(y1 - y0 - pan.spanY) * height <= PAN_EPS * pan.spanY)) return { miss: "zoom" };
    // Shift measured from the anchor every frame, never accumulated, then snapped to
    // whole pixels: the ring is never resampled and the offset stays below half a pixel.
    const fx = (x0 - pan.ax0) * width / pan.spanX, fy = (y0 - pan.ay0) * height / pan.spanY;
    if (!Number.isFinite(fx) || !Number.isFinite(fy)) return { miss: "invalid" };
    const kx = Math.round(fx), ky = Math.round(fy);
    const shiftX = kx ? kx * pan.spanX / width : 0, shiftY = ky ? ky * pan.spanY / height : 0;
    const viewX0 = pan.ax0 + shiftX, viewY0 = pan.ay0 + shiftY;
    const viewX1 = pan.ax1 + shiftX, viewY1 = pan.ay1 + shiftY;
    const exactMatch = viewX0 === x0 && viewY0 === y0 && viewX1 === x1 && viewY1 === y1;
    const subpixel = !exactMatch;
    // Settling or exact readback requires bit-identical bounds (zero tolerance at any zoom).
    if (exact && !exactMatch) return { miss: "settle" };
    if (Math.abs(kx - pan.kx) >= width || Math.abs(ky - pan.ky) >= height) return { miss: "jump" };
    // Polar-cap row parity: verify the translated cap scissor matches the direct
    // cap formula for the displayed bounds (half-pixel ties near +/-CAP can differ by 1 row).
    const tCapLo = Math.max(0, Math.min(height, pan.capLo - ky));
    const tCapHi = Math.max(0, Math.min(height, pan.capHi - ky));
    const scale = height / (viewY1 - viewY0);
    const dCapLo = Math.max(0, Math.min(height, Math.ceil((-CAP - viewY0) * scale - 0.5)));
    const dCapHi = Math.max(0, Math.min(height, Math.ceil((CAP - viewY0) * scale - 0.5)));
    if (tCapLo !== dCapLo || tCapHi !== dCapHi) return { miss: "cap" };
    // An unchanged camera re-presents the ring (label refresh, idle frame, readback)
    // unless the host asked for a repaint, which also keeps the frame-time governor's
    // samples real. Any camera move, even below half a pixel, shifts the ring.
    if (!moved && repaint) return { miss: "repaint" };
    return { kx, ky, subpixel };
  }

  // Mark the ring stale: the next frame re-shades the whole view.
  invalidatePan(reason) {
    const pan = this.pan;
    if (!pan?.valid) return;
    pan.valid = false;
    pan.reason = reason;
    this.panStats.invalidations++;
  }

  // Free the ring: budget pressure, background trim, resize, clear, context loss or dispose.
  releasePan(reason) {
    const pan = this.pan, gl = this.gl;
    if (!pan) return;
    this.invalidatePan(reason);
    // Ring bookkeeping resets whether or not a ring exists: only a resize re-arms, and
    // nothing sampled for the old ring (a scene mesh, its bounds, window revisions) outlives it.
    pan.rearm = reason === "resize";
    pan.sampledScene = pan.sampledRef = pan.sampledWorld = null;
    pan.windowVersions = pan.signature = null;
    pan.reason = reason;
    if (!pan.tex && !pan.fbo) return;
    if (pan.stencil) gl.deleteRenderbuffer(pan.stencil);
    pan.stencil = null;
    if (pan.fbo) gl.deleteFramebuffer(pan.fbo);
    if (pan.tex) {
      gl.deleteTexture(pan.tex);
      this.account(-pan.bytes);
    }
    pan.fbo = pan.tex = null;
    pan.bytes = pan.w = pan.h = 0;
    pan.snapped = false;
  }

  get panCacheBytes() { return this.pan?.bytes ?? 0; }

  // Reserve the ring for a settled view (default: its last drawn size), so the first
  // pan frame shifts it instead of allocating. Only into free budget: tiles always win.
  reservePan(width = this.pan?.previous?.[4], height = this.pan?.previous?.[5]) {
    const pan = this.pan;
    if (!pan?.enabled || pan.failed || pan.tex || !this.drawsData || !(width > 0 && height > 0) ||
        this.gl.isContextLost?.()) return;
    const target = this.gl.getParameter(this.gl.DRAW_FRAMEBUFFER_BINDING) ?? null;
    if (this.ensurePan(width, height, target)) return;
    this.gl.bindFramebuffer(this.gl.DRAW_FRAMEBUFFER, target === pan.fbo ? null : target);
  }

  // Allocate the ring at the drawable size. Returns null when it is ready, else the
  // reason this frame bypasses it. The ring never displaces tiles: it is allocated
  // only into budget the resident tiles leave free, and only for a renderer with data.
  ensurePan(width, height, target) {
    const pan = this.pan, gl = this.gl;
    const claims = !!(this.pagedView && this.mosaicClaims);
    if (pan.tex && pan.w === width && pan.h === height && !!pan.stencil === claims) return null;
    // Only a ring that exists is replaced: a first allocation that fails must not re-arm.
    if (pan.tex || pan.fbo) this.releasePan("resize");
    // A renderer with nothing to draw (never installed, cleared, stale layer) gets no new ring.
    if (!this.drawsData) return "empty";
    const bytes = width * height * (claims ? 8 : 4);
    if (!(width > 0 && height > 0) || Math.max(width, height) > (this.capabilities?.maxTextureSize ?? Infinity)) {
      return "size";
    }
    if (this.gpuBytes + bytes > this.byteCap) return "budget";
    try {
      pan.copy ??= program(gl, PAN_COPY_FS, PAN_COPY_VS);
      gl.activeTexture(gl.TEXTURE0);
      pan.tex = this.texture(gl.RGBA8, width, height);
      pan.bytes = bytes;
      pan.w = width;
      pan.h = height;
      this.account(bytes);
      pan.fbo = gl.createFramebuffer();
      if (!pan.fbo) throw Error("Cannot allocate pan cache framebuffer");
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, pan.fbo);
      gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pan.tex, 0);
      if (claims) {
        pan.stencil = gl.createRenderbuffer();
        if (!pan.stencil) throw Error("Cannot allocate mosaic claim stencil");
        gl.bindRenderbuffer(gl.RENDERBUFFER, pan.stencil);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH24_STENCIL8, width, height);
        gl.framebufferRenderbuffer(gl.DRAW_FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, pan.stencil);
        gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      }
      if (gl.checkFramebufferStatus(gl.DRAW_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        throw Error("Incomplete pan cache framebuffer");
      }
      return null;
    } catch {
      // Permanent for this renderer: frames keep drawing the legacy way.
      this.releasePan("failed");
      if (pan.copy) gl.deleteProgram(pan.copy.p);
      pan.copy = null;
      pan.failed = "failed";
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target);
      return "failed";
    }
  }

  // The worker's numeric `proof` counters. panSavedRatio is the fraction of presented
  // view pixels, over every frame, that the data pass did not have to shade.
  panTelemetry() {
    const s = this.panStats;
    return {
      panBlits: s.panBlits,
      fullDraws: s.fullDraws,
      panSavedRatio: s.viewPx ? 1 - s.shadedPx / s.viewPx : 0,
      panCacheBytes: this.pan.bytes,
      panInvalidations: s.invalidations,
      panBudgetEvictions: s.budgetEvictions,
      panSubpixelSnaps: s.subpixelSnaps,
    };
  }
}

// `proof` pan counters for a worker without a renderer.
export const PAN_TELEMETRY_IDLE = Object.freeze({ panBlits: 0, fullDraws: 0, panSavedRatio: 0, panCacheBytes: 0,
  panInvalidations: 0, panBudgetEvictions: 0, panSubpixelSnaps: 0 });
