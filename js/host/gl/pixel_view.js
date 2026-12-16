// Nonperiodic PixelGrid2D specialization of NativeRenderer.
//
// Reuses the existing paged texture pool, Manifest v4 executor, scene buffers,
// precision helpers, and shader programs without modifying any hot Mercator
// methods in gl_native.js, gl/paged_view.js, or gl/programs.js.
//
// Coordinate contract:
//   - Source pixel-edge coordinates are Y-down: [left, top, right, bottom].
//   - Rust's affine scene builder converts vertices once into the renderer's
//     Y-up display frame: display_x = u, display_y = -v.
//   - PixelRenderer converts camera bounds and cursor coordinates at the
//     boundary, draws a single nonperiodic instance (no WORLD wrapping), and
//     never applies Web Mercator latitude-cap scissoring.

import { NativeRenderer, decodeR32ui, meshPixel } from "../gl_native.js";
import { BG } from "./programs.js";

/** Convert Y-down PixelGrid2D bounds `[left, top, right, bottom]` to Y-up display `[x0, y0, x1, y1]`. */
export function pixelBoundsToDisplay(bounds) {
  return [bounds[0], bounds[3] === 0 ? 0 : -bounds[3], bounds[2], bounds[1] === 0 ? 0 : -bounds[1]];
}

/** Nonperiodic Y-up visibility region for PixelGrid2D bounds `[left, top, right, bottom]` (no CAP, no WORLD). */
export function pixelBoundsRegion(bounds) {
  const [x0, y0, x1, y1] = pixelBoundsToDisplay(bounds);
  const planes = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]];
  const copies = [];
  return (ox, oy, left, right) => {
    copies.length = 0;
    if (ox + right < x0 || ox + left > x1) return copies;
    planes.originX = ox;
    planes[0][2] = ox - x0;
    planes[1][2] = x1 - ox;
    planes[2][2] = oy - y0;
    planes[3][2] = y1 - oy;
    copies.push(planes);
    return copies;
  };
}

export class PixelRenderer extends NativeRenderer {
  isPixelGrid = true;

  constructor(gl, createTexture, caps, ledger, options = {}) {
    super(gl, createTexture, caps, ledger, { ...options, panCache: false });
  }

  // Shade directly into the bound framebuffer without Mercator latitude-cap scissoring.
  drawDirect(bounds, width, height, showMesh, now, paint = true, { accumulate = false, packScalar = false, preview = false, clip = null } = {}) {
    const gl = this.gl;
    const displayBounds = pixelBoundsToDisplay(bounds);
    const [x0, y0, x1, y1] = displayBounds;
    gl.viewport(0, 0, width, height);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(BG[0], BG[1], BG[2], 1);
    if (!accumulate && !preview) gl.clear(gl.COLOR_BUFFER_BIT);

    if (clip) {
      const clipDisplay = pixelBoundsToDisplay(clip);
      const scaleX = width / (x1 - x0);
      const scaleY = height / (y1 - y0);
      const left = Math.max(0, Math.min(width, Math.ceil((clipDisplay[0] - x0) * scaleX - 0.5)));
      const right = Math.max(0, Math.min(width, Math.ceil((clipDisplay[2] - x0) * scaleX - 0.5)));
      const bottomEdge = Math.max(0, Math.min(height, Math.ceil((clipDisplay[1] - y0) * scaleY - 0.5)));
      const topEdge = Math.max(0, Math.min(height, Math.ceil((clipDisplay[3] - y0) * scaleY - 0.5)));
      gl.scissor(left, bottomEdge, Math.max(0, right - left), Math.max(0, topEdge - bottomEdge));
      gl.enable(gl.SCISSOR_TEST);
    }

    let flashing = false;
    const dataPass = this.dataPass();
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    this.drawBounds = displayBounds;

    try {
      for (let i = 0; i < (showMesh ? 2 : 1); i++) {
        const pass = i === 0 ? dataPass : this.overlay;
        this.beginPass(pass, dataPass, x1 - x0, y1 - y0, packScalar);
        if (i === 0) this.passContext.setViewport(0, 0, width, height);
        if (paint) flashing = this.drawScenesInView(pass, dataPass, mx, my, displayBounds, now, false) || flashing;
      }
    } finally {
      this.passContext.endFrame();
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
      gl.disable(gl.SCISSOR_TEST);
    }

    if (paint !== true) return this.finishFrame("floor", 0, bounds, flashing, false);
    this.panStats.fullDraws++;
    this.panStats.shadedPx += width * height;
    return this.finishFrame("direct", width * height, bounds, flashing, false);
  }

  // Draw exactly one nonperiodic camera-relative instance (no WORLD copy loop).
  _drawSceneCopies(scene, pass, dataPass, mx, my, cull, now) {
    const gl = this.gl, origins = this.origins;
    const [ox, oy] = scene.origin, [left, bottom, right, top] = scene.bbox;
    if (ox + right < cull[0] || ox + left > cull[2] || oy + top < cull[1] || oy + bottom > cull[3]) {
      return false;
    }
    origins.begin();
    const dx = ox - mx, dy = oy - my;
    const hx = Math.fround(dx), hy = Math.fround(dy);
    origins.push(hx, hy, Math.fround(dx - hx), Math.fround(dy - hy));
    origins.bind();
    gl.bindVertexArray(scene.geometry.vao);
    let fade = 0, active = pass;
    if (pass !== dataPass) {
      gl.uniform2f(pass.u_size, scene.size[0], scene.size[1]);
      gl.uniform1f(pass.u_ready, scene.size[1]);
      gl.uniform1f(pass.u_cells, scene.cells);
      fade = scene.flash ? Math.max(0, 1 - (now - scene.flash.at) / 300) : 0;
      gl.uniform3f(pass.u_strip, scene.flash?.y ?? 0, scene.flash?.end ?? 0, fade);
    } else {
      if (scene.rawLayer && scene.rawLayer !== this.rawPass.layer) active = this.rawPass.pass(scene.rawLayer);
      if (this.passContext.usePass(active)) {
        this.bindPagedPass(active, scene);
      } else {
        this._bindScene(active, scene);
      }
      this.frame.scenesDrawn++;
    }
    this.drawCopies(scene, origins.run(0), 1, active);
    return fade > 0;
  }

  // Nonperiodic page labels in source pixel coordinates (u, v).
  frameLabels() {
    const labels = [], bounds = this.drawBounds;
    if (this.overview || !bounds || !this.drawsPaged) return labels;
    const emit = (scene, level, page, size) => {
      const center = [page.px, page.py].map((p, i) => {
        const lo = p * size, hi = Math.min(lo + size, level.dims[i]);
        return ((lo + hi) / 2 - level.anchor[i] - level.phase[i]) / level.scale[i];
      });
      const point = meshPixel(scene.mesh, scene.indices, scene.ni, ...center, true);
      if (!point) return;
      const x = point[0] + scene.origin[0], y = point[1] + scene.origin[1];
      if (x < bounds[0] || x > bounds[2] || y < bounds[1] || y > bounds[3]) return;
      const key = [scene.group, level.ifd, page.px, page.py].join("/");
      labels.push({ key, x, y: -y, rows: page.ready, h: page.rows });
    };
    if (this.gpuLayer) {
      for (const scene of this.pagedScenes) {
        const primary = scene.rawLayer?.bindings?.[0];
        const pool = primary ? this.pools.get(primary.poolId) : null;
        if (!pool) continue;
        const size = pool.pageSize;
        for (const page of pool.slots) {
          if (!page || page.win < 0 || !page.ready) continue;
          const l = primary.windows.findIndex((w) => w.window === page.win);
          if (l >= 0) emit(scene, scene.levels[l], page, size);
        }
      }
      return labels;
    }
    const size = this.pool.pageSize;
    for (const page of this.pool.slots) {
      if (!page || page.win < 0 || !page.ready) continue;
      const scene = this.pagedScenes.find((s) => s.group === page.group);
      const level = scene?.levels.find((l) => l.window === page.win);
      if (level) emit(scene, level, page, size);
    }
    return labels;
  }

  // Direct pixel-coordinate lookup at canonical Y-down (u, v) without CAP or WORLD wrap.
  _pagedLookup(u, v) {
    if (!this.drawsPaged || this.stack || (this.isRgba && !this.gpuLayer) || !Number.isFinite(u) || !Number.isFinite(v) || this.gl?.isContextLost?.()) {
      return null;
    }
    const dy = -v;
    let top = null;
    for (const scene of this.pagedScenes) {
      const hit = this._sceneLookup(scene, u, dy);
      if (hit?.valid) return hit;
      top ??= hit;
    }
    return top;
  }

  _sceneLookup(scene, x, y) {
    const [left, bottom, right, top] = scene.bbox;
    const lx = x - scene.origin[0];
    const ly = y - scene.origin[1];
    // Half-open [left, right) in X and (bottom, top] in Y-up display space, matching
    // canonical Y-down [0, width) x [0, height) pixel-edge ownership in Rust.
    if (lx < left || lx >= right || ly <= bottom || ly > top) return null;
    const q = meshPixel(scene.mesh, scene.indices, scene.ni, lx, ly);
    if (!q) return null;
    const first = this.fixedLevel >= 0 ? this.fixedLevel : 0;
    const end = this.fixedLevel >= 0 ? Math.min(first + 1, scene.levels.length) : scene.levels.length;
    for (let l = first; l < end; l++) {
      const level = scene.levels[l], f = Math.fround;
      const at = [0, 1].map((i) => Math.min(level.dims[i] - 1, Math.max(0,
        level.anchor[i] + Math.floor(f(level.phase[i] + f(level.scale[i] * f(q[i])))))));
      const [tw, th] = level.tile;
      const tx = Math.floor(at[0] / tw), ty = Math.floor(at[1] / th);
      const hit = { ifd: level.ifd, tx, ty, col: at[0] - tx * tw, row: at[1] - ty * th };
      if (this.gpuLayer) {
        const bindings = scene.rawLayer.bindings;
        let words;
        if (this.rawCpuMirror) {
          const samples = bindings.map((b) =>
            this.pools.get(b.poolId).rawWord(b.windows[l].ifd, at[0], at[1], 0));
          if (samples.includes(null)) continue;
          words = this.evalLane?.(samples, scene);
        } else {
          if (!bindings.every((b) => this.pools.get(b.poolId).locate(b.windows[l].ifd, at[0], at[1], 0))) continue;
          words = this.residentLane?.(scene.index, l, at[0], at[1]);
        }
        if (!words) return null;
        const valid = words.every(Boolean);
        if (words.length === 1) return { ...hit, valid, value: decodeR32ui(words[0]) };
        const rgb = Array.from(words, decodeR32ui);
        const { min, max, gamma } = scene.rawLayer.stretch;
        const rgba = [0, 0, 0, 0];
        if (valid) {
          for (let i = 0; i < 3; i++) {
            const inv = max[i] > min[i] ? f(1 / f(max[i] - min[i])) : 0;
            let t = Math.min(1, Math.max(0, f(f(rgb[i] - min[i]) * inv)));
            if (Number.isFinite(gamma) && gamma > 0 && Math.abs(gamma - 1) > 1e-6) t = f(Math.pow(t, f(1 / gamma)));
            rgba[i] = Number.isNaN(t) ? 0 : Math.floor(f(f(255 * t) + 0.5));
          }
          rgba[3] = 255;
        }
        return { ...hit, valid, value: NaN, rgb, rgba };
      }
      const word = this.pool.read(level.ifd, at[0], at[1], scene.group);
      if (word === null) continue;
      return { ...hit, value: decodeR32ui(word), valid: word !== 0 };
    }
    return null;
  }
}
