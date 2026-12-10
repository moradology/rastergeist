// Paged single views of the native renderer (js/host/gl_native.js): Manifest v4 execution,
// strip routing into the page pool (./page_pool.js) and the scene pass that draws a whole
// view with one instanced call.
//
// "Rust decides, host executes": the manifest names the pool geometry, every slot, every
// window and the scene mesh. Nothing here sizes, searches or releases on its own account.
import { CAP, WORLD } from "../../geo/mercator.js";
import { BG, MAX_LEVELS } from "./programs.js";
import { V4_CLEAR_LAYER, V4_DROP_PAGES, V4_POOL, readV4 } from "./manifest_codec.js";
import { LUT_UNIT, PAGE_TABLE_UNIT, POOL_UNIT, PagePool, pageTableBytes, poolGeometry } from "./page_pool.js";
import { SceneGeometry } from "./scene_geometry.js";
import { decodeR32ui, meshFromVertices, meshPixel } from "./coverage.js";

const RGBA8_FORMAT = 0, R32UI_FORMAT = 3; // rg_core::PixelFormat strip ABI

/**
 * Point a freshly linked paged pass at its texture units. Samplers of different types may
 * never share a unit at draw time, so this precedes the pass's first draw.
 */
export function initPagedPass(gl, pass) {
  gl.useProgram(pass.p);
  gl.uniform1i(pass.u_pool, POOL_UNIT);
  gl.uniform1i(pass.u_pt, PAGE_TABLE_UNIT);
  if (pass.u_lut) gl.uniform1i(pass.u_lut, LUT_UNIT);
  if (pass.u_bg) gl.uniform3fv(pass.u_bg, BG);
  return pass;
}

// NativeRenderer methods for paged views, installed on its prototype by gl_native.js.
// `this` is the renderer. Its paged state:
//   pool        the PagePool (created with the first Manifest v4; its textures by POOL)
//   paged       the installed scene, or null: mesh, anchor levels and their windows
//   pagedView   whether the installed view is a Manifest v4 view
//   v4          executor counters
export class PagedView {
  /** Whether frames draw a paged scene instead of per-tile textures. */
  get drawsPaged() { return this.pagedView && !this.stale && Boolean(this.paged) && Boolean(this.pool?.geometry); }

  /** Counters of the Manifest v4 executor and the pool (RFC #68 section 5.3). */
  get pagedStats() {
    const pool = this.pool, g = pool?.geometry;
    return {
      ...this.v4, ...(pool?.stats ?? {}),
      pool: g ? { pageSize: 1 << g.pageLog2, atlas: 1 << g.atlasLog2, layers: g.layers, slots: pool.slotCount,
        used: pool.used, parked: pool.parked, rgba: g.rgba } : null,
      pageTable: g ? { windows: pool.windows.length, bytes: pageTableBytes(g) } : null,
    };
  }

  // The scene mesh leaves the GPU (CLEAR_LAYER, a view without a mesh, clear()).
  _dropPagedScene() {
    const scene = this.paged;
    if (!scene) return;
    this.invalidatePan("geometry");
    this.cpuBytes -= scene.mesh.byteLength + scene.vertices.byteLength + scene.indices.byteLength;
    scene.geometry.dispose();
    this.paged = null;
  }

  // Everything paged leaves the GPU: the pool, the page table and the scene mesh.
  releasePaged() {
    this._dropPagedScene();
    this.pool?.release();
    this.pagedView = false;
  }

  // Install a Manifest v4 in one step: the commands in wire order, then the scene. A failure
  // after the first command leaves nothing paged behind (`residencyLost`), since a partially
  // applied stream cannot be rolled back to what the ledger's snapshot describes.
  _installV4(bytes) {
    if (!this.pagedEnabled) throw Error("This renderer was not created with pagedNative: it cannot execute Manifest v4");
    if (this.sceneKeys) throw Error("Manifest v4 does not match the renderer's mosaic mode");
    this.syncDrawable();
    // Parsed and validated before anything changes.
    const plan = readV4(bytes, this.lastSeq);
    if (plan.mosaic || plan.scenes.length > 1) throw Error("Manifest v4 mosaics are not supported by this renderer");
    if (plan.rgba !== this.isRgba) throw Error("Manifest v4 pixel format differs from the layer");
    const record = plan.scenes[0] ?? null;
    if (record && (!record.levels.length || record.levels.length > MAX_LEVELS)) {
      throw Error("Manifest v4 scene lists " + record.levels.length + " levels");
    }
    this.streaming = true;
    this.lastSeq = plan.seq;
    this.v4.manifests++;
    const pool = this.pool ??= new PagePool(this.gl, (delta) => this.accountTiles(delta),
      this.pagedPanChange.bind(this));
    try {
      let i = 0;
      const commands = plan.commands;
      this.v4.commands += commands.length;
      for (; i < commands.length; i++) {
        const op = commands[i][0];
        if (op === V4_CLEAR_LAYER) {
          // Tiles of an earlier per-tile layer, and the scene buffers they leave empty.
          this._clearTiles();
          this.syncGeometry();
          pool.freePages();
          this._dropPagedScene();
        } else if (op === V4_DROP_PAGES) {
          this.invalidatePan("layer");
          pool.freePages();
        } else if (op === V4_POOL) {
          const geometry = poolGeometry(commands[i]);
          if (geometry.rgba !== this.isRgba) throw Error("Manifest v4 pool format differs from the layer");
          this.invalidatePan("pool");
          pool.create(geometry);
        } else {
          break;
        }
      }
      // A first off-raster camera has no scene or page commands. Rust leaves
      // the pool unallocated until a subsequent view actually intersects data.
      if (!pool.geometry && (record || i < commands.length)) throw Error("Manifest v4 names pages before any POOL");
      // The levels route strips and bound each page's rows: MAPs need them.
      if (record) pool.setScene(record.group, record.levels);
      else pool.prefix.clear();
      for (; i < commands.length; i++) pool.execute(commands[i]);
      this._installScene(record);
    } catch (error) {
      this.clear();
      this.residencyLost = true;
      throw error;
    }
    this.pagedView = true;
    this.pagedVersion++;
    this.rowStreaming = plan.rowStreaming;
    this.ifd = record ? record.levels[record.refLevel]?.ifd ?? record.levels[0].ifd : undefined;
    this.underlayIfd = null;
    this.cells = record?.cells ?? 0;
    this.visible = [];
    this.skipped = new Set();
    this.viewSerial++;
    this.settled = false;
    // The manifest was accepted under the layer the renderer now holds.
    this.installedLayer = this.layerKey();
    this.stale = false;
    this.rebuildDrawTiles();
  }

  // The manifest's scene replaces the installed one. An unchanged mesh keeps its buffers;
  // its levels and their windows are always the manifest's.
  _installScene(record) {
    if (!record) {
      this._dropPagedScene();
      return;
    }
    const pool = this.pool, g = pool.geometry, old = this.paged;
    for (const level of record.levels) {
      if (level.window >= 0 && !pool.windows[level.window]) throw Error("Manifest v4 scene names a window no command placed");
    }
    const same = old && old.key === record.key && old.origin[0] === record.origin[0] && old.origin[1] === record.origin[1] &&
      old.vertices.length === record.vertices.length && old.indices.length === record.indices.length;
    const scene = same ? old : {
      key: record.key, origin: record.origin, vertices: record.vertices, indices: record.indices,
      ni: record.indices.length, mesh: meshFromVertices(record.vertices), geometry: old?.geometry ?? null, indexOffset: 0,
    };
    if (!same) {
      this.invalidatePan("geometry");
      // The old mesh leaves the buffers before the new one enters: one exactly fitting upload.
      if (old) {
        old.geometry.remove(old);
        this.cpuBytes -= old.mesh.byteLength + old.vertices.byteLength + old.indices.byteLength;
        this.paged = null;
      }
      const geometry = scene.geometry ?? new SceneGeometry(this.gl, this.origins, (delta) => this.accountTiles(delta));
      try {
        geometry.add(scene);
        geometry.upload();
      } catch (error) {
        geometry.dispose();
        throw error;
      }
      this.cpuBytes += scene.mesh.byteLength + scene.vertices.byteLength + scene.indices.byteLength;
      this.paged = scene;
    }
    Object.assign(scene, { group: record.group, bbox: record.bounds, size: record.size, cells: record.cells,
      refLevel: record.refLevel, levels: record.levels, lodBias: record.lodBias });
    // Level uniforms, finest first (see PAGED_ADDRESSING_GLSL).
    const n = record.levels.length;
    const anchor = new Int32Array(4 * n), map = new Float32Array(4 * n), window = new Int32Array(4 * n);
    record.levels.forEach((level, l) => {
      anchor.set([level.anchor[0], level.anchor[1], level.dims[0], level.dims[1]], 4 * l);
      map.set([level.phase[0], level.phase[1], level.scale[0], level.scale[1]], 4 * l);
      const win = level.window, w = win < 0 ? null : pool.windows[win];
      window.set(w ? [(win & ((1 << g.colsLog2) - 1)) << g.sideLog2, (win >> g.colsLog2) << g.sideLog2, w.ox, w.oy]
        : [-1, 0, 0, 0], 4 * l);
    });
    scene.uniforms = { anchor, map, window, octave: Float32Array.from(record.levels, (l) => l.octave) };
    // A toroidal window can slide with every visible entry still mapped.
    // Its origin is immaterial; a change to the sampling lattice isn't.
    scene.levelKey = record.lodBias + "|" + record.levels.map(({ ifd, dims, anchor, phase, scale, octave, window }) =>
      [ifd, ...dims, ...anchor, ...phase, ...scale, octave, window].join(",")).join(";");
  }

  // A strip of the installed paged view: the pool cuts it at page boundaries.
  _uploadPaged(desc, values) {
    const [, , ifd, tx, ty, start, count, w, h, format] = desc;
    const comps = this.isRgba ? 4 : 1;
    if (format !== (this.isRgba ? RGBA8_FORMAT : R32UI_FORMAT) || values.length !== count * w * comps || !this.pool?.geometry) {
      throw Error("Native strip differs from manifest or row sequence");
    }
    return this.pool.upload(ifd, tx, ty, start, count, w, h, values);
  }

  /** Upload the page-table rows that changed (hosts with an upload phase call this before drawing). */
  flushPages() { return this.pool?.geometry ? this.pool.flush() : 0; }

  // Bind the pool, the page table and the scene's uniforms for `pass`, a paged data program
  // in use. Uniforms are per program: only what changed since its last draw is sent.
  bindPagedPass(pass) {
    const gl = this.gl, scene = this.paged, pool = this.pool, g = pool.geometry;
    if (pass.u_lut) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.lut);
    }
    pool.bind();
    if (pass.sceneVersion !== this.pagedVersion) {
      pass.sceneVersion = this.pagedVersion;
      gl.uniform3i(pass.u_pool_geometry, g.pageLog2, g.atlasLog2, g.sideLog2);
      gl.uniform1i(pass.u_levels, scene.levels.length);
      gl.uniform1i(pass.u_slots, pool.slotCount);
      gl.uniform1i(pass.u_pool_layers, g.layers);
      gl.uniform1fv(pass.u_octave, scene.uniforms.octave);
      gl.uniform1f(pass.u_lod_bias, scene.lodBias);
      gl.uniform4iv(pass.u_level_anchor, scene.uniforms.anchor);
      gl.uniform4fv(pass.u_level_map, scene.uniforms.map);
      gl.uniform4iv(pass.u_level_window, scene.uniforms.window);
    }
    const style = pass.style ??= [];
    const next = [+Boolean(this.bilinear), this.maxTaps, +Boolean(this.discrete), this.ramp?.[0] ?? 0, this.ramp?.[1] ?? 0,
      this.fixedLevel];
    if (next.some((v, i) => !Object.is(v, style[i]))) {
      pass.style = next;
      gl.uniform1i(pass.u_bilinear, next[0]);
      gl.uniform1i(pass.u_max_taps, next[1]);
      if (pass.u_discrete) gl.uniform1i(pass.u_discrete, next[2]);
      if (pass.u_ramp) gl.uniform2f(pass.u_ramp, next[3], next[4]);
      gl.uniform1i(pass.u_fixed_level, next[5]);
    }
  }

  // Uniforms of the standalone paged data pass for a camera span of spanX × spanY.
  _beginPagedPass(pass, spanX, spanY) {
    const gl = this.gl;
    gl.useProgram(pass.p);
    gl.uniform2f(pass.u_scale, 2 / spanX, 2 / spanY);
    if (this.drawsPaged) this.bindPagedPass(pass);
  }

  // Draw the scene at every world copy that meets `cull`, relative to the camera centre
  // (mx, my): one instanced draw whatever the number of tiles, levels or copies.
  _drawPagedScene(pass, dataPass, mx, my, cull) {
    if (!this.drawsPaged) return false;
    const gl = this.gl, origins = this.origins, scene = this.paged;
    const [ox, oy] = scene.origin, [left, bottom, right, top] = scene.bbox;
    origins.begin();
    if (oy + top < cull[1] || oy + bottom > cull[3]) return false;
    const first = Math.ceil((cull[0] - ox - right) / WORLD), last = Math.floor((cull[2] - ox - left) / WORLD);
    if (first > last) return false;
    for (let k = first; k <= last; k++) {
      const dx = ox + k * WORLD - mx, dy = oy - my;
      const hx = Math.fround(dx), hy = Math.fround(dy);
      origins.push(hx, hy, Math.fround(dx - hx), Math.fround(dy - hy));
    }
    origins.bind();
    gl.bindVertexArray(scene.geometry.vao);
    if (pass !== dataPass) {
      // The mesh overlay: the scene's tessellation, every row counted as arrived.
      gl.uniform2f(pass.u_size, scene.size[0], scene.size[1]);
      gl.uniform1f(pass.u_ready, scene.size[1]);
      gl.uniform1f(pass.u_cells, scene.cells);
      gl.uniform3f(pass.u_strip, 0, 0, 0);
    } else {
      this.frame.scenesDrawn++;
    }
    this.drawCopies(scene, origins.run(0), last - first + 1);
    return false;
  }

  // Inspect the exact source value at the finest resident level (or the pinned
  // overview). An arrived nodata texel is an opaque hit with `valid: false`. The texel is
  // read back from the pool (the pool keeps no CPU copy). Null for RGBA8 layers.
  _pagedLookup(x, y) {
    if (!this.drawsPaged || this.isRgba || !(Math.abs(y) < CAP)) return null;
    const scene = this.paged, [left, bottom, right, top] = scene.bbox;
    const ly = y - scene.origin[1];
    if (ly < bottom || ly > top) return null;
    let lx = x - scene.origin[0];
    lx -= Math.round((lx - (left + right) / 2) / WORLD) * WORLD;
    if (lx < left || lx > right) return null;
    const q = meshPixel(scene.mesh, scene.indices, scene.ni, lx, ly);
    if (!q) return null;
    const first = this.fixedLevel >= 0 ? this.fixedLevel : 0;
    const end = this.fixedLevel >= 0 ? Math.min(first + 1, scene.levels.length) : scene.levels.length;
    for (let l = first; l < end; l++) {
      const level = scene.levels[l], f = Math.fround;
      // The shader's float32 arithmetic: phi + s * q, then the integer anchor.
      const at = [0, 1].map((i) => Math.min(level.dims[i] - 1, Math.max(0,
        level.anchor[i] + Math.floor(f(level.phase[i] + f(level.scale[i] * f(q[i])))))));
      const word = this.pool.read(level.ifd, at[0], at[1]);
      if (word === null) continue;
      const value = decodeR32ui(word), [tw, th] = level.tile;
      const tx = Math.floor(at[0] / tw), ty = Math.floor(at[1] / th);
      return { value, valid: !Number.isNaN(value), ifd: level.ifd, tx, ty, col: at[0] - tx * tw, row: at[1] - ty * th };
    }
    return null;
  }
}
