// Paged single views of the native renderer (js/host/gl_native.js): Manifest v4 execution,
// strip routing into the page pool (./page_pool.js) and the scene pass that draws a whole
// view with one instanced call.
//
// "Rust decides, host executes": the manifest names the pool geometry, every slot, every
// window and the scene mesh. Nothing here sizes, searches or releases on its own account.
import { stackRanks } from "./stack.js";
import { CAP, WORLD } from "../../geo/mercator.js";
import { BG, MAX_LEVELS } from "./programs.js";
import { V4_CLEAR_LAYER, V4_DROP_PAGES, V4_FLAG_COMPOSITE, V4_FREE_POOL, V4_POOL, readV4 } from "./manifest_codec.js";
import { LUT_UNIT, PAGE_TABLE_UNIT, POOL_UNIT, PagePool, poolBytes, pageTableBytes, poolGeometry } from "./page_pool.js";
import { RawPass } from "./raw_pass.js";
import { SceneGeometry, sceneGeometryBytes } from "./scene_geometry.js";
import { decodeR32ui, meshFromVertices, meshPixel, meshRectMeets } from "./coverage.js";

const RGBA8_FORMAT = 0, R32UI_FORMAT = 3; // rg_core::PixelFormat strip ABI

/** Centralized installation availability state for NativeRenderer. */
export const RENDERER_STATE = Object.freeze({
  EMPTY: "empty",
  INSTALLING: "installing",
  INSTALLED: "installed",
  RESIDENCY_LOST: "residencyLost",
  DISPOSED: "disposed",
});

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
//   availability  RENDERER_STATE: empty | installing | installed | residencyLost | disposed
//   pool          the PagePool (created with the first Manifest v4; its textures by POOL)
//   paged         the installed scene, or null: mesh, anchor levels and their windows
//   _pagedView    whether the installed view is a Manifest v4 view
//   v4            executor counters
export class PagedView {
  /** Whether frames have a resident Manifest v4 paged scene ready to draw. */
  get drawsPaged() {
    return this.availability === RENDERER_STATE.INSTALLED && this._pagedView && !this.viewportComposite &&
      !this.stale && this.pagedScenes.length > 0 && Boolean(this.pool?.geometry);
  }

  /** Total used GPU page slots across pool 0 and all raw band pools (mapped + parked). */
  get usedPages() {
    let total = 0;
    for (const p of this.pools.values()) total += p.used;
    return total;
  }

  /** Counters of the Manifest v4 executor and the pool (RFC #68 section 5.3). */
  get pagedStats() {
    const pool = this.pool, g = pool?.geometry;
    const stats = {...this.v4};
    // Sum per-format slot costs across evaluated and raw band pools. Parked
    // pages still occupy memory but are reclaimable for the next viewport.
    let mappedBytes = 0, residentBytes = 0;
    for (const p of this.pools.values()) {
      if (p.geometry && p.slotCount) {
        const slotBytes = poolBytes(p.geometry) / p.slotCount;
        residentBytes += p.used * slotBytes;
        mappedBytes += (p.used - p.parked) * slotBytes;
      }
      for (const [k,n] of Object.entries(p.stats)) stats[k] = (stats[k] ?? 0) + n;
    }
    return {
      ...stats,
      usedPages: this.usedPages, mappedBytes, residentBytes,
      bandPools: Array.from(this.pools, ([id,p]) => ({id,format:p.geometry?.format,
        storageBytes:p.geometry ? poolBytes(p.geometry) : 0, cpuSampleBytes:p.sampleBytes})).filter(p=>p.id),
      pool: g ? { pageSize: 1 << g.pageLog2, atlas: 1 << g.atlasLog2, layers: g.layers, slots: pool.slotCount,
        used: pool.used, parked: pool.parked, rgba: g.rgba } : null,
      pageTable: g ? { windows: pool.windows.length, bytes: pageTableBytes(g) } : null,
    };
  }

  // The scene mesh leaves the GPU (CLEAR_LAYER, a view without a mesh, clear()).
  _dropPagedScene() {
    for (const scene of this.pagedScenes) this._releaseScene(scene);
    this.pagedScenes = [];
    this.paged = null;
  }

  _releaseScene(scene) {
    this.invalidatePan("geometry");
    this.cpuBytes -= scene.mesh.byteLength + scene.vertices.byteLength + scene.indices.byteLength;
    scene.geometry.dispose();
  }

  // Free the installed geometry the manifest does not draw again, and list what each of its
  // scenes reuses. It runs before anything is allocated, so old geometry is never held beside
  // the storage that replaces it: the planner budgets only the entering view.
  _retainScenes(plan) {
    const byExact = new Map(), byGroup = new Map(), consumed = new Set();
    for (const scene of this.pagedScenes) {
      byExact.set(`${scene.group}:${scene.index}`, scene);
      if (!byGroup.has(scene.group)) byGroup.set(scene.group, scene);
    }
    const reused = plan.scenes.map(record => {
      let old = byExact.get(`${record.group}:${record.index}`);
      if (!old && !plan.stack) old = byGroup.get(record.group);
      if (!old || consumed.has(old) || old.key !== record.key ||
        old.origin[0] !== record.origin[0] || old.origin[1] !== record.origin[1] ||
        old.vertices.length !== record.vertices.length || old.indices.length !== record.indices.length) return undefined;
      consumed.add(old);
      return old;
    });
    for (const old of this.pagedScenes) if (!consumed.has(old)) this._releaseScene(old);
    this.pagedScenes = this.pagedScenes.filter(scene => consumed.has(scene));
    if (!consumed.has(this.paged)) this.paged = null;
    return reused;
  }

  // Everything paged leaves the GPU: the pool, the page table and the scene mesh.
  _releasePool(pool) {
    for (const [k,n] of Object.entries(pool.stats)) this.v4[k] = (this.v4[k] ?? 0) + n;
    pool.release();
  }

  releasePaged() {
    this._dropPagedScene();
    for (const pool of this.pools.values()) this._releasePool(pool);
    this.pools.clear();
    this.pool = null;
    this.gpuLayer = null;
    this._pagedView = false;
    this.stack = null;
    if (this.availability === RENDERER_STATE.INSTALLED && !this.viewportComposite) {
      this._setAvailability(RENDERER_STATE.EMPTY);
    }
  }

  // Install a Manifest v4 in one step: the commands in wire order, then the scene. A failure
  // after the first command leaves nothing paged behind (`residencyLost`), since a partially
  // applied stream cannot be rolled back to what the ledger's snapshot describes.
  *_installV4(bytes) {
    if (this.disposed) throw Error("Renderer is disposed");
    if (this.installing) throw Error("Manifest installation already in progress");
    if (!this.pagedEnabled) throw Error("This renderer was not created with pagedNative: it cannot execute Manifest v4");
    this.syncDrawable();
    // Parsed and validated before anything changes.
    const plan = readV4(bytes, this.lastSeq);
    if (!plan.mosaic && plan.scenes.length > 1) throw Error("Multiple scenes require a mosaic manifest");
    if ((plan.gpuLayer ? Boolean(plan.gpuLayer.stretch) : plan.rgba) !== this.isRgba) throw Error("Manifest v4 pixel format differs from the layer");
    const record = plan.scenes[0] ?? null;
    for (const record of plan.scenes) if (!record.levels.length || record.levels.length > MAX_LEVELS) {
      throw Error("Manifest v4 scene lists " + record.levels.length + " levels");
    }
    if (this.gl.isContextLost?.()) {
      this.clear();
      this._setAvailability(RENDERER_STATE.RESIDENCY_LOST);
      throw Error("WebGL2 context lost during manifest install");
    }
    const gen = this._installGen = (this._installGen | 0) + 1;
    this._setAvailability(RENDERER_STATE.INSTALLING);
    if (!this.overview) {
      this.releasePublishedOverview();
      this.releaseViewportComposite();
    }
    if (bytes.length >= 32 && new DataView(bytes.buffer, bytes.byteOffset, 32).getUint32(8, true) & V4_FLAG_COMPOSITE) {
      this.sceneKeys = null;
    }
    this.streaming = true;
    this.lastSeq = plan.seq;
    this.v4.manifests++;
    let completed = false;
    try {
      const layer = plan.gpuLayer;
      const physical = new Map(), bindings = new Map();
      for (const scene of plan.scenes) {
        scene.rawLayer = plan.sceneLayers?.get(scene.index) ?? layer;
        for (const b of scene.rawLayer?.bindings ?? []) {
          bindings.set(b.poolId, b);
          const levels = scene.levels.map((level, l) => ({ ...level, ...b.windows[l] }));
          let groups = physical.get(b.poolId);
          if (!groups) {
            groups = [{ group: 0, levels: [] }];
            physical.set(b.poolId, groups);
          }
          const existing = groups[0].levels;
          for (const lvl of levels) {
            const idx = existing.findIndex(e => e.ifd === lvl.ifd);
            if (idx < 0) existing.push(lvl);
            else if (existing[idx].window < 0 && lvl.window >= 0) existing[idx] = lvl;
          }
        }
      }
      this.rawBindings = bindings;
      const configure = (id,pool) => pool.setScenes(id ? physical.get(id) ?? [] : plan.scenes);
      for (const [id, pool] of this.pools) configure(id, pool);
      this.v4.commands += plan.commands.length;
      let reused = null;
      for (const [i, cmd] of plan.commands.entries()) {
        const id = cmd[0] >>> 8, op = cmd[0] & 255;
        let pool = this.pools.get(id);
        if (op === V4_FREE_POOL) {
          if (pool) this._releasePool(pool);
          this.pools.delete(id);
          this.invalidatePan("pool");
        } else if (op === V4_CLEAR_LAYER || op === V4_DROP_PAGES) {
          pool?.freePages();
          this.invalidatePan("layer");
          if (op === V4_CLEAR_LAYER) {
            this._dropPagedScene();
            reused = null;
          }
        } else if (op === V4_POOL) {
          const geometry = poolGeometry(cmd);
          if (!id && geometry.rgba !== this.isRgba) throw Error("Manifest v4 pool format differs from the layer");
          if (!pool) {
            const changed = id ? () => this.invalidatePan("page") : this.pagedPanChange.bind(this);
            pool = new PagePool(this.gl, delta => this.accountTiles(delta), changed, delta => { this.cpuBytes += delta; },
              delta => { if (delta > 0) this.fitPanBeforeAllocation(delta); this.accountFixed(delta); },
              { rawCpuMirror: this.rawCpuMirror });
            pool.privateUnpack = this.privateUnpack;
            this.pools.set(id, pool);
          }
          this.invalidatePan("pool");
          reused ??= this._retainScenes(plan);
          this.fitPanBeforeAllocation(poolBytes(geometry) + pageTableBytes(geometry) - pool.bytes);
          pool.create(geometry);
          configure(id, pool);
          yield;
          if (this._installGen !== gen || this.availability !== RENDERER_STATE.INSTALLING) return;
          if (this.gl.isContextLost?.()) throw Error("WebGL2 context lost during manifest install");
        } else {
          if (!pool?.geometry) throw Error("Manifest v4 names pages before any POOL");
          pool.execute([op, ...cmd.slice(1)]);
          if ((i & 63) === 63) {
            yield;
            if (this._installGen !== gen || this.availability !== RENDERER_STATE.INSTALLING) return;
            if (this.gl.isContextLost?.()) throw Error("WebGL2 context lost during manifest install");
          }
        }
      }
      this.pool = this.pools.get(record?.rawLayer?.bindings[0].poolId ?? layer?.bindings[0].poolId ?? 0) ?? null;
      if (record && !this.pool) throw Error("Manifest v4 names pages before any POOL");
      // The primary layer is the first drawn scene's, the one `paged` and dataPass() use: the
      // first wire layer can belong to a scene the manifest culled, with another arity.
      const primary = record?.rawLayer ?? layer;
      this.gpuLayer = primary;
      if (primary && record) {
        this.invalidatePan("layer");
        this.enableRaw();
        this.rawPass.install(primary, plan.scenes.map(s => s.rawLayer).filter(Boolean));
      }
      // GPU composite stacks may reference the same physical group multiple times (different logical indices).
      const keyOf = scene => plan.stack ? `${scene.group}:${scene.index}` : scene.group;
      const keys = new Set(plan.scenes.map(keyOf));
      if (keys.size !== plan.scenes.length) throw Error("Duplicate scene binding in Manifest v4");
      reused ??= this._retainScenes(plan);
      const ordered = [];
      for (let i = 0; i < plan.scenes.length; i++) {
        const old = reused[i];
        const scene = this._installScene(plan.scenes[i], old);
        ordered.push(scene);
        if (old !== scene) this.pagedScenes.push(scene);
        if (ordered.length < plan.scenes.length) {
          yield;
          if (this._installGen !== gen || this.availability !== RENDERER_STATE.INSTALLING) return;
          if (this.gl.isContextLost?.()) throw Error("WebGL2 context lost during manifest install");
        }
      }
      if (this.gl.isContextLost?.()) throw Error("WebGL2 context lost during manifest install");
      this.pagedScenes = ordered;
      this.paged = ordered[0] ?? null;
      if (this.stack?.op !== plan.stack?.op || this.stack?.q !== plan.stack?.q) this.invalidatePan("layer");
      this.stack = plan.stack ? {
        ...plan.stack,
        ranks: stackRanks(plan.stack.op, plan.stack.q),
        windows: Int32Array.from(ordered.flatMap(scene => Array.from(scene.uniforms.window.subarray(0, 4)))),
      } : null;
      this.mosaicClaims = plan.mosaic && !this.stack;
      this.installedSceneKeys = this.sceneKeys;
      this._pagedView = true;
      this.pagedVersion++;
      this.rowStreaming = plan.rowStreaming;
      this.ifd = record ? record.levels[record.refLevel]?.ifd ?? record.levels[0].ifd : undefined;
      this.cells = record?.cells ?? 0;
      this.viewSerial++;
      this.settled = false;
      // The manifest was accepted under the layer the renderer now holds.
      this.installedLayer = this.layerKey();
      this.stale = false;
      this._setAvailability(RENDERER_STATE.INSTALLED);
      completed = true;
    } catch (error) {
      if (this._installGen === gen && !this.disposed) {
        if (this.overview) this.cancelOverview(); else this.clear();
        this._setAvailability(RENDERER_STATE.RESIDENCY_LOST);
      }
      throw error;
    } finally {
      if (!completed && this._installGen === gen && !this.disposed && this.availability === RENDERER_STATE.INSTALLING) {
        if (this.overview) this.cancelOverview(); else this.clear();
        this._setAvailability(RENDERER_STATE.RESIDENCY_LOST);
      }
    }
  }

  // Install one scene. `old` is the installed scene with the same mesh, whose buffers it
  // keeps; its levels and their windows are always the manifest's.
  _installScene(record, old) {
    const pool = record.rawLayer ? this.pools.get(record.rawLayer.bindings[0].poolId) : this.pool, g = pool.geometry;
    for (const level of record.levels) {
      if (level.window >= 0 && !pool.windows[level.window]) throw Error("Manifest v4 scene names a window no command placed");
    }
    const scene = old ?? {
      key: record.key, origin: record.origin, vertices: record.vertices, indices: record.indices,
      ni: record.indices.length, mesh: meshFromVertices(record.vertices), indexOffset: 0,
    };
    if (!old) {
      this.invalidatePan("geometry");
      const geometry = scene.geometry ?? new SceneGeometry(this.gl, this.origins, (delta) => this.accountTiles(delta));
      try {
        geometry.add(scene);
        this.fitPanBeforeAllocation(sceneGeometryBytes(geometry.vertices, geometry.indices) - geometry.bytes);
        geometry.upload();
      } catch (error) {
        geometry.dispose();
        throw error;
      }
      this.cpuBytes += scene.mesh.byteLength + scene.vertices.byteLength + scene.indices.byteLength;

    }
    Object.assign(scene, {rawLayer:record.rawLayer, index: record.index, group: record.group, bbox: record.bounds, size: record.size, cells: record.cells,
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
    return scene;
  }

  // Analytics go back through the engine. A stack request returns the scene words in
  // manifest order, which is also the order of Rust's reduction slots.
  readAnalytics([group, ifd, x, y], first, width, rows) {
    // Analytics words live in the R32UI pool only: a band pool (R16I, R32F ...) or an RGBA8
    // pool has no integer word to read back.
    if (this.availability !== RENDERER_STATE.INSTALLED || !this.pool?.wordReadable) return null;
    if (!this.stack) return this.pool.readRect(group, ifd, x, y + first, width, rows);
    const n = width * rows, words = new Uint32Array(n * this.pagedScenes.length);
    // Each scene reads straight into its slice: no per-scene array, no copy.
    for (const [t, scene] of this.pagedScenes.entries()) {
      if (!this.pool.readRect(scene.group, scene.levels[0].ifd, x, y + first, width, rows, words, t * n)) return null;
    }
    return words;
  }

  enableRaw() {
    if (!this.rawPass) {
      this.fitPanBeforeAllocation(RawPass.ringBytes(this.gl));
      this.rawPass = new RawPass(this.gl, this.rawSources);
      this.accountFixed(this.rawPass.ring.size);
    }
  }

  // A strip of the installed paged view: the pool cuts it at page boundaries.
  _uploadPaged(desc, values) {
    if (this.disposed) throw Error("Renderer is disposed");
    if (this.availability !== RENDERER_STATE.INSTALLED) throw Error("Native strip requires an installed manifest");
    const [, , ifd, tx, ty, start, count, w, h, format] = desc;
    if (this.gpuLayer) {
      const pool = this.pools.get(desc[10]);
      const binding = this.rawBindings.get(desc[10]);
      if (!pool || binding?.dtype !== format || values.length !== w * count) throw Error("Invalid native band strip");
      return pool.upload(ifd, tx, ty, start, count, w, h, values);
    }
    const comps = this.isRgba ? 4 : 1;
    if (format !== (this.isRgba ? RGBA8_FORMAT : R32UI_FORMAT) || values.length !== count * w * comps || !this.pool?.geometry) {
      throw Error("Native strip differs from manifest or row sequence");
    }
    const uploaded = this.pool.upload(ifd, tx, ty, start, count, w, h, values, desc[10]);
    if (uploaded) {
      const scene = this.pagedScenes.find(s => s.group === (desc[10] ?? this.paged.group));
      const level = scene?.levels.find(l => l.ifd === ifd);
      if (level) {
        const y = (ty*level.tile[1]+start-level.anchor[1]-level.phase[1])/level.scale[1];
        scene.flash = {at:performance.now(), y, end:y+count/level.scale[1]};
      }
    }
    return uploaded;
  }

  /**
   * Whether the rows of a strip (`desc` as upload() takes it) are drawn inside a view. The
   * strip's rectangle on its own level is carried to the scene's reference pixels and tested
   * against the scene mesh, the geometry the data pass rasterizes. `region(ox, oy, left,
   * right)` lists, per world copy of a scene, the planes [a, b, c] bounding the view in the
   * scene's origin-relative coordinates (see boundsRegion in ./coverage.js).
   */
  stripVisible(desc, region, coverage = null) {
    if (!this.drawsPaged) return false;
    let visible = false;
    const [, , ifd, tx, ty, start, count, w] = desc, id = desc[10];
    for (const scene of this.pagedScenes) {
      let level, rows = count;
      if (this.gpuLayer) {
        const binding = scene.rawLayer?.bindings.find(b => b.poolId === id);
        const index = binding?.windows.findIndex(win => win.ifd === ifd);
        level = scene.levels[index];
        if (this.overview && level) {
          // An expression cannot paint until all its inputs have matching ready rows.
          const x = tx * level.tile[0], y = ty * level.tile[1] + start;
          for (const b of scene.rawLayer.bindings) {
            rows = this.pools.get(b.poolId).tileRows(b.windows[index].ifd, x, y, x + w, y + rows, 0);
            if (!rows) break;
          }
          if (!rows) continue;
        }
      } else if (scene.group === (id ?? this.paged.group)) {
        level = scene.levels.find(l => l.ifd === ifd);
      }
      if (!level) continue;
      const u0 = (tx * level.tile[0] - level.anchor[0] - level.phase[0]) / level.scale[0];
      const v0 = (ty * level.tile[1] + start - level.anchor[1] - level.phase[1]) / level.scale[1];
      const rect = [u0, v0, u0 + w / level.scale[0], v0 + rows / level.scale[1]];
      const [left, , right] = scene.bbox;
      for (const planes of region(scene.origin[0], scene.origin[1], left, right)) {
        const box = coverage ? [Infinity, Infinity, -Infinity, -Infinity] : null;
        if (!meshRectMeets(scene.mesh, scene.indices, scene.ni, rect, planes, box)) continue;
        if (!coverage) return true;
        visible = true;
        const x = planes.originX, y = scene.origin[1];
        coverage.push([x + box[0], y + box[1], x + box[2], y + box[3]]);
      }
    }
    return visible;
  }

  /** Upload the page-table rows that changed (hosts with an upload phase call this before drawing). */
  flushPages() {
    if (this.disposed || this.installing) return 0;
    let bytes = 0;
    for (const pool of this.pools.values()) bytes += pool.flush();
    return bytes;
  }

  // Bind the pool, the page table and the scene's uniforms for `pass`, a paged data program
  // in use. Uniforms are per program: only what changed since its last draw is sent.
  bindPagedPass(pass, scene = this.paged) {
    const gl = this.gl, pool = scene?.rawLayer ? this.pools.get(scene.rawLayer.bindings[0].poolId) : this.pool, g = pool.geometry;
    if (pass.u_lut) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.lut);
    }
    if (this.gpuLayer) {
      this.flushPages();
    } else pool.bind();
    const state = this.passContext.stateFor(pass);
    if (state.sceneVersion !== this.pagedVersion) {
      state.sceneVersion = this.pagedVersion;
      if (this.stack) {
        gl.uniform1i(pass.u_stack_size, this.pagedScenes.length);
        gl.uniform1i(pass.u_stack_op, this.stack.op);
        gl.uniform4iv(pass.u_stack_rank, this.stack.ranks);
        gl.uniform4iv(pass.u_stack_window, this.stack.windows);
      }
      gl.uniform3i(pass.u_pool_geometry, g.pageLog2, g.atlasLog2, g.sideLog2);

      gl.uniform1i(pass.u_slots, pool.slotCount);
      gl.uniform1i(pass.u_pool_layers, g.layers);
    }
    this._bindScene(pass, scene);
    const style = state.style ?? [];

    const tapBudget = Math.max(1, Math.floor(this.maxTaps / (scene?.rawLayer?.bindings.length ?? this.gpuLayer?.bindings.length ?? 1)));
    const next = [+Boolean(this.bilinear), tapBudget, +Boolean(this.discrete), this.ramp?.[0] ?? 0, this.ramp?.[1] ?? 0,
      this.fixedLevel];
    if (next.some((v, i) => !Object.is(v, style[i]))) {
      state.style = next;
      gl.uniform1i(pass.u_bilinear, next[0]);
      gl.uniform1i(pass.u_max_taps, next[1]);
      if (pass.u_discrete) gl.uniform1i(pass.u_discrete, next[2]);
      if (pass.u_ramp) gl.uniform2f(pass.u_ramp, next[3], next[4]);
      gl.uniform1i(pass.u_fixed_level, next[5]);
    }
  }

  _bindScene(pass, scene) {
    if (scene.rawLayer) this.rawPass.bind(pass, this.pools, scene, this.lut);
    const state = this.passContext.stateFor(pass);
    if (state.levelUniforms === scene.uniforms) return;
    state.levelUniforms = scene.uniforms;
    const gl = this.gl;
    gl.uniform1i(pass.u_levels, scene.levels.length);
    gl.uniform1fv(pass.u_octave, scene.uniforms.octave);
    gl.uniform1f(pass.u_lod_bias, scene.lodBias);
    gl.uniform4iv(pass.u_level_anchor, scene.uniforms.anchor);
    gl.uniform4fv(pass.u_level_map, scene.uniforms.map);
    gl.uniform4iv(pass.u_level_window, scene.uniforms.window);
  }

  beginClaims(target, clear = true) {
    const gl = this.gl;
    this.frame.claimTarget = target;
    gl.enable(gl.STENCIL_TEST);
    gl.stencilMask(0xff);
    if (clear) {
      gl.clearStencil(0);
      gl.clear(gl.STENCIL_BUFFER_BIT);
    }
    gl.stencilFunc(gl.EQUAL, 0, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR);
  }

  // Uniforms of the standalone paged data pass for a camera span of spanX × spanY.
  _beginPagedPass(pass, spanX, spanY, packScalar = false) {
    this.passContext.beginFrame({ packScalar, scale: [2 / spanX, 2 / spanY] });
    this.passContext.usePass(pass);
    if (this.drawsPaged) this.bindPagedPass(pass);
  }

  // Draw the scene at every world copy that meets `cull`, relative to the camera centre
  // (mx, my): one instanced draw whatever the number of tiles, levels or copies.
  drawScenesInView(pass, dataPass, mx, my, cull, now, reverse = false) {
    if (!this.drawsPaged) return false;
    let flashing = false;
    const scenes = this.stack ? [this.paged] : this.pagedScenes;
    for (const scene of reverse ? scenes.slice().reverse() : scenes) {
      flashing = this._drawSceneCopies(scene, pass, dataPass, mx, my, cull, now) || flashing;
    }
    return flashing;
  }

  _drawSceneCopies(scene, pass, dataPass, mx, my, cull, now) {
    const gl = this.gl, origins = this.origins;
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
    let fade = 0, active = pass;
    if (pass !== dataPass) {
      // The mesh overlay: the scene's tessellation, every row counted as arrived.
      gl.uniform2f(pass.u_size, scene.size[0], scene.size[1]);
      gl.uniform1f(pass.u_ready, scene.size[1]);
      gl.uniform1f(pass.u_cells, scene.cells);
      fade = scene.flash ? Math.max(0, 1 - (now - scene.flash.at) / 300) : 0;
      gl.uniform3f(pass.u_strip, scene.flash?.y ?? 0, scene.flash?.end ?? 0, fade);
    } else {
      // A raw scene draws with the program of its own layer, never the frame's data pass
      // when that was built for another layer.
      if (scene.rawLayer && scene.rawLayer !== this.rawPass.layer) active = this.rawPass.pass(scene.rawLayer);
      if (this.passContext.usePass(active)) {
        this.bindPagedPass(active, scene);
      } else {
        this._bindScene(active, scene);
      }
      this.frame.scenesDrawn++;
    }
    this.drawCopies(scene, origins.run(0), last - first + 1, active);
    return fade > 0;
  }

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
      if (y < bounds[1] || y > bounds[3]) return;
      const key = [scene.group, level.ifd, page.px, page.py].join("/");
      for (let k = Math.ceil((bounds[0] - x) / WORLD); x + k * WORLD <= bounds[2]; k++) {
        labels.push({key, x: x + k * WORLD, y, rows: page.ready, h: page.rows});
      }
    };
    if (this.gpuLayer) {
      for (const scene of this.pagedScenes) {
        const primary = scene.rawLayer?.bindings?.[0];
        const pool = primary ? this.pools.get(primary.poolId) : null;
        if (!pool) continue;
        const size = pool.pageSize;
        for (const page of pool.slots) {
          if (!page || page.win < 0 || !page.ready) continue;
          const l = primary.windows.findIndex(w => w.window === page.win);
          if (l >= 0) emit(scene, scene.levels[l], page, size);
        }
      }
      return labels;
    }
    const size = this.pool.pageSize;
    for (const page of this.pool.slots) {
      if (!page || page.win < 0 || !page.ready) continue;
      const scene = this.pagedScenes.find(s => s.group === page.group);
      const level = scene?.levels.find(l => l.window === page.win);
      if (level) emit(scene, level, page, size);
    }
    return labels;
  }

  // Inspect the exact source value at the finest resident level (or the pinned
  // overview). An arrived nodata texel is an opaque hit with `valid: false`. The texel is
  // evaluated from native mirrors or read back from the legacy scalar pool.
  _pagedLookup(x, y) {
    if (!this.drawsPaged || this.stack || (this.isRgba && !this.gpuLayer) || !(Math.abs(y) < CAP) || this.gl?.isContextLost?.()) return null;
    let top = null;
    for (const scene of this.pagedScenes) {
      const hit = this._sceneLookup(scene, x, y);
      if (hit && this.mosaicClaims) {
        hit.scene = scene.index;
        hit.sceneKey = this.installedSceneKeys?.[scene.index];
      }
      if (hit?.valid) return hit;
      top ??= hit;
    }
    return top;
  }

  _sceneLookup(scene, x, y) {
    const [left, bottom, right, top] = scene.bbox;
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
      const [tw, th] = level.tile;
      const tx = Math.floor(at[0] / tw), ty = Math.floor(at[1] / th);
      const hit = {ifd: level.ifd, tx, ty, col: at[0] - tx * tw, row: at[1] - ty * th};
      if (this.gpuLayer) {
        const bindings = scene.rawLayer.bindings;
        let words;
        if (this.rawCpuMirror) {
          const samples = bindings.map(b =>
            this.pools.get(b.poolId).rawWord(b.windows[l].ifd, at[0], at[1], 0));
          if (samples.includes(null)) continue;
          words = this.evalLane?.(samples, scene);
        } else {
          // Rust may have emitted rows the host has not uploaded yet.
          if (!bindings.every(b => this.pools.get(b.poolId).locate(b.windows[l].ifd, at[0], at[1], 0))) continue;
          words = this.residentLane?.(scene.index, l, at[0], at[1]);
        }
        if (!words) return null;
        const valid = words.every(Boolean);
        if (words.length === 1) return {...hit,valid,value:decodeR32ui(words[0])};
        const rgb = Array.from(words,decodeR32ui);
        const {min,max,gamma} = scene.rawLayer.stretch;
        const rgba = [0,0,0,0], f = Math.fround;
        if (valid) {
          for (let i=0;i<3;i++) {
            const inv = max[i]>min[i] ? f(1/f(max[i]-min[i])) : 0;
            let t = Math.min(1,Math.max(0,f(f(rgb[i]-min[i])*inv)));
            if (Number.isFinite(gamma) && gamma>0 && Math.abs(gamma-1)>1e-6) t=f(Math.pow(t,f(1/gamma)));
            // Rust casts NaN to 0 (an overflowing difference times a zero reciprocal).
            rgba[i]=Number.isNaN(t) ? 0 : Math.floor(f(f(255*t)+0.5));
          }
          rgba[3]=255;
        }
        return {...hit,valid,value:NaN,rgb,rgba};
      }
      const word = this.pool.read(level.ifd, at[0], at[1], scene.group);
      if (word === null) continue;
      return {...hit, value:decodeR32ui(word), valid:word !== 0};
    }
    return null;
  }
}
