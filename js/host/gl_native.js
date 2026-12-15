import { Overview } from "./gl/overview.js";
import { CAP, WORLD } from "../geo/mercator.js";
import {
  I_ORIGIN_HI, I_ORIGIN_LO, BG, COLOR_LOOKUP_GLSL, DF64_GLSL, GpuAllocationError, MAX_LEVELS, MESH_OVERLAY_FS, PAGED_ADDRESSING_GLSL, PAGED_RGBA_FS,
  PAGED_RGBA_SAMPLING_GLSL, PAGED_SAMPLING_GLSL, PAGED_SCALAR_FS, PAGED_STACK_FS, PAN_COPY_VS, TILE_INPUTS_GLSL,
  TILE_VS as vertex, createTexture, linkProgram, probe, program,
} from "./gl/programs.js";
import {
  ManifestSequenceError, manifestVersion, poolCommand, poolCommands,
} from "./gl/manifest_codec.js";
import { PagedView, RENDERER_STATE, initPagedPass } from "./gl/paged_view.js";
import { UPLOAD_STATUS, pageTableBytes, poolBytes, poolGeometry } from "./gl/page_pool.js";
import {
  decodeR32ui, meshFromVertices, meshPixel,
} from "./gl/coverage.js";
import { PAN_TELEMETRY_IDLE, PanCache, isPan } from "./gl/pan_cache.js";
import {
  INSTANCE_BUFFER_BYTES, InstanceOrigins, MAX_INSTANCES, sceneGeometryBytes,
} from "./gl/scene_geometry.js";
import { PassContext } from "./gl/pass_context.js";
import { withDrawTarget, withReadFbo, withUnpackState } from "./gl/gl_scope.js";

// The renderer's shader chunks, program/texture helpers, Manifest v4 codec, coverage, pan
// cache, scene geometry and page pool live in ./gl/; their public names are re-exported here.
export {
  COLOR_LOOKUP_GLSL, DF64_GLSL, GpuAllocationError, INSTANCE_BUFFER_BYTES, MAX_LEVELS, MESH_OVERLAY_FS, ManifestSequenceError,
  PAGED_ADDRESSING_GLSL, PAGED_RGBA_SAMPLING_GLSL, PAGED_SAMPLING_GLSL, PAN_TELEMETRY_IDLE, PassContext, RENDERER_STATE,
  TILE_INPUTS_GLSL, UPLOAD_STATUS, createTexture, decodeR32ui, initPagedPass, linkProgram, manifestVersion, meshFromVertices, meshPixel,
  pageTableBytes, poolBytes, poolCommand, poolCommands, poolGeometry, program, sceneGeometryBytes,
  withDrawTarget, withReadFbo, withUnpackState,
};

export const LUT_BYTES = 256 * 4;
/** GPU bytes a renderer holds before its first tile: the colour ramp and the world-copy origins. */
export const RENDERER_BYTES = LUT_BYTES + INSTANCE_BUFFER_BYTES;
export class GpuLedger {
  bytes = 0;
  peak = 0;
  account(delta) {
    this.bytes += delta;
    this.peak = Math.max(this.peak, this.bytes);
  }
}

export class NativeRenderer {
  // `options.pagedNative` also verifies the page pool (`caps.pagedNative`, `caps.pagedReason`).
  static capabilities(gl, profile = {}, ledger, options = {}) {
    const caps = gl ? probe(gl, ledger, { paged: options.pagedNative !== false })
      : { tested: false, reason: "WebGL2 unavailable" };
    const nav = globalThis.navigator;
    const memory = profile.deviceMemory ?? nav?.deviceMemory ?? Infinity;
    const mobile = profile.mobile || profile.coarse || nav?.maxTouchPoints > 1 ||
      nav?.userAgentData?.mobile || /Mobile|Android|iPad|iPhone/i.test(nav?.userAgent);
    const size = Number(caps.maxTextureSize) || Infinity;
    const mib = memory <= 2 || size <= 4096 ? 32 : mobile ? 48 : memory <= 4 || size <= 8192 ? 64 : profile.largeDesktopMosaic ? 512 : 192;
    caps.tier = mib === 32 ? "mobile-low" : mib <= 64 ? "mobile-mid" : "desktop";
    caps.gpuBudgetBytes = mib * 1024 * 1024;
    return caps;
  }

  // `options.programs === false` keeps only the tile cache (manifest, strips, LUT):
  // hosts that draw with their own programs (the MapLibre layer) or mirror the
  // cache without a GPU (the worker relay) skip compiling the standalone passes.
  // `options.panCache` enables the GPU pan cache. It needs the standalone passes and
  // costs width × height × 4 bytes of the GPU budget, reserved when a view settles
  // (commit()), on the first pan, or on the first frame after a resize, and only
  // into budget the tiles leave free.
  // `options.pagedNative` lets the renderer execute Manifest v4 (single views on the GPU
  // page pool, see ./gl/paged_view.js); whether a view is paged is the engine's decision,
  // manifest by manifest.
  constructor(gl, createTexture, caps, ledger, options = {}) {
    this.ledger = ledger ?? new GpuLedger();
    this.ownsDrawable = !ledger;
    this.gl = gl;
    this.syncDrawable();
    caps ??= NativeRenderer.capabilities(gl, {}, this.ledger, options);
    if (caps.reason) throw Error(caps.reason);
    this.texture = createTexture;
    this.overlay = this.origins = this.pagedData = this.pagedRgbaData = null;
    // Only the local worker owns its unpack state. A shared host (e.g. MapLibre)
    // may change it behind the renderer's back, even between two strips.
    // Direct and MapLibre renderers need synchronous samples without the worker's session.
    this.rawCpuMirror = options.rawCpuMirror !== false;
    this.privateUnpack = options.privateUnpack === true;
    this.pagedEnabled = options.pagedNative !== false;
    if (this.pagedEnabled && caps.pagedNative === false) {
      throw Error("pagedNative is unavailable: " + (caps.pagedReason ?? "the WebGL2 page pool probe failed"));
    }
    try {
      if (options.programs !== false) {
        this.overlay = program(gl, MESH_OVERLAY_FS, vertex, true);
        if (this.pagedEnabled) {
          this.pagedData = initPagedPass(gl, program(gl, PAGED_SCALAR_FS));
          this.pagedRgbaData = initPagedPass(gl, program(gl, PAGED_RGBA_FS));
        }
      }
      this.df64Verified = caps.df64Verified ?? false;
      // Camera-relative origins of the world copies each pass draws (one per instance).
      this.origins = new InstanceOrigins(gl);
      this.lut = createTexture(gl.RGBA8, 256, 1);
    } catch (error) {
      for (const pass of this.passList()) gl.deleteProgram(pass.p);
      this.origins?.dispose();
      throw error;
    }
    this.capabilities = caps;
    this.passContext = new PassContext(gl);
    this.maxTaps = 24;
    const renderer = this;
    this.frame = { get labels() { return renderer.frameLabels(); }, flashing: false, kind: "direct", shadedPx: 0,
      miss: null, bounds: null, snapped: false, draws: 0, instances: 0, scenesDrawn: 0 };
    this.pan = {
      enabled: Boolean(options.panCache) && options.programs !== false,
      fbo: null, tex: null, copy: null, bytes: 0, w: 0, h: 0,
      valid: false, reason: "cold", failed: null, last: "full", snapped: false,
      // Lattice: the anchor camera of the last full draw, the view's integer pixel
      // offset from it, and the display cap's rows.
      ax0: 0, ay0: 0, ax1: 0, ay1: 0, spanX: 0, spanY: 0, kx: 0, ky: 0, capLo: 0, capHi: 0,
      // A ring released by a resize is re-reserved by the next frame at the new size.
      rearm: false,
      // What the ring was shaded with, its world bounds, and the previous frame's camera.
      mesh: false, maxTaps: 0, world: [0, 0, 0, 0], previous: null,
    };
    // The ring is single-sampled: a multisampled drawing buffer keeps the legacy path.
    if (this.pan.enabled && gl.getParameter(gl.SAMPLES) > 0) this.pan.failed = "msaa";
    this.panStats = { frames: 0, fullDraws: 0, panBlits: 0, bypassed: 0, shadedPx: 0, viewPx: 0,
      panPx: 0, panShadedPx: 0, invalidations: 0, budgetEvictions: 0, subpixelSnaps: 0, misses: {} };
    this.lutCopy = null;
    this.runs = [];
    this.bytes = 0;
    this.account(RENDERER_BYTES);
    this.defaultByteCap = caps.gpuBudgetBytes;
    this.cpuBytes = 0;
    this.byteCap = this.defaultByteCap;
    this.isRgba = false;
    // Mosaic mode: painter-ordered scene keys (bottom first). Tiles are keyed by
    // their scene's input bindings, so inserting or reordering scenes keeps residency.
    this.sceneKeys = null;
    this.viewSerial = 0;
    this.lastSeq = 0;
    // The layer identity the resident tiles were installed under, and whether the renderer has
    // been pointed at another one since: Rust's CLEAR_LAYER / DROP_TEXTURES commands drop the
    // old tiles with the next manifest, so nothing is evicted before the submit is accepted.
    // Until then the stale tiles are simply not drawn.
    this.installedLayer = this.layerKey();
    this.stale = false;
    // Called when a non-tile byte count (the pan ring, the drawable) changes.
    this.fixedChanged = null;
    // Manifest v4 executor (./gl/paged_view.js): the page pool, the installed scene, whether
    // the installed view is paged, and its counters. `pagedVersion` counts installs (the
    // scene uniforms of each pass follow it); `fixedLevel` >= 0 pins the sampled level.
    this.pools = new Map();
    this.pool = null;
    this.paged = null;
    this.pagedScenes = [];
    this.mosaicClaims = false;
    this.directClaim = null;
    this.directClaimCopy = null;
    this.defaultStencil = null;
    this._pagedView = false;
    this.pagedVersion = 0;
    this.fixedLevel = -1;
    // Centralized installation availability: empty | installing | installed | residencyLost | disposed.
    this.availability = RENDERER_STATE.EMPTY;
    this.v4 = { manifests: 0, commands: 0, divergences: 0 };
  }

  _setAvailability(next) {
    if (this.availability === RENDERER_STATE.DISPOSED && next !== RENDERER_STATE.DISPOSED) return;
    this.availability = next;
  }

  get installing() { return this.availability === RENDERER_STATE.INSTALLING; }
  get installed() { return this.availability === RENDERER_STATE.INSTALLED; }
  get residencyLost() { return this.availability === RENDERER_STATE.RESIDENCY_LOST; }
  get disposed() { return this.availability === RENDERER_STATE.DISPOSED; }
  get pagedView() { return this.availability === RENDERER_STATE.INSTALLED && this._pagedView; }

  passList() {
    return [this.overlay, this.pagedData, this.pagedRgbaData, this.stackData].filter(Boolean);
  }

  /** The data program of the installed view: stack, GPU expression, scalar or RGBA8. */
  dataPass() {
    if (this.stack && this.drawsPaged) return this.stackData ??= initPagedPass(this.gl, program(this.gl, PAGED_STACK_FS));
    if (this.gpuLayer && this.drawsPaged) return this.rawPass.pass();
    return this.isRgba ? this.pagedRgbaData : this.pagedData;
  }

  /** Whether a frame has data to draw (a viewport composite or a paged scene). */
  get drawsData() {
    return Boolean(this.publishedOverview || this.overview) || this.availability === RENDERER_STATE.INSTALLED && !this.stale &&
      (Boolean(this.viewportComposite) || this.drawsPaged);
  }

  /** Whether the renderer holds anything the residency ledger counts: tiles, a page pool or a scene mesh. */
  get holdsResidency() { return this.pools.size > 0 || Boolean(this.paged || this.viewportComposite || this.overview || this.publishedOverview); }

  /** True once after a failed Manifest v4 or context loss invalidated residency: the ledger must be cleared, not rolled back. */
  takeResidencyLost() {
    if (this.availability !== RENDERER_STATE.RESIDENCY_LOST) return false;
    this.availability = RENDERER_STATE.EMPTY;
    return true;
  }

  /** GPU bytes held outside tiles and the evictable pan cache: Rust's ledger input. */
  fixedGpuBytes() { return this.gpuBytes - this.bytes - this.panCacheBytes; }

  /** A replacement engine restarts its sequence at 1. */
  resetSequence() { this.lastSeq = 0; }

  // Select single-view (null) or mosaic mode with each scene's binding key, bottom first.
  // Call before the query's manifest arrives. `eligible[i] === false` marks a scene whose
  // catalog bounds miss the camera.
  setScenes(keys) {
    if (this.disposed) return;
    this.sceneKeys = keys;
    this.markStale();
  }

  syncDrawable() {
    if (this.disposed || !this.ownsDrawable) return;
    const bytes = (this.gl.canvas?.width || 0) * (this.gl.canvas?.height || 0) * 8;
    const delta = bytes - (this.drawableBytes ?? 0);
    if (delta > 0) this.fitPanBeforeAllocation(delta);
    this.drawableBytes = bytes;
    this.accountFixed(delta);
  }

  account(delta) { (this.ledger ??= new GpuLedger()).account(delta); }
  /** Account non-tile GPU bytes (drawable, pan ring, staging, claim target, raw ring) and notify the host. */
  accountFixed(delta) {
    if (!delta) return;
    this.account(delta);
    this.fixedChanged?.();
  }
  /** Account bytes Rust's ledger charges to tiles (see `bytes`). */
  accountTiles(delta) {
    this.bytes += delta;
    this.account(delta);
  }
  get gpuBytes() { return this.ledger?.bytes ?? 0; }
  get peakGpuBytes() { return this.ledger?.peak ?? 0; }

  /** What the resident tiles' identity depends on: mode, sources, expression, pixel format. */
  layerKey() {
    return [this.sceneKeys ? "m" : "s", this.sources, this.expr, this.isRgba].join("\n");
  }

  // Compare the renderer's layer with the one its tiles were installed under. Nothing is
  // evicted here: Rust decides (CLEAR_LAYER / DROP_TEXTURES in the next manifest), so a submit
  // the engine rejects leaves tiles and ledger agreeing, and resubmitting the old layer finds
  // them. Meanwhile the stale tiles are not drawn.
  markStale() {
    const stale = this.layerKey() !== this.installedLayer;
    if (stale === this.stale && !stale) return;
    this.stale = stale;
    this.invalidatePan("layer");
  }

  layer(sources, expr, isRgba = false) {
    if (this.disposed) return;
    const rgba = Boolean(isRgba);
    if (expr !== this.expr || sources !== this.sources || rgba !== this.isRgba) {
      this.invalidatePan("layer");
    }
    this.sources = sources;
    this.expr = expr;
    this.isRgba = rgba;
    this.markStale();
  }

  style(min, max, bilinear, lut, discrete = false) {
    if (this.disposed) return;
    const gl = this.gl;
    const before = [this.discrete, this.bilinear, ...(this.ramp ?? [])];
    this.discrete = Boolean(discrete);
    this.bilinear = Boolean(bilinear) && !this.discrete;
    const lo = Math.fround(min), hi = Math.fround(max);
    this.ramp = [lo, hi > lo ? Math.fround(255 / Math.fround(hi - lo)) : 0];
    const after = [this.discrete, this.bilinear, ...this.ramp];
    if (after.some((v, i) => !Object.is(v, before[i]))) this.invalidatePan("style");
    if (!lut) return;
    // Hosts resend unchanged custom palettes with every query; only new colours invalidate.
    if (!this.lutCopy || lut.length !== this.lutCopy.length || lut.some((v, i) => v !== this.lutCopy[i])) {
      this.invalidatePan("style");
      this.lutCopy = Uint8Array.from(lut);
    }
    gl.bindTexture(gl.TEXTURE_2D, this.lut);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, lut);
  }

  commit(width, height) {
    if (this.disposed || this.installing) return;
    this.streaming = false;
    if (this.viewportComposite || this.publishedOverview || this.overview) return;
    this.reservePan(width, height);
  }

  clear() {
    if (this.disposed) return;
    this._installGen = (this._installGen | 0) + 1;
    this.streaming = false;
    this.cancelOverview();
    this.releasePublishedOverview();
    this.releaseViewportComposite();
    this.releasePan("clear");
    this.releaseDirectClaimTarget();
    this.releasePaged();
    this._setAvailability(RENDERER_STATE.EMPTY);
  }

  dispose() {
    if (this.disposed) return;
    this.clear();
    if (this.overviewPass) this.gl.deleteProgram(this.overviewPass.p);
    if (this.viewportPass) this.gl.deleteProgram(this.viewportPass.p);
    this.viewportPass = null;
    if (this.rawPass) {
      this.accountFixed(-this.rawPass.ring.size);
      this.rawPass.dispose();
      this.rawPass = null;
    }
    this.releasePan("dispose");
    if (this.pan.copy) this.gl.deleteProgram(this.pan.copy.p);
    this.pan.copy = null;
    if (this.directClaimCopy) this.gl.deleteProgram(this.directClaimCopy.p);
    this.directClaimCopy = null;
    this.pan.enabled = false;
    this.gl.deleteTexture(this.lut);
    this.origins.dispose();
    this.account(-RENDERER_BYTES);
    this.lut = this.origins = null;
    for (const pass of this.passList()) this.gl.deleteProgram(pass.p);
    this.overlay = this.pagedData = this.pagedRgbaData = this.stackData = null;
    this._setAvailability(RENDERER_STATE.DISPOSED);
  }

  manifest(bytes) {
    for (const _ of this.manifestSteps(bytes)) { /* synchronous relay install */ }
  }

  *manifestSteps(bytes) {
    if (this.disposed) throw Error("Renderer is disposed");
    if (this.installing) throw Error("Manifest installation already in progress");
    yield* this._installV4(bytes);
  }

  beginViewportComposite(bounds, width, height) {
    if (this.disposed) throw Error("Renderer is disposed");
    if (this.installing) throw Error("Cannot begin viewport composite during manifest installation");
    this.releaseViewportComposite();
    const gl = this.gl;
    const bytes = width * height * 4;
    this.releasePan("composite");
    if (bytes + this.gpuBytes > this.byteCap) throw Error("Composite viewport exceeds GPU budget");
    gl.activeTexture(gl.TEXTURE0);
    const tex = createTexture(gl,gl.R32UI,width,height);
    this.viewportComposite = {bounds:[...bounds],width,height,tex,bytes};
    this.sceneKeys = null;
    this.installedLayer = this.layerKey();
    this.stale = false;
    this._setAvailability(RENDERER_STATE.INSTALLED);
    this.accountFixed(bytes);
  }

  uploadCompositePatch([x,y,w,h], words) {
    if (this.disposed) throw Error("Renderer is disposed");
    if (this.availability !== RENDERER_STATE.INSTALLED || !this.viewportComposite) {
      throw Error("Composite patch requires an installed viewport composite");
    }
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D,this.viewportComposite.tex);
    gl.texSubImage2D(gl.TEXTURE_2D,0,x,y,w,h,gl.RED_INTEGER,gl.UNSIGNED_INT,words);
  }

  releaseViewportComposite() {
    if (!this.viewportComposite) return;
    if (this.viewportComposite.readFbo) this.gl.deleteFramebuffer(this.viewportComposite.readFbo);
    this.gl.deleteTexture(this.viewportComposite.tex);
    const bytes = this.viewportComposite.bytes;
    this.viewportComposite = null;
    if (this.availability === RENDERER_STATE.INSTALLED && !this._pagedView) {
      this._setAvailability(RENDERER_STATE.EMPTY);
    }
    this.accountFixed(-bytes);
  }

  drawComposite(matrix, center, opacity) {
    const gl = this.gl, grid = this.viewportComposite;
    const p = this.viewportPass ??= program(gl, `#version 300 es
precision highp float;
precision highp int;
uniform highp usampler2D u_words;
uniform sampler2D u_lut;
uniform vec2 u_ramp;
uniform float u_opacity;
in vec2 uv;
out vec4 color;
${COLOR_LOOKUP_GLSL}
void main() {
  uint word = texture(u_words,uv).r;
  if (word == 0u) discard;
  vec4 c = lutColor(rampIndex(decode(word)));
  color = vec4(c.rgb*c.a,c.a)*u_opacity;
}`, `#version 300 es
uniform mat4 u_matrix;
uniform vec4 u_rect;
out vec2 uv;
void main() {
  uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  gl_Position = u_matrix * vec4(mix(u_rect.xy,u_rect.zw,uv),0.,1.);
}`);
    gl.useProgram(p.p);
    gl.bindVertexArray(null);
    gl.uniformMatrix4fv(p.u_matrix,false,matrix);
    const [x0,y0,x1,y1] = grid.bounds;
    const copy = WORLD * Math.round((center[0] - (x0+x1)/2) / WORLD);
    gl.uniform4f(p.u_rect,x0+copy-center[0],y1-center[1],x1+copy-center[0],y0-center[1]);
    gl.uniform1f(p.u_opacity,opacity);
    gl.uniform2f(p.u_ramp,...this.ramp);
    gl.uniform1i(p.u_words,0);
    gl.uniform1i(p.u_lut,1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D,grid.tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D,this.lut);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
  }

  lookup(x, y) {
    if (this.overview || this.publishedOverview) return null;
    if (this.availability !== RENDERER_STATE.INSTALLED) return null;
    const grid = this.viewportComposite;
    if (!grid) return this._pagedLookup(x,y);
    if (this.stale) return null;
    const [left,bottom,right,top] = grid.bounds;
    if (x < left || x >= right) x += WORLD * Math.round(((left+right)/2 - x) / WORLD);
    const col = Math.floor((x-left)*grid.width/(right-left)), row = Math.floor((top-y)*grid.height/(top-bottom));
    if (col < 0 || row < 0 || col >= grid.width || row >= grid.height) return null;
    const gl = this.gl;
    if (gl.isContextLost?.()) return null;
    grid.readFbo ??= gl.createFramebuffer();
    if (!grid.readFbo) return null;
    const out = new Uint32Array(4);
    withReadFbo(gl, grid.readFbo, gl.TEXTURE_2D, grid.tex, 0, () => {
      gl.readPixels(col, row, 1, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out);
    });
    return {ifd:0,tx:0,ty:0,col,row,valid:out[0] !== 0,value:decodeR32ui(out[0])};
  }

  // V4 samples across neighbouring virtual pages directly; there are no gutter
  // texels. The same FBO transfer copies each intersection into its array layer.
  // Returns UPLOAD_STATUS (WRITTEN, SKIPPED, FALLBACK, or CONTEXT_LOST).
  uploadBitmap(desc, bitmap) {
    if (this.disposed) return UPLOAD_STATUS.FALLBACK;
    if (this.gl?.isContextLost?.()) return UPLOAD_STATUS.CONTEXT_LOST;
    if (this.availability !== RENDERER_STATE.INSTALLED) return UPLOAD_STATUS.FALLBACK;
    const [, , ifd, tx, ty, start, count, w, h, format, group] = desc;
    if (!this.isRgba || this.gpuLayer || !this.pool?.geometry?.rgba || format !== 0 ||
        start !== 0 || count !== h || bitmap.width < w || bitmap.height < h) return UPLOAD_STATUS.FALLBACK;
    return this.pool.uploadBitmap(ifd, tx, ty, w, h, bitmap, group, this.byteCap - this.gpuBytes);
  }
  upload(desc, values) { return this._uploadPaged(desc, values); }

  draw(bounds, width, height, showMesh, options = false) {
    const exact = options === true || Boolean(options?.exact), repaint = Boolean(options?.repaint);
    const paint = options?.paint !== false;
    this.frame.draws = this.frame.instances = this.frame.scenesDrawn = 0;
    this.rawPass?.beginFrame();
    if ((this.publishedOverview || this.overview) && !this.gl.isContextLost()) {
      this.syncDrawable();
      return this.drawOverview(bounds, width, height, paint);
    }
    if (this.disposed || this.installing) {
      this.frame.miss = this.availability;
      return this.finishFrame(this.availability, 0, bounds, false, false);
    }
    this.syncDrawable();
    const gl = this.gl, now = performance.now(), pan = this.pan, stats = this.panStats;
    if (this.availability === RENDERER_STATE.INSTALLED && this.viewportComposite && !this.stale && !gl.isContextLost?.()) {
      const [left,bottom,right,top] = bounds;
      gl.viewport(0,0,width,height);
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.DEPTH_TEST);
      gl.clearColor(...BG.slice(0,3),1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (paint) {
        const matrix = new Float32Array([2/(right-left),0,0,0,0,2/(top-bottom),0,0,0,0,1,0,0,0,0,1]);
        this.drawComposite(matrix,[(left+right)/2,(bottom+top)/2],1);
        this.frame.draws = this.frame.instances = this.frame.scenesDrawn = 1;
      }
      return this.finishFrame("direct",width*height,bounds,false,false);
    }
    // A lost context draws nothing: drop the ring and any resident GPU state, no GL work.
    if (gl.isContextLost?.()) {
      this.releasePan("contextLost");
      if (this.holdsResidency || this.availability === RENDERER_STATE.INSTALLED) {
        this.clear();
        this._setAvailability(RENDERER_STATE.RESIDENCY_LOST);
      }
      if (pan.enabled) stats.misses.contextLost = (stats.misses.contextLost ?? 0) + 1;
      pan.last = "direct";
      this.frame.miss = "contextLost";
      this.drawBounds = bounds;
      return this.finishFrame("lost", 0, bounds, false, false);
    }
    stats.frames++;
    stats.viewPx += width * height;
    let bypass = !pan.enabled ? "disabled" : pan.failed;
    if (paint !== true) {
      this.invalidatePan("floor");
      bypass = "floor";
    }
    // Tiles always win: a manifest or resize that left the ring over budget drops it.
    if (pan.tex && this.gpuBytes > this.byteCap) {
      stats.budgetEvictions++;
      this.releasePan("budget");
    }
    // Without a reserved ring (see commit()) or a resized one to replace, only an actual
    // pan allocates one: static views, zooms and streaming never do.
    const previous = pan.previous;
    pan.previous = [bounds[0], bounds[1], bounds[2], bounds[3], width, height];
    const moved = !previous || previous.some((v, i) => v !== pan.previous[i]);
    if (pan.tex && (pan.w !== width || pan.h !== height)) this.releasePan("resize");
    if (!bypass && !pan.tex && !pan.rearm && !isPan(previous, pan.previous)) bypass = "idle";
    let target = null;
    if (!bypass) {
      target = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING) ?? null;
      if (target === pan.fbo) target = null;
      bypass = this.ensurePan(width, height, target);
      pan.rearm = false;
    }
    if (bypass) {
      if (pan.enabled) {
        if (bypass !== "idle") stats.bypassed++;
        stats.misses[bypass] = (stats.misses[bypass] ?? 0) + 1;
      }
      pan.last = "direct";
      pan.snapped = false;
      this.frame.miss = bypass;
      return this.drawDirect(bounds, width, height, showMesh, now, paint);
    }
    try {
      return this.drawCached(bounds, width, height, showMesh, exact, repaint, moved, now, target);
    } catch (error) {
      // A half-drawn ring is stale; leave no ring-path state behind.
      this.invalidatePan("error");
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.BLEND);
      throw error;
    } finally {
      this.passContext.endFrame();
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target);
    }
  }

  hasDirectStencil(destination) {
    const gl = this.gl;
    if (destination) return gl.STENCIL_BITS !== undefined && gl.getParameter(gl.STENCIL_BITS) > 0;
    return this.defaultStencil ??=
      gl.STENCIL_BITS !== undefined && gl.getParameter(gl.STENCIL_BITS) > 0 && gl.getContextAttributes?.()?.stencil !== false;
  }

  ensureDirectClaimTarget(width, height) {
    if (this.directClaim?.width === width && this.directClaim?.height === height) return this.directClaim;
    this.releaseDirectClaimTarget();
    return this.directClaim = this.createClaimTarget(width, height);
  }

  createClaimTarget(width, height) {
    const gl = this.gl;
    const bytes = width * height * 8;
    this.fitPanBeforeAllocation(bytes);
    if (this.gpuBytes + bytes > this.byteCap) return null;
    this.directClaimCopy ??= program(gl, `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D u_image;
out vec4 color;
void main() { color = texelFetch(u_image, ivec2(gl_FragCoord.xy), 0); }`, PAN_COPY_VS);
    const target = { width, height, bytes: 0 };
    try {
      gl.activeTexture(gl.TEXTURE0);
      target.tex = this.texture(gl.RGBA8, width, height);
      target.fbo = gl.createFramebuffer();
      target.stencil = gl.createRenderbuffer();
      if (!target.fbo || !target.stencil) throw Error("Cannot allocate standalone mosaic claim target");
      withDrawTarget(gl, target.fbo, () => {
        gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.tex, 0);
        gl.bindRenderbuffer(gl.RENDERBUFFER, target.stencil);
        try {
          gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH24_STENCIL8, width, height);
          gl.framebufferRenderbuffer(gl.DRAW_FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, target.stencil);
          if (gl.checkFramebufferStatus(gl.DRAW_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
            throw Error("Incomplete standalone mosaic claim target");
          }
        } finally {
          gl.bindRenderbuffer(gl.RENDERBUFFER, null);
        }
      });
      target.bytes = bytes;
      this.accountFixed(bytes);
      return target;
    } catch (error) {
      this.destroyClaimTarget(target);
      throw error;
    }
  }

  releaseDirectClaimTarget() {
    this.destroyClaimTarget(this.directClaim);
    this.directClaim = null;
  }

  destroyClaimTarget(target) {
    if (!target) return;
    const gl = this.gl;
    gl.deleteFramebuffer(target.fbo);
    gl.deleteRenderbuffer(target.stencil);
    gl.deleteTexture(target.tex);
    this.accountFixed(-target.bytes);
  }

  // Shade directly into the bound framebuffer.
  drawDirect(bounds, width, height, showMesh, now, paint = true, { accumulate = false, packScalar = false, preview = false, clip = null } = {}) {
    const gl = this.gl;
    const x0 = bounds[0], y0 = bounds[1], x1 = bounds[2], y1 = bounds[3];
    gl.viewport(0, 0, width, height);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(BG[0], BG[1], BG[2], 1);
    if (!accumulate && !preview) gl.clear(gl.COLOR_BUFFER_BIT);
    // Include exactly the framebuffer pixel centers inside the display cap.
    const scale = height / (y1 - y0);
    const bottom = clip ? Math.max(-CAP, clip[1]) : -CAP;
    const top = clip ? Math.min(CAP, clip[3]) : CAP;
    const bottomEdge = Math.max(0, Math.min(height, Math.ceil((bottom - y0) * scale - 0.5)));
    const topEdge = Math.max(0, Math.min(height, Math.ceil((top - y0) * scale - 0.5)));
    const left = clip ? Math.max(0, Math.ceil((clip[0] - x0) * width / (x1 - x0) - 0.5)) : 0;
    const right = clip ? Math.min(width, Math.ceil((clip[2] - x0) * width / (x1 - x0) - 0.5)) : width;
    gl.scissor(left, bottomEdge, right - left, Math.max(0, topEdge - bottomEdge));
    let flashing = false;
    const dataPass = this.dataPass();
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    this.drawBounds = bounds;
    const needsClaim = paint && this.pagedView && this.mosaicClaims;
    const destination = needsClaim ? (gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING) ?? null) : null;
    const directStencil = accumulate || !needsClaim || this.hasDirectStencil(destination);
    if (directStencil) this.releaseDirectClaimTarget();

    try {
      gl.enable(gl.SCISSOR_TEST);
      for (let i = 0; i < (showMesh ? 2 : 1); i++) {
        const pass = i === 0 ? dataPass : this.overlay;
        // A preview must preserve the base image and never allocate another claim
        // target. Without display stencil, paint opaque fragments back to front.
        const reverse = preview && !directStencil;
        const claim = i === 0 && needsClaim && !reverse;
        if (claim && !directStencil) {
          const target = this.ensureDirectClaimTarget(width, height);
          if (!target) {
            this.frame.claimTarget = "budget-exceeded";
            continue;
          }
          withDrawTarget(gl, target.fbo, destination, () => {
            gl.viewport(0, 0, width, height);
            gl.disable(gl.SCISSOR_TEST);
            gl.disable(gl.BLEND);
            gl.clearColor(BG[0], BG[1], BG[2], 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.scissor(0, bottomEdge, width, topEdge - bottomEdge);
            gl.enable(gl.SCISSOR_TEST);
            this.beginPass(pass, dataPass, x1 - x0, y1 - y0, packScalar);
            this.passContext.setViewport(0, 0, width, height);
            this.beginClaims("private-d24s8");
            try {
              flashing = this.drawScenesInView(pass, dataPass, mx, my, bounds, now) || flashing;
            } finally {
              gl.disable(gl.STENCIL_TEST);
              this.passContext.endFrame();
            }
          });
          const copy = this.directClaimCopy;
          gl.viewport(0, 0, width, height);
          gl.disable(gl.SCISSOR_TEST);
          gl.disable(gl.BLEND);
          gl.bindVertexArray(null);
          gl.useProgram(copy.p);
          gl.uniform1i(copy.u_image, 0);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, target.tex);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.bindTexture(gl.TEXTURE_2D, null);
          if (showMesh) {
            gl.scissor(0, bottomEdge, width, topEdge - bottomEdge);
            gl.enable(gl.SCISSOR_TEST);
          }
          continue;
        }
        this.beginPass(pass, dataPass, x1 - x0, y1 - y0, packScalar);
        if (i === 0) this.passContext.setViewport(0, 0, width, height);
        if (claim) this.beginClaims(accumulate ? "overview" : "direct", !accumulate);
        try {
          if (paint) flashing = this.drawScenesInView(pass, dataPass, mx, my, bounds, now, reverse) || flashing;
        } finally {
          if (claim) gl.disable(gl.STENCIL_TEST);
        }
      }
    } finally {
      this.passContext.endFrame();
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
      gl.disable(gl.SCISSOR_TEST);
    }
    // A floor frame (a clear, or a coarse preview over it) is neither a full
    // draw nor a quality sample.
    if (paint !== true) return this.finishFrame("floor", 0, bounds, flashing, false);
    this.panStats.fullDraws++;
    this.panStats.shadedPx += width * height;
    return this.finishFrame("direct", width * height, bounds, flashing, false);
  }

  finishFrame(kind, shadedPx, bounds, flashing, snapped) {
    const frame = this.frame;
    frame.kind = kind;
    frame.shadedPx = shadedPx;
    frame.bounds = bounds;
    frame.flashing = flashing;
    frame.snapped = snapped;
    return frame;
  }

  // Uniforms shared by every tile of one pass, for a camera span of spanX × spanY.
  beginPass(pass, dataPass, spanX, spanY, packScalar = false) {
    const gl = this.gl;
    if (pass === dataPass) return this._beginPagedPass(pass, spanX, spanY, packScalar);
    this.passContext.beginFrame({ scale: [2 / spanX, 2 / spanY] });
    this.passContext.usePass(pass);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  // Every scene costs one draw, including views wider than the fixed origin buffer.
  drawCopies(scene, first, count, pass) {
    const gl = this.gl;
    const stride = Math.ceil(count / MAX_INSTANCES);
    if (stride === 1) {
      scene.geometry.pointInstances(this.origins.locate(first, count));
    } else {
      this.origins.uploadAnchors(first, count, stride);
      scene.geometry.pointInstances(0);
      gl.vertexAttribDivisor(I_ORIGIN_HI, stride);
      gl.vertexAttribDivisor(I_ORIGIN_LO, stride);
      gl.uniform1i(pass.u_copy_stride, stride);
    }
    try {
      gl.drawElementsInstanced(gl.TRIANGLES, scene.ni, scene.geometry.indexType, scene.indexOffset, count);
      this.frame.draws++;
      this.frame.instances += count;
    } finally {
      if (stride > 1) {
        gl.vertexAttribDivisor(I_ORIGIN_HI, 1);
        gl.vertexAttribDivisor(I_ORIGIN_LO, 1);
        gl.uniform1i(pass.u_copy_stride, 0);
      }
    }
  }

}

// The ./gl/ mixins' methods and accessors become NativeRenderer prototype members with
// their own property descriptors, exactly as if declared in the class body above.
for (const mixin of [PanCache, PagedView, Overview]) {
  for (const [name, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(mixin.prototype))) {
    if (name === "constructor") continue;
    if (Object.hasOwn(NativeRenderer.prototype, name)) throw Error("NativeRenderer." + name + " is defined twice");
    Object.defineProperty(NativeRenderer.prototype, name, descriptor);
  }
}
