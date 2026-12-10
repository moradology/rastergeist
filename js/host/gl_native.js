import { CAP, WORLD } from "../geo/mercator.js";
import {
  BG, COLOR_LOOKUP_GLSL, DF64_GLSL, GpuAllocationError, MAX_LEVELS, MESH_OVERLAY_FS, PAGED_ADDRESSING_GLSL, PAGED_RGBA_FS,
  PAGED_RGBA_SAMPLING_GLSL, PAGED_SAMPLING_GLSL, PAGED_SCALAR_FS, SCALAR_SAMPLING_GLSL, TILE_INPUTS_GLSL,
  RGBA_FS as rgbaData, SCALAR_FS as data, TILE_VS as vertex, createTexture, linkProgram, probe, program,
} from "./gl/programs.js";
import {
  ManifestSequenceError, V3_ALLOC, V3_CLEAR_LAYER, V3_COMMIT, V3_DROP_TEXTURES, V3_EVICT, V3_RESUME, V3_SKIP, VERTEX_BYTES, geometryLayout,
  manifestVersion, poolCommand, readV3,
} from "./gl/manifest_codec.js";
import { PagedView, initPagedPass } from "./gl/paged_view.js";
import { pageTableBytes, poolBytes, poolGeometry } from "./gl/page_pool.js";
import {
  FallbackCoverage, TileQueries, decodeR32ui, intersects, meshFromVertices, meshPixel, solidRectangle,
} from "./gl/coverage.js";
import { PAN_TELEMETRY_IDLE, PanCache, isPan } from "./gl/pan_cache.js";
import {
  INSTANCE_BUFFER_BYTES, InstanceOrigins, MAX_INSTANCES, SceneGeometry, sceneGeometryBytes,
} from "./gl/scene_geometry.js";

// The renderer's shader chunks, program/texture helpers, Manifest v3/v4 codec, coverage, pan
// cache, scene geometry and page pool live in ./gl/; their public names are re-exported here.
export {
  COLOR_LOOKUP_GLSL, DF64_GLSL, GpuAllocationError, INSTANCE_BUFFER_BYTES, MAX_LEVELS, MESH_OVERLAY_FS, ManifestSequenceError,
  PAGED_ADDRESSING_GLSL, PAGED_RGBA_SAMPLING_GLSL, PAGED_SAMPLING_GLSL, PAN_TELEMETRY_IDLE, SCALAR_SAMPLING_GLSL,
  TILE_INPUTS_GLSL, createTexture, decodeR32ui, initPagedPass, linkProgram, manifestVersion, meshFromVertices, meshPixel,
  pageTableBytes, poolBytes, poolCommand, poolGeometry, program, sceneGeometryBytes,
};

const RGBA8_FORMAT = 0; // rg_core::PixelFormat::Rgba8 strip ABI
const R32UI_FORMAT = 3; // rg_core::PixelFormat::R32ui strip ABI
// Both RGBA8 and R32UI use four bytes per texel, including the one-texel gutter.
const textureBytes = (w, h) => (w + 2) * (h + 2) * Uint32Array.BYTES_PER_ELEMENT;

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
    const caps = gl ? probe(gl, ledger, { paged: Boolean(options.pagedNative) })
      : { tested: false, reason: "WebGL2 unavailable" };
    const nav = globalThis.navigator;
    const memory = profile.deviceMemory ?? nav?.deviceMemory ?? Infinity;
    const mobile = profile.mobile || profile.coarse || nav?.maxTouchPoints > 1 ||
      nav?.userAgentData?.mobile || /Mobile|Android|iPad|iPhone/i.test(nav?.userAgent);
    const size = Number(caps.maxTextureSize) || Infinity;
    const mib = memory <= 2 || size <= 4096 ? 32 : mobile ? 48 : memory <= 4 || size <= 8192 ? 64 : 192;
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
    this.data = this.rgbaData = this.overlay = this.origins = this.pagedData = this.pagedRgbaData = null;
    this.pagedEnabled = Boolean(options.pagedNative);
    if (this.pagedEnabled && caps.pagedNative === false) {
      throw Error("pagedNative is unavailable: " + (caps.pagedReason ?? "the WebGL2 page pool probe failed"));
    }
    try {
      if (options.programs !== false) {
        this.data = program(gl, data);
        this.rgbaData = program(gl, rgbaData);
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
    this.maxTaps = 24;
    this.drawTiles = [];
    this.fallbackTiles = [];
    this.sceneHistory = [];
    this.useSerial = 0;
    this.paintTiles = this.drawTiles;
    this.labelPool = [];
    this.labels = [];
    const renderer = this;
    // `kind`: "pan" (ring shift + edge strips), "full" (whole view into the ring) or
    // "direct" (legacy draw into the bound framebuffer). `shadedPx` counts the view
    // pixels the data pass re-shaded; `bounds` is the camera the pixels show. `draws`
    // counts the frame's instanced tile draw calls (data and overlay passes),
    // `instances` the world copies they drew and `scenesDrawn` the paged scenes among them.
    this.frame = { get labels() { return renderer.frameLabels(); }, flashing: false,
      kind: "direct", shadedPx: 0, miss: null, bounds: null, snapped: false, draws: 0, instances: 0, scenesDrawn: 0 };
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
    this.stripsSinceCommit = 0;
    this.lutCopy = null;
    this.tiles = new Map();
    // Scene key (a mosaic painter's bindings; null for a single view) -> its merged geometry.
    this.scenes = new Map();
    // [tile, first staged origin, world copies] of the pass being drawn.
    this.runs = [];
    this.visible = [];
    // GPU bytes of the tiles: their textures and their scenes' geometry.
    this.bytes = 0;
    this.account(RENDERER_BYTES);
    this.defaultByteCap = caps.gpuBudgetBytes;
    this.cpuBytes = 0;
    this.byteCap = this.defaultByteCap;
    this.isRgba = false;
    // Mosaic mode: painter-ordered scene keys (bottom first). Tiles are keyed by
    // their scene's input bindings, so inserting or reordering scenes keeps residency.
    this.sceneKeys = null;
    this.sceneOrder = new Map();
    this.viewSerial = 0;
    // View serials of manifests some of whose coarse tiles this renderer skipped
    // (MAX_TEXTURE_SIZE or a Manifest v3 SKIP) or that Rust later evicted: their coarse
    // level has holes, so it may not preview them (the worker's paint mode).
    this.coarseDroppedViews = new Set();
    this.settled = false;
    // Manifest v3 executor: last applied sequence number, `group/ifd/tx/ty` -> tile key
    // (so evict/commit commands can name tiles), and counters tests assert on.
    // `divergences` counts commands naming a tile this renderer does not hold.
    this.lastSeq = 0;
    // The layer identity the resident tiles were installed under, and whether the renderer has
    // been pointed at another one since: Rust's CLEAR_LAYER / DROP_TEXTURES commands drop the
    // old tiles with the next manifest, so nothing is evicted before the submit is accepted.
    // Until then the stale tiles are simply not drawn.
    this.installedLayer = this.layerKey();
    this.stale = false;
    // Called when a non-tile byte count (the pan ring, the drawable) changes.
    this.fixedChanged = null;
    this.groupIndex = new Map();
    this.v3 = { manifests: 0, commands: 0, divergences: 0 };
    // Manifest v4 executor (./gl/paged_view.js): the page pool, the installed scene, whether
    // the installed view is paged, and its counters. `pagedVersion` counts installs (the
    // scene uniforms of each pass follow it); `fixedLevel` >= 0 pins the sampled level.
    this.pool = null;
    this.paged = null;
    this.pagedView = false;
    this.pagedVersion = 0;
    this.fixedLevel = -1;
    // Set when a failed Manifest v4 left nothing resident: the host must clear the ledger
    // too instead of asking it to roll one manifest back.
    this.residencyLost = false;
    this.v4 = { manifests: 0, commands: 0, divergences: 0 };
  }

  passList() {
    return [this.data, this.rgbaData, this.overlay, this.pagedData, this.pagedRgbaData].filter(Boolean);
  }

  /** The data program of the installed view: paged or per tile, scalar or RGBA8. */
  dataPass() {
    if (this.pagedView) return this.isRgba ? this.pagedRgbaData : this.pagedData;
    return this.isRgba ? this.rgbaData : this.data;
  }

  /** Whether a frame has data to draw (a paged scene, or tiles). */
  get drawsData() { return this.pagedView ? this.drawsPaged : this.drawTiles.length > 0; }

  /** Whether the renderer holds anything the residency ledger counts: tiles, a page pool or a scene mesh. */
  get holdsResidency() { return this.tiles.size > 0 || Boolean(this.pool?.geometry) || Boolean(this.paged); }

  /** True once after a failed Manifest v4 dropped everything: the ledger must be cleared, not rolled back. */
  takeResidencyLost() {
    const lost = this.residencyLost;
    this.residencyLost = false;
    return lost;
  }

  /** GPU bytes held outside tiles (LUT, world-copy origins, drawable, patches): Rust's ledger input. */
  fixedGpuBytes() { return this.gpuBytes - this.bytes; }

  /** A replacement engine restarts its sequence at 1. */
  resetSequence() { this.lastSeq = 0; }

  // Select single-view (null) or mosaic mode with each scene's binding key, bottom first.
  // Call before the query's manifest arrives. `eligible[i] === false` marks a scene whose
  // catalog bounds miss the camera.
  setScenes(keys, eligible = null) {
    const mosaic = Array.isArray(keys);
    const next = mosaic ? keys.map(String) : null;
    const prev = this.sceneKeys;
    if (!next !== !prev || (next && (next.length !== prev.length || next.some((k, i) => k !== prev[i])))) {
      this.invalidatePan("scenes");
    }
    this.sceneKeys = next;
    const installed = this.sceneOrder;
    this.sceneOrder = new Map();
    // A repeated binding paints at its last index whose bounds reach the camera,
    // as the planner keeps it there (A/B/A: the top A owns every valid A pixel
    // and may certify B as hidden). Each manifest then sets the index the
    // planner actually used, per tile.
    this.sceneKeys?.forEach((key, i) => {
      if (eligible?.[i] !== false || !this.sceneOrder.has(key)) this.sceneOrder.set(key, i);
    });
    // Until the next manifest, a repeated binding keeps the index the installed
    // one gave it, while that index still holds the same binding.
    for (const [key, i] of installed ?? []) {
      if (this.sceneKeys?.[i] === key && this.sceneOrder.has(key)) this.sceneOrder.set(key, i);
    }
    for (const t of this.tiles.values()) t.scene = undefined;
    this.pendingView = mosaic;
    this.markStale();
    if (mosaic && !this.stale) this.captureFallback(t => this.drawable(t));
    this.updateSceneHistory();
    this.rebuildDrawTiles();
  }

  tileKey(prefix, ifd, tx, ty) {
    const key = ifd + "/" + tx + "/" + ty;
    return prefix == null ? key : prefix + "|" + key;
  }

  syncDrawable() {
    if (!this.ownsDrawable) return;
    const bytes = (this.gl.canvas?.width || 0) * (this.gl.canvas?.height || 0) * 8;
    if (bytes !== this.drawableBytes) this.account(bytes - (this.drawableBytes ?? 0));
    this.drawableBytes = bytes;
  }

  account(delta) { (this.ledger ??= new GpuLedger()).account(delta); }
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
    this.rebuildDrawTiles();
  }

  layer(sources, expr, isRgba = false) {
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

  dropValues(t) {
    if (t.values) this.cpuBytes -= t.values.byteLength;
    t.values = null;
  }

  dropMesh(t) {
    if (t.mesh) this.cpuBytes -= t.mesh.byteLength + t.vertices.byteLength + t.indices.byteLength;
    t.mesh = t.vertices = t.indices = null;
  }

  dropTexture(t) {
    this.dropValues(t);
    if (!t.tex) return;
    if (this.panShows(t)) this.invalidatePan("evict");
    this.gl.deleteTexture(t.tex);
    this.accountTiles(-t.textureBytes);
    t.tex = t.edges = null;
    t.genRows = t.readyRows = 0;
    t.flash = -Infinity;
  }

  // The view's rows are all generated: a mosaic settles to its fine level. Which tiles
  // count as resident-and-complete is Rust's decision (COMMIT commands), not tracked here.
  commit(width, height) {
    this.streaming = false;
    if (!this.pagedView && this.stripsSinceCommit) this.invalidatePan("commit");
    this.stripsSinceCommit = 0;
    // A finished mosaic has every fine tile resident. Its coarse underlays would
    // otherwise show through the fine level's nodata, since mosaic painters discard it.
    if (this.sceneKeys) {
      this.settled = true;
      this.pendingView = false;
      this.rebuildDrawTiles();
    }
    // The view settled: reserve the ring now at the actual drawable size (if provided)
    // so the first pan frame needs no allocation and never allocates at a stale size.
    this.reservePan(width, height);
  }

  clear() {
    this.streaming = false;
    // Cleared layers hold no pixels worth caching: free the ring's VRAM now.
    this.releasePan("clear");
    for (const [key, t] of this.tiles) this.evict(key, t);
    this.syncGeometry();
    this.groupIndex?.clear();
    this.visible = [];
    // The pool, the page table and the scene mesh go with the tiles.
    this.releasePaged();
    this.rebuildDrawTiles();
    if (this.labels) this.labels.length = this.labelPool.length = 0;
  }

  dispose() {
    this.clear();
    this.releasePan("dispose");
    if (this.pan.copy) this.gl.deleteProgram(this.pan.copy.p);
    this.pan.copy = null;
    this.pan.enabled = false;
    this.gl.deleteTexture(this.lut);
    this.origins.dispose();
    this.account(-RENDERER_BYTES);
    this.lut = this.origins = null;
    for (const pass of this.passList()) this.gl.deleteProgram(pass.p);
    this.data = this.rgbaData = this.overlay = this.pagedData = this.pagedRgbaData = null;
  }

  evict(key, t) {
    if (t.level && t.view !== undefined) this.coarseDroppedViews.add(t.view);
    if (t.gkey !== undefined) this.groupIndex.delete(t.gkey);
    this.dropTexture(t);
    this.dropGeometry(t);
    this.tiles.delete(key);
  }

  // The tile's mesh leaves its scene. The scene's buffers shrink at the next syncGeometry().
  dropGeometry(t) {
    if (this.panShows(t)) this.invalidatePan("geometry");
    t.geometry?.remove(t);
    this.dropMesh(t);
    t.solidRect = undefined;
    t.cells = undefined;
  }

  // The merged geometry of the scene whose tiles carry `prefix`.
  sceneOf(prefix) {
    let scene = this.scenes.get(prefix);
    if (!scene) {
      scene = new SceneGeometry(this.gl, this.origins, (delta) => this.accountTiles(delta));
      this.scenes.set(prefix, scene);
    }
    return scene;
  }

  // Bring every scene's buffers back to its member tiles: one exactly fitting upload
  // for each scene whose tiles changed, and no GL object for a scene left without any.
  syncGeometry() {
    for (const [prefix, scene] of this.scenes) {
      if (!scene.tiles.size) {
        scene.dispose();
        this.scenes.delete(prefix);
      } else if (scene.stale) {
        scene.upload();
      }
    }
  }

  // Active mosaic painters belong to the current view and scene set.
  drawable(t) {
    return t.tex && t.view === this.viewSerial && this.sceneOrder.has(t.prefix) && (t.level === 0 || !this.settled);
  }

  rebuildDrawTiles() {
    const out = this.drawTiles ??= [];
    out.length = 0;
    if (this.stale) {
      // The next manifest clears these tiles (CLEAR_LAYER / DROP_TEXTURES): draw none of them.
      this.fallbackTiles = [];
      this.paintTiles = out;
    } else if (this.sceneKeys) {
      // Painter order: scenes bottom to top, each scene's coarse underlay before its fine level.
      for (const t of this.tiles.values()) if (this.drawable(t)) out.push(t);
      const order = this.sceneOrder;
      out.sort((a, b) => (a.scene ?? order.get(a.prefix)) - (b.scene ?? order.get(b.prefix)) || b.level - a.level);
      this.fallbackTiles = this.fallbackTiles.filter(t => t.tex && !this.drawable(t));
      const history = new Map(this.sceneHistory.map((key, i) => [key, i]));
      this.fallbackTiles.sort((a, b) => history.get(a.prefix) - history.get(b.prefix) ||
        b.level - a.level || a.view - b.view);
      // Recompute proofs on every camera/stack change: a previous contributing
      // replacement may itself have left the current view.
      for (const t of this.fallbackTiles) {
        const [x, y] = t.origin;
        t.uncovered = [solidRectangle(t) ?? [x + t.bbox[0], y + t.bbox[1], x + t.bbox[2], y + t.bbox[3]]];
      }
      for (const t of out) {
        if (!this.fallbackTiles.length) break;
        this.pruneFallback(t, false);
      }
      this.updatePaintOrder(false);
    } else {
      if (this.underlayIfd != null) {
        for (const t of this.tiles.values()) if (t.tex && t.ifd === this.underlayIfd) out.push(t);
      }
      for (const t of this.tiles.values()) if (t.tex && t.ifd === this.ifd) out.push(t);
      this.paintTiles = out;
    }
    if (this.pan?.valid && this.panSignature(this.paintTiles) !== this.pan.signature) {
      this.invalidatePan("drawList");
    }
  }

  updatePaintOrder(notify = true) {
    // Once settled, intentional holes belong to the requested scene set.
    // Retain uncovered history for the next pan without reporting it as current data.
    const preview = this.pendingView || !this.settled;
    this.paintTiles = preview && this.fallbackTiles.length
      ? this.fallbackTiles.concat(this.drawTiles)
      : this.drawTiles;
    if (notify && this.pan?.valid && this.panSignature(this.paintTiles) !== this.pan.signature) {
      this.invalidatePan("fallback");
    }
  }

  /** Install a manifest synchronously (see `manifestSteps`). */
  manifest(bytes, onDropped = null) {
    for (const _ of this.manifestSteps(bytes, onDropped));
  }

  /**
   * Incremental manifest installation: a generator that yields after the
   * command prelude (which also merges every tile's mesh into its scene's
   * geometry) and after each tile's texture is created, so a host can spread
   * 16-64-scene manifests over frame slices.
   * Until it completes, `installing` is true and `draw()` must not be called:
   * evicted tiles may still be referenced by the previous draw list. The
   * WebGL drawing buffer is preserved, so the last frame stays on screen.
   * A mosaic manifest calls `onDropped(ids)` with the manifest tile IDs of every
   * coarse tile it skips (a Manifest v3 SKIP or over MAX_TEXTURE_SIZE), once,
   * before the first yield, even when it skips none (`ids` empty), so the host
   * can tell the engine before it polls again: the engine must never count an
   * undrawn tile as a coverage witness, and counts no coarse witness at all
   * until the host acknowledges (`Abi.dropMosaicTiles`).
   */
  *manifestSteps(bytes, onDropped = null) {
    this.installing = true;
    try {
      yield* this._installManifest(bytes, onDropped);
    } catch (error) {
      // A failed install may already have evicted tiles: the draw list names none of them.
      this.rebuildDrawTiles();
      throw error;
    } finally {
      this.installing = false;
    }
  }

  // Parse a v3 header without mutating anything (readV3 in ./gl/manifest_codec.js).
  _readV3(bytes) { return readV3(bytes, this.lastSeq); }

  _groupKey(group, ifd, tx, ty) { return group + "/" + ifd + "/" + tx + "/" + ty; }

  // Execute Rust's residency decisions in order. Nothing here searches: an evict
  // names its tile, a commit acknowledges rows already generated. A command that
  // names a tile this renderer does not hold is a divergence (counted, never fatal:
  // hidden-page trims and context loss legitimately drop tiles Rust still lists).
  _applyV3(plan) {
    const allocs = new Map(), resumes = new Map();
    for (const [op, a, b, c, d] of plan.commands) {
      this.v3.commands++;
      if (op === V3_ALLOC) { allocs.set(a, b); continue; }
      if (op === V3_RESUME) { resumes.set(a, b); continue; }
      if (op === V3_SKIP) { this.skipped.add(a); continue; }
      if (op === V3_CLEAR_LAYER) { this._clearLayer(); continue; }
      if (op === V3_DROP_TEXTURES) { this._dropTextures(); continue; }
      const key = this.groupIndex.get(this._groupKey(a, b, c, d)), t = key === undefined ? undefined : this.tiles.get(key);
      if (!t) { this.v3.divergences++; continue; }
      if (op === V3_EVICT) this.evict(key, t);
      else if (op === V3_COMMIT) {
        if (!(t.tex && t.genRows === t.h)) this.v3.divergences++;
      } else throw Error("Unknown Manifest v3 command " + op);
    }
    this.lastSeq = plan.seq;
    this.v3.manifests++;
    // The manifest was accepted under the layer the renderer now holds.
    this.installedLayer = this.layerKey();
    if (this.stale) {
      this.stale = false;
      this.rebuildDrawTiles();
    }
    return { allocs, resumes };
  }

  // CLEAR_LAYER: every tile goes (the layer identity changed: mode or sources). A layer
  // that leaves the paged path also leaves its pool: the ledger counts none from here on.
  _clearLayer() {
    this._clearTiles();
    this.releasePaged();
  }

  // Every per-tile texture and mesh goes (both manifests' CLEAR_LAYER).
  _clearTiles() {
    this.releasePan("clear");
    for (const [key, t] of this.tiles) this.evict(key, t);
    this.groupIndex.clear();
    this.fallbackTiles = [];
    this.visible = [];
  }

  // DROP_TEXTURES: expression, stretch or pixel format changed; geometry stays.
  _dropTextures() {
    this.invalidatePan("layer");
    for (const t of this.tiles.values()) this.dropTexture(t);
    this.visible = [];
  }

  *_installManifest(bytes, onDropped = null) {
    // Manifest v4 (a paged single view) installs in one step: it allocates per pool, not per tile.
    if (manifestVersion(bytes) === 4) {
      this._installV4(bytes);
      return;
    }
    this.syncDrawable();
    this.streaming = true;
    const plan = this._readV3(bytes);
    bytes = plan.geometry;
    const gl = this.gl, { dv, word, mosaic, head, stride, first } = geometryLayout(bytes);
    if (mosaic !== Boolean(this.sceneKeys)) throw Error("Manifest does not match the renderer's mosaic mode");
    const count = word(head), vertexBase = first + stride * count;
    const indexBase = vertexBase + VERTEX_BYTES * word(head + 20);
    const prefixOf = (p) => {
      if (!mosaic) return null;
      const prefix = this.sceneKeys[word(p + 80)];
      if (prefix === undefined) throw Error("Mosaic manifest scene index out of range");
      return prefix;
    };
    // Rust already fitted the view to the budget: skipped underlays are named up front.
    this.skipped = new Set();
    for (const [op, a] of plan.commands) if (op === V3_SKIP) this.skipped.add(a);
    const entries = [];
    for (let i = 0; i < count; i++) {
      const p = first + i * stride, w = word(p + 16), h = word(p + 20);
      if (this.skipped.has(word(p))) continue;
      if (Math.max(w, h) + 2 > this.capabilities?.maxTextureSize) {
        if (word(p + 72) === 1) { this.skipped.add(word(p)); continue; }
        throw new GpuAllocationError("Padded native tile exceeds MAX_TEXTURE_SIZE");
      }
      entries.push({ p, key: this.tileKey(prefixOf(p), word(p + 4), word(p + 8), word(p + 12)), w, h, cells: word(p + 76),
        origin: [dv.getFloat64(p + 24, true), dv.getFloat64(p + 32, true)] });
    }
    // Tile residency wins over the pan cache: release the ring before applying
    // Manifest v3 allocations if keeping it could exceed byteCap.
    if (this.pan?.bytes) {
      const incoming = entries.reduce((sum, e) => {
        const t = this.tiles.get(e.key);
        return sum + (t?.tex && t.w === e.w && t.h === e.h ? 0 : (e.w + 2) * (e.h + 2) * 4);
      }, 0);
      if (this.gpuBytes + incoming > this.byteCap) {
        this.panStats.budgetEvictions++;
        this.releasePan("budget");
      }
    }
    const { allocs, resumes } = this._applyV3(plan);
    // A per-tile view replaces a paged one only behind a CLEAR_LAYER (applied above).
    if (this.pool?.geometry || this.paged) {
      this.v4.divergences++;
      this.releasePaged();
    }
    this.pagedView = false;
    const wanted = new Set(entries.map((e) => e.key));
    // Release every obsolete mesh before creating the first replacement. This
    // also bounds transient usage when two visible meshes trade sizes.
    for (const entry of entries) {
      const t = this.tiles.get(entry.key);
      if (!t) continue;
      if (t.w !== entry.w || t.h !== entry.h) this.evict(entry.key, t);
      // A regular grid's vertices are offsets from its origin: the planner's
      // shared IFD anchor, or a tile-local fallback at the same `cells`.
      else if (t.cells !== entry.cells || t.origin?.[0] !== entry.origin[0] ||
        t.origin?.[1] !== entry.origin[1]) this.dropGeometry(t);
    }
    // Every mesh joins its scene before the first yield, so each scene is packed once per
    // manifest: evicted tiles leave its buffers and new ones enter in the same upload.
    for (const { p, key, w, h, cells, origin } of entries) {
      let t = this.tiles.get(key);
      if (!t) {
        t = {
          key,
          prefix: prefixOf(p),
          ifd: word(p + 4),
          tx: word(p + 8),
          ty: word(p + 12),
          w,
          h,
          genRows: 0,
          readyRows: 0,
          flash: -Infinity,
          textureBytes: textureBytes(w, h),
        };
        this.tiles.set(key, t);
      }
      // Indexed meshes carry a content key. A resident pan reuses the scene's buffers.
      if (t.cells === cells) continue;
      t.origin = origin;
      t.bbox = Array.from({ length: 4 }, (_, j) => dv.getFloat32(p + 56 + j * 4, true));
      // A resident tile remeshed into the cached view changes its pixels. (Its old
      // mesh was checked against the view when dropGeometry() released it.)
      if (this.panShows(t)) this.invalidatePan("geometry");
      // Own copies: the manifest blob is released, and the scene re-packs them when its tiles change.
      t.vertices = new Float32Array(
        bytes.buffer,
        bytes.byteOffset + vertexBase + VERTEX_BYTES * word(p + 40),
        word(p + 44) * VERTEX_BYTES / Float32Array.BYTES_PER_ELEMENT,
      ).slice();
      t.ni = word(p + 52);
      t.indices = new Uint16Array(bytes.buffer, bytes.byteOffset + indexBase + 2 * word(p + 48), t.ni).slice();
      t.mesh = meshFromVertices(t.vertices);
      this.cpuBytes += t.mesh.byteLength + t.vertices.byteLength + t.indices.byteLength;
      t.cells = cells;
      this.sceneOf(t.prefix).add(t);
    }
    this.syncGeometry();
    this.cells = word(head + 4);
    this.underlayIfd = null;
    this.rowStreaming = !!word(head + 12);
    this.ifd = word(head + 16);
    this.visible = [];
    if (mosaic) this.captureFallback(t => wanted.has(t.key));
    this.viewSerial++;
    // Forget views no resident tile belongs to any more.
    const live = this.liveViews();
    this.coarseDroppedViews ??= new Set();
    for (const v of this.coarseDroppedViews) if (!live.has(v)) this.coarseDroppedViews.delete(v);
    if (mosaic && this.skipped.size) this.coarseDroppedViews.add(this.viewSerial);
    // Always, even with nothing dropped: the engine cannot tell an empty report
    // from an older host's silence, and lets coarse tiles witness other coarse
    // tiles only once acknowledged.
    if (mosaic) onDropped?.([...this.skipped]);
    this.settled = false;
    yield;
    for (let i = 0; i < count; i++) {
      if (i) yield;
      const p = first + i * stride, id = word(p), ifd = word(p + 4), tx = word(p + 8), ty = word(p + 12);
      const prefix = prefixOf(p), w = word(p + 16), h = word(p + 20), key = this.tileKey(prefix, ifd, tx, ty);
      if (this.skipped.has(id)) { this.visible[id] = null; continue; }
      if (word(p + 72) === 1 && !mosaic) this.underlayIfd = ifd;
      const t = this.tiles.get(key);
      // Rust allocates exactly the tiles lacking a texture; anything else is drift, healed below.
      if (allocs.has(id) === Boolean(t.tex)) this.v3.divergences++;
      if (allocs.has(id)) {
        t.gkey = this._groupKey(allocs.get(id), ifd, tx, ty);
        this.groupIndex.set(t.gkey, key);
      }
      if (!t.tex) {
        // worker.createTex uses texStorage2D with one mip level and NEAREST for
        // both filters. LINEAR would make integer textures incomplete.
        // Zero-initialized gutters remain nodata until a neighbour arrives.
        t.opaque = mosaic;
        t.tex = this.texture(this.isRgba ? gl.RGBA8 : gl.R32UI, w + 2, h + 2);
        const Arr = this.isRgba ? Uint8Array : Uint32Array;
        const comps = this.isRgba ? 4 : 1;
        this.accountTiles(t.textureBytes);
        t.edges = {
          left: new Arr(comps * h),
          right: new Arr(comps * h),
          top: new Arr(comps * w),
          bottom: new Arr(comps * w),
        };
        this.neighbours(t, (other, dx, dy) => this.copyEdge(other, t, -dx, -dy, 0, other.readyRows));
      }
      // Rust decides which partial textures keep their rows (RESUME, retained across a
      // superseded view) and every other texture restarts its row sequence at 0.
      const kept = resumes.get(id) ?? 0;
      if (kept > t.genRows) {
        this.v3.divergences++;
        throw Error(`Manifest v3 resumes ${kept} rows of a tile holding ${t.genRows}`);
      }
      t.retainedRows = t.genRows = kept;
      t.level = word(p + 72);
      // Only mosaic painters cap gutter consumers (see SCALAR_SAMPLING_GLSL).
      const band = mosaic ? word(p + 84) : 0, bx = band & 0xffff, by = band >>> 16;
      // A replacement manifest may move a resident tile's owner band (its pixels
      // change with no new texels or geometry): the cached view is stale.
      if (t.band && (t.band[0] !== bx || t.band[1] !== by) && this.panShows(t)) this.invalidatePan("band");
      t.band = [bx, by];
      if (mosaic) {
        // Paint where the planner placed this scene: with a repeated binding it
        // picks among the occurrences whose bounds reach the camera.
        const scene = word(p + 80);
        t.scene = scene;
        this.sceneOrder.set(prefix, scene);
      }
      t.view = this.viewSerial;
      t.lastUse = ++this.useSerial;
      this.tiles.delete(key);
      this.tiles.set(key, t);
      this.visible[id] = t;
    }
    if (mosaic) this.updateSceneHistory();
    // A warm standalone mosaic refresh whose fine tiles are all resident and complete
    // stays settled: its coarse underlays would otherwise flash in under the finished
    // view (and invalidate the pan cache twice) until commit(). Relay mirrors keep the
    // host-side ordering unchanged.
    const fine = this.visible.filter((t) => t && t.level === 0);
    if (mosaic && this.data && fine.length && fine.every((t) => t.tex && t.readyRows === t.h)) this.settled = true;
    this.rebuildDrawTiles();
  }

  neighbours(t, visit) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const other = this.tiles.get(this.tileKey(t.prefix, t.ifd, t.tx + dx, t.ty + dy));
        if (other?.tex) visit(other, dx, dy);
      }
    }
  }

  // dx,dy locate the destination relative to the source in TIFF tile space.
  copyEdge(src, dst, dx, dy, row, end) {
    if (end <= row || (dy < 0 && row !== 0) || (dy > 0 && end !== src.h)) return;
    const gl = this.gl;
    const comps = this.isRgba ? 4 : 1;
    const x = dx < 0 ? dst.w + 1 : dx > 0 ? 0 : 1;
    const y = dy < 0 ? dst.h + 1 : dy > 0 ? 0 : row + 1;
    let bytes;
    if (dy) {
      bytes = dy < 0 ? src.edges.top : src.edges.bottom;
      if (dx) bytes = dx < 0 ? bytes.subarray(0, comps) : bytes.subarray(-comps);
    } else {
      bytes = (dx < 0 ? src.edges.left : src.edges.right).subarray(comps * row, comps * end);
    }
    gl.bindTexture(gl.TEXTURE_2D, dst.tex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      x,
      y,
      dx ? 1 : src.w,
      dy ? 1 : end - row,
      this.isRgba ? gl.RGBA : gl.RED_INTEGER,
      this.isRgba ? gl.UNSIGNED_BYTE : gl.UNSIGNED_INT,
      bytes,
    );
  }

  upload(desc, values) {
    // Strips belong to the installed layer; none arrive for one the renderer has left.
    if (this.stale) return false;
    if (this.pagedView) return this._uploadPaged(desc, values);
    const [, id, ifd, tx, ty, start, count, w, h, format] = desc, t = this.visible[id];
    const expectedFormat = this.isRgba ? RGBA8_FORMAT : R32UI_FORMAT;
    const comps = this.isRgba ? 4 : 1;
    if (!t && this.skipped?.has(id)) return false;
    if (
      !t || t.ifd !== ifd || t.tx !== tx || t.ty !== ty || format !== expectedFormat || w !== t.w || h !== t.h ||
      (start !== t.genRows && (start > t.retainedRows || t.genRows !== t.retainedRows)) || !count || start + count > h || values.length !== count * w * comps
    ) {
      throw Error("Native strip differs from manifest or row sequence");
    }
    // Some hosts replay pending strips after supersession. Never write the
    // preserved prefix again, including when the replacement band size differs.
    const row = t.genRows, rows = start + count - row;
    if (rows <= 0) return false;
    if (row !== start) values = values.subarray((row - start) * w * comps);
    if (t.opaque && values.includes(0)) t.opaque = false;
    const gl = this.gl;
    // New texels (and the gutters copied into neighbours below) are not baked into
    // the ring yet: the next frame is a full draw.
    this.invalidatePan("upload");
    this.stripsSinceCommit++;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, t.tex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      1,
      row + 1,
      w,
      rows,
      this.isRgba ? gl.RGBA : gl.RED_INTEGER,
      this.isRgba ? gl.UNSIGNED_BYTE : gl.UNSIGNED_INT,
      values,
    );
    const stride = w * comps;
    for (let i = 0; i < rows; i++) {
      const dst = comps * (row + i), first = i * stride, last = first + stride - comps;
      for (let c = 0; c < comps; c++) {
        t.edges.left[dst + c] = values[first + c];
        t.edges.right[dst + c] = values[last + c];
      }
    }
    if (!this.isRgba) {
      if (!t.values) {
        t.values = new Uint32Array(w * h);
        this.cpuBytes += t.values.byteLength;
      }
      t.values.set(values, row * w);
    }
    if (!row) t.edges.top.set(values.subarray(0, stride));
    if (row + rows === h) t.edges.bottom.set(values.subarray(-stride));
    this.neighbours(t, (other, dx, dy) => this.copyEdge(t, other, dx, dy, row, row + rows));
    const end = row + rows;
    t.genRows = end;
    if (end > t.readyRows) {
      t.row = Math.max(row, t.readyRows);
      t.stripEnd = end;
      t.readyRows = end;
      t.flash = performance.now();
    }
    if (end === h) this.pruneFallback(t);
    return true;
  }

  // Draw the view `bounds` (EPSG:3857) into a width × height framebuffer. While the
  // camera moves, a pan with a sub-pixel residual snaps to the nearest whole-pixel
  // ring shift (`frame.snapped`, offset below half a pixel). An unchanged camera
  // re-presents the ring. `options.exact` (or `true`) asks for the exact camera: hosts
  // pass it once motion settles, and for readbacks. `options.repaint` shades an
  // unchanged camera in full: the worker asks when a host re-sends the same camera.
  // `options.paint === false` clears to the background without drawing tiles (a
  // mosaic whose drawable is below its coverage floor); `options.paint ===
  // "coarse"` instead paints only the coarse tiles over it (previewTiles(), with
  // `options.previewView`), a preview no fine tile contributes to. Both bypass and
  // invalidate the ring, so no retained pixel of a fine tile is shown either, and
  // neither counts as a full draw or a quality sample (frame kind "floor").
  draw(bounds, width, height, showMesh, options = false) {
    const exact = options === true || Boolean(options?.exact), repaint = Boolean(options?.repaint);
    const paint = options?.paint === "coarse" ? "coarse" : options?.paint !== false;
    const previewView = options?.previewView;
    this.syncDrawable();
    this.frame.draws = this.frame.instances = this.frame.scenesDrawn = 0;
    const gl = this.gl, now = performance.now(), pan = this.pan, stats = this.panStats;
    // A lost context draws nothing: drop the ring and report the frame, no GL work.
    if (gl.isContextLost?.()) {
      this.releasePan("contextLost");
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
    // The amber strip flash animates the overlay every frame: draw it the legacy way.
    if (!bypass && showMesh && this.drawTiles.some((t) => now - t.flash < 300 && t.origin && intersects(t, bounds))) {
      this.invalidatePan("flashing");
      bypass = "flashing";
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
      return this.drawDirect(bounds, width, height, showMesh, now, paint, previewView);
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
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target);
    }
  }

  // Legacy path: shade every view pixel straight into the bound framebuffer.
  // `paint` as for draw(): true, false (background only) or "coarse" (with
  // `previewView` as for previewTiles()).
  drawDirect(bounds, width, height, showMesh, now, paint = true, previewView = undefined) {
    const gl = this.gl;
    const x0 = bounds[0], y0 = bounds[1], x1 = bounds[2], y1 = bounds[3];
    gl.viewport(0, 0, width, height);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(BG[0], BG[1], BG[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    // Include exactly the framebuffer pixel centers inside the display cap.
    const scale = height / (y1 - y0);
    const bottomEdge = Math.max(0, Math.min(height, Math.ceil((-CAP - y0) * scale - 0.5)));
    const topEdge = Math.max(0, Math.min(height, Math.ceil((CAP - y0) * scale - 0.5)));
    gl.scissor(0, bottomEdge, width, topEdge - bottomEdge);
    gl.enable(gl.SCISSOR_TEST);
    let flashing = false;
    const dataPass = this.dataPass();
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    this.drawBounds = bounds;
    // The data and mesh-overlay passes of a preview both see only coarse tiles.
    const preview = paint === "coarse" ? this.previewTiles(previewView) : null;
    for (let i = 0; i < (showMesh ? 2 : 1); i++) {
      const pass = i === 0 ? dataPass : this.overlay;
      this.beginPass(pass, dataPass, x1 - x0, y1 - y0);
      if (paint) flashing = this.drawPassTiles(pass, dataPass, mx, my, bounds, now, preview) || flashing;
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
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
  beginPass(pass, dataPass, spanX, spanY) {
    const gl = this.gl;
    if (pass === dataPass && this.pagedView) return this._beginPagedPass(pass, spanX, spanY);
    gl.useProgram(pass.p);
    gl.uniform2f(pass.u_scale, 2 / spanX, 2 / spanY);
    if (pass === dataPass) {
      gl.uniform3fv(pass.u_bg, BG);
      gl.uniform1i(pass.u_bilinear, +this.bilinear);
      gl.uniform1i(pass.u_max_taps, this.maxTaps);
      gl.uniform1i(pass.u_tile, 0);
      if (!this.isRgba) {
        gl.uniform1i(pass.u_reveal, +Boolean(this.sceneKeys));
        gl.uniform2fv(pass.u_ramp, this.ramp);
        gl.uniform1i(pass.u_discrete, +Boolean(this.discrete));
        gl.uniform1i(pass.u_lut, 1);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.lut);
      }
    } else {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }
  }

  // Draw every world copy of every tile that meets `cull` = [x0, y0, x1, y1], relative
  // to the camera center (mx, my): one instanced draw per tile. Returns whether an
  // overlay strip is still flashing. `list` overrides the tiles of both passes (a coarse
  // preview).
  drawPassTiles(pass, dataPass, mx, my, cull, now, list = null) {
    // A paged view is one scene: one instanced draw, whatever its tiles and levels.
    if (this.pagedView) return this._drawPagedScene(pass, dataPass, mx, my, cull);
    const gl = this.gl, origins = this.origins, runs = this.runs;
    const x0 = cull[0], y0 = cull[1], x1 = cull[2], y1 = cull[3];
    const glow = (t) => Math.max(0, 1 - (now - t.flash) / 300);
    let flashing = false;
    const tiles = list ?? (pass === dataPass ? (this.paintTiles ?? this.drawTiles) : this.drawTiles);
    // Stage the camera-relative origin of every visible copy first, in doubles, so the
    // pass uploads its instances once.
    origins.begin();
    runs.length = 0;
    for (let j = 0; j < tiles.length; j++) {
      const t = tiles[j];
      const ox = t.origin[0], oy = t.origin[1];
      const left = t.bbox[0], bottom = t.bbox[1], right = t.bbox[2], top = t.bbox[3];
      if (oy + top < y0 || oy + bottom > y1) continue;
      // A tile without a world copy in range draws nothing; the overlay pass still
      // reports its flashing strip.
      if (pass !== dataPass) flashing ||= glow(t) > 0;
      const first = Math.ceil((x0 - ox - right) / WORLD), last = Math.floor((x1 - ox - left) / WORLD);
      if (first > last) continue;
      const start = origins.count;
      for (let k = first; k <= last; k++) {
        const x = ox + k * WORLD;
        const dx = x - mx, dy = oy - my;
        const hx = Math.fround(dx), hy = Math.fround(dy);
        origins.push(hx, hy, Math.fround(dx - hx), Math.fround(dy - hy));
      }
      runs.push(t, origins.run(start), last - first + 1);
    }
    origins.bind();
    let scene = null;
    for (let j = 0; j < runs.length; j += 3) {
      const t = runs[j];
      if (pass === dataPass && t.readyRows) t.lastUse = ++this.useSerial;
      if (t.geometry !== scene) gl.bindVertexArray((scene = t.geometry).vao);
      gl.uniform2f(pass.u_size, t.w, t.h);
      gl.uniform1f(pass.u_ready, t.readyRows);
      if (pass === dataPass) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, t.tex);
        if (!this.isRgba) gl.uniform2i(pass.u_band, t.band?.[0] ?? 0, t.band?.[1] ?? 0);
      } else {
        gl.uniform1f(pass.u_cells, (t.cells & 0x80000000) ? this.cells : t.cells);
        gl.uniform3f(pass.u_strip, t.row ?? 0, t.stripEnd ?? 0, glow(t));
      }
      this.drawCopies(t, runs[j + 1], runs[j + 2]);
    }
    return flashing;
  }

  // Draw tile `t` at the `count` world copies staged from origin record `first`: one
  // instanced draw (more only past MAX_INSTANCES copies). The tile's scene vertex array
  // and the origin buffer are bound.
  drawCopies(t, first, count) {
    const gl = this.gl, scene = t.geometry, frame = this.frame;
    for (let n; count > 0; first += n, count -= n) {
      n = Math.min(count, MAX_INSTANCES);
      scene.pointInstances(this.origins.locate(first, n));
      gl.drawElementsInstanced(gl.TRIANGLES, t.ni, scene.indexType, t.indexOffset, n);
      frame.draws++;
      frame.instances += n;
    }
  }

}

// The ./gl/ mixins' methods and accessors become NativeRenderer prototype members with
// their own property descriptors, exactly as if declared in the class body above.
for (const mixin of [PanCache, FallbackCoverage, TileQueries, PagedView]) {
  for (const [name, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(mixin.prototype))) {
    if (name === "constructor") continue;
    if (Object.hasOwn(NativeRenderer.prototype, name)) throw Error("NativeRenderer." + name + " is defined twice");
    Object.defineProperty(NativeRenderer.prototype, name, descriptor);
  }
}
