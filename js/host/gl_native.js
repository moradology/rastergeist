import { CAP, WORLD } from "../geo/mercator.js";
import {
  BG, COLOR_LOOKUP_GLSL, DF64_GLSL, MESH_OVERLAY_FS, RGBA_FS, SCALAR_FS, SCALAR_SAMPLING_GLSL, TILE_VS,
  createTexture, linkProgram, probe, program,
} from "./gl/programs.js";
import { ManifestReader, VERTEX_BYTES } from "./gl/manifest_codec.js";
import { PAN_TELEMETRY_IDLE, PanCache, isPan } from "./gl/pan_cache.js";
import {
  FallbackCoverage, TileQueries, decodeR32ui, intersects, meshFromVertices, meshPixel, solidRectangle,
} from "./gl/coverage.js";

// Public surface: the shader chunks, program/texture helpers and CPU inspection
// helpers live in ./gl/ and are re-exported unchanged.
export {
  COLOR_LOOKUP_GLSL, DF64_GLSL, MESH_OVERLAY_FS, PAN_TELEMETRY_IDLE, SCALAR_SAMPLING_GLSL,
  createTexture, decodeR32ui, linkProgram, meshFromVertices, meshPixel, program,
};

const RGBA8_FORMAT = 0; // rg_core::PixelFormat::Rgba8 strip ABI
const R32UI_FORMAT = 3; // rg_core::PixelFormat::R32ui strip ABI
// Both RGBA8 and R32UI use four bytes per texel, including the one-texel gutter.
const textureBytes = (w, h) => (w + 2) * (h + 2) * Uint32Array.BYTES_PER_ELEMENT;

// Index 255 is reserved for primitive restart. The common 8-cell grid
// has only 81 vertices, so single-byte indices preserve the exact topology.
const gridWords = cells => (cells + 1) ** 2 <= 255 ? Uint8Array : Uint16Array;
const LUT_BYTES = 256 * 4;
export class GpuLedger {
  bytes = 0;
  peak = 0;
  account(delta) {
    this.bytes += delta;
    this.peak = Math.max(this.peak, this.bytes);
  }
}
export class NativeBudgetError extends Error {}

function buffer(gl, target, bytes) {
  const buf = gl.createBuffer();
  if (!buf) throw Error("Cannot allocate GL buffer");
  try {
    gl.bindBuffer(target, buf);
    gl.bufferData(target, bytes, gl.STATIC_DRAW);
    return buf;
  } catch (error) {
    gl.deleteBuffer(buf);
    throw error;
  }
}

export class NativeRenderer {
  static capabilities(gl, profile = {}, ledger) {
    const caps = gl ? probe(gl, ledger) : { tested: false, reason: "WebGL2 unavailable" };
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
  constructor(gl, createTexture, caps, ledger, options = {}) {
    this.ledger = ledger ?? new GpuLedger();
    this.ownsDrawable = !ledger;
    this.gl = gl;
    this.syncDrawable();
    caps ??= NativeRenderer.capabilities(gl, {}, this.ledger);
    if (caps.reason) throw Error(caps.reason);
    this.texture = createTexture;
    this.data = this.rgbaData = this.overlay = null;
    try {
      if (options.programs !== false) {
        this.data = program(gl, SCALAR_FS);
        this.rgbaData = program(gl, RGBA_FS);
        this.overlay = program(gl, MESH_OVERLAY_FS, TILE_VS, true);
      }
      this.df64Verified = caps.df64Verified ?? false;
      this.lut = createTexture(gl.RGBA8, 256, 1);
    } catch (error) {
      for (const pass of [this.data, this.rgbaData, this.overlay]) if (pass) gl.deleteProgram(pass.p);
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
    // pixels the data pass re-shaded; `bounds` is the camera the pixels show.
    this.frame = { get labels() { return renderer.frameLabels(); }, flashing: false,
      kind: "direct", shadedPx: 0, miss: null, bounds: null, snapped: false };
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
    this.shared = new Map();
    this.visible = [];
    this.bytes = this.sharedBytes = 0;
    this.account(LUT_BYTES);
    this.defaultByteCap = caps.gpuBudgetBytes;
    this.cpuBytes = 0;
    this.byteCap = this.defaultByteCap;
    this.isRgba = false;
    // Mosaic mode: painter-ordered scene keys (bottom first). Tiles are keyed by
    // their scene's input bindings, so inserting or reordering scenes keeps residency.
    this.sceneKeys = null;
    this.sceneOrder = new Map();
    this.viewSerial = 0;
    // View serials of manifests some of whose coarse tiles the host skipped
    // (MAX_TEXTURE_SIZE or budget) or later evicted: their coarse level has
    // holes, so it may not preview them (worker paintMode()).
    this.coarseDroppedViews = new Set();
    this.settled = false;
  }

  // Select single-view (null) or mosaic mode with each scene's binding key, bottom first.
  // Call before have() and before the query's manifest arrives.
  // `eligible[i] === false` marks a scene whose catalog bounds miss the camera.
  setScenes(keys, eligible = null) {
    const mosaic = Array.isArray(keys);
    if (mosaic !== Boolean(this.sceneKeys)) this.clear();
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
    if (mosaic) this.captureFallback(t => this.drawable(t));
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
  get gpuBytes() { return this.ledger?.bytes ?? 0; }
  get peakGpuBytes() { return this.ledger?.peak ?? 0; }

  layer(sources, expr, isRgba = false) {
    const rgba = Boolean(isRgba);
    if (expr !== this.expr || sources !== this.sources || rgba !== this.isRgba) {
      this.invalidatePan("layer");
      this.visible = [];
      for (const [key, t] of this.tiles) {
        if (sources !== this.sources) this.evict(key, t);
        else this.dropTexture(t);
      }
      this.rebuildDrawTiles();
    }
    this.sources = sources;
    this.expr = expr;
    this.isRgba = rgba;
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
    if (t.mesh) this.cpuBytes -= t.mesh.byteLength + (t.ownIndices ? t.indices.byteLength : 0);
    t.mesh = t.indices = null;
  }

  dropTexture(t) {
    this.dropValues(t);
    if (!t.tex) return;
    if (this.panShows(t)) this.invalidatePan("evict");
    this.gl.deleteTexture(t.tex);
    this.bytes -= t.textureBytes;
    this.account(-t.textureBytes);
    t.tex = t.edges = null;
    t.complete = false;
    t.genRows = t.readyRows = 0;
    t.flash = -Infinity;
  }

  // An explicit abort destroys the decoder which would validate these prefixes.
  // Keep their pixels drawable until the next stream overwrites them.
  abandonPartialRows() {
    for (const t of this.tiles.values()) {
      if (!t.complete) {
        t.genRows = 0;
        t.opaque = Boolean(this.sceneKeys);
      }
    }
  }

  // Only publish complete textures to the next query after the compressed
  // ranges finish successfully (edge-tile padding can still fail to decode).
  commit(width, height) {
    this.streaming = false;
    if (this.stripsSinceCommit) this.invalidatePan("commit");
    this.stripsSinceCommit = 0;
    for (const t of this.visible) {
      if (t && t.genRows === t.h) t.complete = true;
    }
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

  // Resident tile records: [ifd, tx, ty] per tile, or [scene, ifd, tx, ty] in mosaic mode
  // (the scene index in the current painter order, for rg_submit_native_mosaic_3857).
  have(certifyCoverage = false) {
    const keys = [];
    for (const t of this.tiles.values()) {
      if (!t.complete) continue;
      if (!this.sceneKeys) keys.push(t.ifd, t.tx, t.ty);
      else if (this.sceneOrder.has(t.prefix)) {
        let scene = this.sceneOrder.get(t.prefix);
        // A mosaic painter discards only when its owning texel is zero. Gutter
        // taps change the interpolated value, never ownership. Filtering still
        // requires neighbours of any exposed lower tile.
        if (certifyCoverage && t.opaque) scene += this.bilinear ? 0xc0000000 : 0x80000000;
        keys.push(scene, t.ifd, t.tx, t.ty);
      }
    }
    return keys;
  }

  clear() {
    this.streaming = false;
    // Cleared layers hold no pixels worth caching: free the ring's VRAM now.
    this.releasePan("clear");
    for (const [key, t] of this.tiles) this.evict(key, t);
    this.visible = [];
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
    this.account(-LUT_BYTES);
    this.lut = null;
    for (const pass of [this.data, this.rgbaData, this.overlay]) if (pass) this.gl.deleteProgram(pass.p);
    this.data = this.rgbaData = this.overlay = null;
  }

  evict(key, t) {
    if (t.level && t.view !== undefined) this.coarseDroppedViews.add(t.view);
    this.dropTexture(t);
    this.dropGeometry(t);
    this.tiles.delete(key);
  }

  dropGeometry(t) {
    if (this.panShows(t)) this.invalidatePan("geometry");
    this.dropMesh(t);
    t.solidRect = undefined;
    const gl = this.gl;
    gl.deleteVertexArray(t.vao ?? null);
    if (t.vbo) {
      gl.deleteBuffer(t.vbo);
      this.account(-t.vertexBytes);
    }
    if (t.ebo) {
      gl.deleteBuffer(t.ebo);
      this.account(t.vertexBytes - t.geometryBytes);
    }
    t.vao = t.vbo = t.ebo = null;
    this.bytes -= t.geometryBytes;
    const grid = this.shared.get(t.cells);
    if (grid && --grid.users === 0) {
      gl.deleteBuffer(grid.buffer);
      this.sharedBytes -= grid.bytes;
      this.account(-grid.bytes);
      this.shared.delete(t.cells);
    }
    t.geometryBytes = 0;
    t.cells = undefined;
  }

  // Background trim. Tiles win over the pan cache, so its ring is released first.
  trim(bounds) {
    this.releasePan("trim");
    for (const [key, t] of this.tiles) {
      const level = this.sceneKeys ? !this.drawable(t) || t.level !== 0 : t.ifd !== this.ifd;
      if (level || !(bounds ? intersects(t, bounds) : this.visible.includes(t))) {
        this.evict(key, t);
      }
    }
    for (let i = 0; i < this.visible.length; i++) {
      if (!this.visible[i]?.tex) this.visible[i] = null;
    }
    this.underlayIfd = null;
    this.rebuildDrawTiles();
  }

  // Active mosaic painters belong to the current view and scene set.
  drawable(t) {
    return t.tex && t.view === this.viewSerial && this.sceneOrder.has(t.prefix) && (t.level === 0 || !this.settled);
  }

  rebuildDrawTiles() {
    const out = this.drawTiles ??= [];
    out.length = 0;
    if (this.sceneKeys) {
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

  // Coarse tiles only, in painter order: a mosaic's preview below its coverage
  // floor. The worker asks for this only when no coarse tile was omitted on
  // fine evidence or cancelled through the padded screen grid (only exact
  // coarse witnesses, valid at any size) and none was dropped here
  // (coarseDropped), so no fine tile's proof is at stake and hidden coarse
  // tiles leave no hole. Settled frames drop underlays from
  // drawTiles, so collect the current manifest's from residency. Fallback
  // underlays still painted stay beneath them, but only those of a view
  // `previewView(view)` certifies the same way and that lost no coarse tile.
  previewTiles(previewView = () => false) {
    if (!this.sceneKeys) return [];
    const order = this.sceneOrder, current = [];
    for (const t of this.tiles.values()) {
      if (t.level !== 0 && t.tex && t.view === this.viewSerial && order.has(t.prefix)) current.push(t);
    }
    current.sort((a, b) => (a.scene ?? order.get(a.prefix)) - (b.scene ?? order.get(b.prefix)));
    const fallback = this.showsFallback ? this.fallbackTiles.filter(t => t.level !== 0 && t.tex &&
      !this.coarseDroppedViews.has(t.view) && previewView(t.view)) : [];
    return fallback.concat(current);
  }

  // View serials of resident tiles: the manifests whose tiles may still paint.
  liveViews() {
    const views = new Set();
    for (const t of this.tiles.values()) if (t.view !== undefined) views.add(t.view);
    return views;
  }

  // Whether frames paint fallback tiles of an earlier manifest below the current ones.
  get showsFallback() {
    return Boolean(this.sceneKeys) && this.paintTiles !== this.drawTiles;
  }

  grid(n) {
    if (!this.shared.has(n)) {
      const indices = [];
      for (let y = 0; y < n; y++) {
        for (let x = 0; x < n; x++) {
          const a = y * (n + 1) + x, b = a + 1, c = b + n + 1, d = c - 1;
          indices.push(a, b, c, a, c, d);
        }
      }
      const words = gridWords(n).from(indices);
      this.shared.set(n, { buffer: buffer(this.gl, this.gl.ELEMENT_ARRAY_BUFFER, words), words, users: 0, bytes: words.byteLength });
      this.account(words.byteLength);
      this.sharedBytes = (this.sharedBytes ?? 0) + words.byteLength;
    }
    const grid = this.shared.get(n);
    grid.users++;
    return grid;
  }

  /** Install a manifest synchronously (see `manifestSteps`). */
  manifest(bytes, fitFramebuffer, reserve = 0, onDropped = null) {
    for (const _ of this.manifestSteps(bytes, fitFramebuffer, reserve, onDropped));
  }

  /**
   * Incremental manifest installation: a generator that yields after the
   * budget/eviction prelude and after each tile's geometry and texture are
   * created, so a host can spread 16-64-scene manifests over frame slices.
   * Until it completes, `installing` is true and `draw()` must not be called:
   * evicted tiles may still be referenced by the previous draw list. The
   * WebGL drawing buffer is preserved, so the last frame stays on screen.
   * `reserve` bytes are charged on top of the current drawable, e.g. to grow
   * it to a minimum size after installation. Offscreen tiles are evicted for them.
   * A mosaic manifest calls `onDropped(ids)` with the manifest tile IDs of
   * every coarse tile it skips (over MAX_TEXTURE_SIZE or the GPU budget),
   * once, before the first yield, even when it skips none (`ids` empty), so
   * the host can tell the engine before it polls again: the engine must never
   * count an undrawn tile as a coverage witness, and counts no coarse
   * witness at all until the host acknowledges (rg_mosaic_drop_coarse_tiles).
   */
  *manifestSteps(bytes, fitFramebuffer, reserve = 0, onDropped = null) {
    this.installing = true;
    try {
      yield* this._installManifest(bytes, fitFramebuffer, reserve, onDropped);
    } finally {
      this.installing = false;
    }
  }

  *_installManifest(bytes, fitFramebuffer, reserve = 0, onDropped = null) {
    this.syncDrawable();
    this.streaming = true;
    const gl = this.gl, m = new ManifestReader(bytes), mosaic = m.mosaic;
    if (mosaic !== Boolean(this.sceneKeys)) throw Error("Manifest does not match the renderer's mosaic mode");
    const count = m.layout();
    const prefixOf = (rec) => {
      if (!mosaic) return null;
      const prefix = this.sceneKeys[rec.scene];
      if (prefix === undefined) throw Error("Mosaic manifest scene index out of range");
      return prefix;
    };
    // Reserve the new visible set before allocating. Evict offscreen results in
    // Map order so a pan never needs both full working sets at once.
    const entries = [], wanted = new Set(), grids = new Map();
    // Start with the final allocation for each requested tile, plus retained neighbours.
    // Tile residency always wins over the pan cache: budget the tiles as if its ring
    // were already released, then keep the ring only if everything still fits.
    // `reserve` is charged on top (e.g. the drawable's coverage floor).
    let total = this.gpuBytes - this.bytes - (this.sharedBytes ?? 0) - (this.pan?.bytes ?? 0) + reserve;
    const charge = (bytes, cells, sign) => {
      total += sign * bytes;
      if (!(cells & 0x80000000)) {
        const refs = (grids.get(cells) ?? 0) + sign;
        if (refs === 0 || (refs === 1 && sign === 1)) total += sign * 6 * cells * cells * gridWords(cells).BYTES_PER_ELEMENT;
        grids.set(cells, refs);
      }
    };
    const fits = () => total <= this.byteCap;
    this.skipped = new Set();
    for (let i = 0; i < count; i++) {
      const rec = m.record(i), w = rec.w, h = rec.h;
      if (Math.max(w, h) + 2 > this.capabilities?.maxTextureSize) {
        if (rec.level === 1) { this.skipped.add(rec.id); continue; }
        throw new NativeBudgetError("Padded native tile exceeds MAX_TEXTURE_SIZE");
      }
      const key = this.tileKey(prefixOf(rec), rec.ifd, rec.tx, rec.ty);
      entries.push({ key, w, h, id: rec.id, cells: rec.cells, underlay: rec.level === 1,
        origin: rec.origin,
        bytes: textureBytes(w, h) + rec.nv * VERTEX_BYTES + (rec.cells & 0x80000000 ? rec.ni * 2 : 0) });
      wanted.add(key);
      const entry = entries.at(-1);
      charge(entry.bytes, entry.cells, 1);
    }
    const offscreen = [];
    for (const [key, t] of this.tiles) {
      if (wanted.has(key)) continue;
      const bytes = t.geometryBytes + (t.tex ? t.textureBytes : 0);
      charge(bytes, t.cells, 1);
      offscreen.push({ key, bytes, cells: t.cells, lastUse: t.lastUse });
    }
    const evictions = [];
    if (!fits()) offscreen.sort((a, b) => a.lastUse - b.lastUse);
    for (const entry of offscreen) {
      if (fits()) break;
      evictions.push(entry.key);
      charge(entry.bytes, entry.cells, -1);
    }
    for (const entry of entries) {
      if (fits()) break;
      if (!entry.underlay) continue;
      this.skipped.add(entry.id);
      if (this.tiles.has(entry.key)) evictions.push(entry.key);
      charge(entry.bytes, entry.cells, -1);
    }
    if (!fits() && fitFramebuffer && total > this.byteCap) {
      total -= fitFramebuffer(total - this.byteCap);
    }
    // Free the ring before the first tile allocation, so the peak never counts both.
    if (this.pan?.bytes && total + this.pan.bytes > this.byteCap) {
      this.panStats.budgetEvictions++;
      this.releasePan("budget");
    }
    if (!fits()) throw new NativeBudgetError("Visible native tiles exceed the GPU cache budget");
    for (const key of evictions) this.evict(key, this.tiles.get(key));
    // Release every obsolete mesh before creating the first replacement. This
    // also bounds transient usage when two visible meshes trade sizes.
    for (const entry of entries) {
      const t = this.tiles.get(entry.key);
      if (!t) continue;
      if (t.w !== entry.w || t.h !== entry.h) this.evict(entry.key, t);
      // A regular grid's vertices are offsets from its origin: the planner's
      // shared IFD origin, or a tile-local fallback at the same `cells`.
      else if (t.cells !== entry.cells || t.origin?.[0] !== entry.origin[0] ||
        t.origin?.[1] !== entry.origin[1]) this.dropGeometry(t);
    }
    this.cells = m.cells;
    this.underlayIfd = null;
    this.rowStreaming = m.rowStreaming;
    this.ifd = m.ifd;
    this.visible = [];
    if (mosaic) this.captureFallback(t => wanted.has(t.key));
    this.viewSerial++;
    // Forget views no resident tile belongs to any more.
    const live = this.liveViews();
    for (const v of this.coarseDroppedViews) if (!live.has(v)) this.coarseDroppedViews.delete(v);
    if (mosaic && this.skipped.size) this.coarseDroppedViews.add(this.viewSerial);
    // Always, even with nothing dropped: the engine cannot tell an empty
    // report from an older host's silence, and lets coarse tiles witness
    // other coarse tiles only once acknowledged.
    if (mosaic) onDropped?.([...this.skipped]);
    this.settled = false;
    yield;
    for (let i = 0; i < count; i++) {
      if (i) yield;
      const rec = m.record(i), id = rec.id, ifd = rec.ifd, tx = rec.tx, ty = rec.ty;
      const prefix = prefixOf(rec), w = rec.w, h = rec.h, key = this.tileKey(prefix, ifd, tx, ty);
      const ni = rec.ni, cells = rec.cells;
      if (this.skipped.has(id)) { this.visible[id] = null; continue; }
      if (rec.level === 1 && !mosaic) this.underlayIfd = ifd;
      let t = this.tiles.get(key);
      if (!t) {
        t = {
          key,
          prefix,
          ifd,
          tx,
          ty,
          w,
          h,
          genRows: 0,
          readyRows: 0,
          flash: -Infinity,
          geometryBytes: 0,
          textureBytes: textureBytes(w, h),
        };
        this.tiles.set(key, t);
      }
      // Indexed meshes carry a content key. A resident pan reuses both buffers.
      if (t.cells !== cells) {
        t.origin = rec.origin;
        t.bbox = rec.bbox;
        // A resident tile remeshed into the cached view changes its pixels. (Its old
        // mesh was checked against the view when dropGeometry() released it.)
        if (this.panShows(t)) this.invalidatePan("geometry");
        const verts = m.vertices(rec);
        const idx = m.indices(rec);
        t.vao = gl.createVertexArray();
        if (!t.vao) throw Error("Cannot allocate GL vertex array");
        gl.bindVertexArray(t.vao);
        t.vbo = buffer(gl, gl.ARRAY_BUFFER, verts);
        t.vertexBytes = verts.byteLength;
        t.geometryBytes = verts.byteLength;
        this.bytes += verts.byteLength;
        this.account(verts.byteLength);
        for (const a of [0, 1, 2]) {
          gl.enableVertexAttribArray(a);
          gl.vertexAttribPointer(a, 2, gl.FLOAT, false, VERTEX_BYTES, 8 * a);
        }
        const grid = (cells & 0x80000000) ? null : this.grid(cells);
        t.cells = cells;
        t.ebo = grid ? null : buffer(gl, gl.ELEMENT_ARRAY_BUFFER, idx);
        if (!grid) {
          t.geometryBytes += idx.byteLength;
          this.bytes += idx.byteLength;
          this.account(idx.byteLength);
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.ebo ?? grid.buffer);
        gl.bindVertexArray(null);
        // Own copies so the manifest blob can be released; regular grids share their indices.
        t.mesh = meshFromVertices(verts);
        t.ownIndices = !grid;
        t.indices = grid ? grid.words : idx.slice();
        this.cpuBytes += t.mesh.byteLength + (grid ? 0 : t.indices.byteLength);
        t.indexType = grid && gridWords(cells) === Uint8Array ? gl.UNSIGNED_BYTE : gl.UNSIGNED_SHORT;
        t.ni = ni;
      }
      if (!t.tex) {
        // worker.createTex uses texStorage2D with one mip level and NEAREST for
        // both filters. LINEAR would make integer textures incomplete.
        // Zero-initialized gutters remain nodata until a neighbour arrives.
        t.opaque = mosaic;
        t.tex = this.texture(this.isRgba ? gl.RGBA8 : gl.R32UI, w + 2, h + 2);
        const Arr = this.isRgba ? Uint8Array : Uint32Array;
        const comps = this.isRgba ? 4 : 1;
        this.bytes += t.textureBytes;
        this.account(t.textureBytes);
        t.edges = {
          left: new Arr(comps * h),
          right: new Arr(comps * h),
          top: new Arr(comps * w),
          bottom: new Arr(comps * w),
        };
        this.neighbours(t, (other, dx, dy) => this.copyEdge(other, t, -dx, -dy, 0, other.readyRows));
      }
      t.retainedRows = t.genRows;
      t.level = rec.level;
      // Only mosaic painters cap gutter consumers (see SCALAR_SAMPLING_GLSL).
      const band = mosaic ? rec.band : 0, bx = band & 0xffff, by = band >>> 16;
      // A replacement manifest may move a resident tile's owner band (its pixels
      // change with no new texels or geometry): the cached view is stale.
      if (t.band && (t.band[0] !== bx || t.band[1] !== by) && this.panShows(t)) this.invalidatePan("band");
      t.band = [bx, by];
      if (mosaic) {
        // Paint where the planner placed this scene: with a repeated binding it
        // picks among the occurrences whose bounds reach the camera.
        const scene = rec.scene;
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
    if (mosaic && this.data && fine.length && fine.every((t) => t.complete)) this.settled = true;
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
  // "coarse"` instead paints only the coarse tiles over it (previewTiles()), a
  // preview no fine tile contributes to. Both bypass and invalidate the ring,
  // so no retained pixel of a fine tile is shown either, and neither counts as
  // a full draw or a quality sample (frame kind "floor").
  draw(bounds, width, height, showMesh, options = false) {
    const exact = options === true || Boolean(options?.exact), repaint = Boolean(options?.repaint);
    const paint = options?.paint === "coarse" ? "coarse" : options?.paint !== false;
    const previewView = options?.previewView;
    this.syncDrawable();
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
    const dataPass = this.isRgba ? this.rgbaData : this.data;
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
  // to the camera center (mx, my). Returns whether an overlay strip is still flashing.
  // `list` overrides the tiles of both passes (a coarse preview).
  drawPassTiles(pass, dataPass, mx, my, cull, now, list = null) {
    const gl = this.gl;
    const x0 = cull[0], y0 = cull[1], x1 = cull[2], y1 = cull[3];
    let flashing = false;
    const tiles = list ?? (pass === dataPass ? (this.paintTiles ?? this.drawTiles) : this.drawTiles);
    for (let j = 0; j < tiles.length; j++) {
      const t = tiles[j];
      const ox = t.origin[0], oy = t.origin[1];
      const left = t.bbox[0], bottom = t.bbox[1], right = t.bbox[2], top = t.bbox[3];
      if (oy + top < y0 || oy + bottom > y1) continue;
      const first = Math.ceil((x0 - ox - right) / WORLD), last = Math.floor((x1 - ox - left) / WORLD);
      // The data pass skips tiles without a world copy in range before binding anything;
      // the overlay pass still visits them to report a flashing strip.
      if (pass === dataPass && first > last) continue;
      if (pass === dataPass && t.readyRows) t.lastUse = ++this.useSerial;
      gl.bindVertexArray(t.vao);
      gl.uniform2f(pass.u_size, t.w, t.h);
      gl.uniform1f(pass.u_ready, t.readyRows);
      if (pass === dataPass) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, t.tex);
        if (!this.isRgba) gl.uniform2i(pass.u_band, t.band?.[0] ?? 0, t.band?.[1] ?? 0);
      } else {
        const glow = Math.max(0, 1 - (now - t.flash) / 300);
        flashing ||= glow > 0;
        gl.uniform1f(pass.u_cells, (t.cells & 0x80000000) ? this.cells : t.cells);
        gl.uniform3f(pass.u_strip, t.row ?? 0, t.stripEnd ?? 0, glow);
      }
      for (let k = first; k <= last; k++) {
        const x = ox + k * WORLD;
        const dx = x - mx, dy = oy - my;
        const hx = Math.fround(dx), hy = Math.fround(dy);
        gl.uniform2f(pass.u_origin_hi, hx, hy);
        gl.uniform2f(pass.u_origin_lo, Math.fround(dx - hx), Math.fround(dy - hy));
        gl.drawElements(gl.TRIANGLES, t.ni, t.indexType, 0);
      }
    }
    return flashing;
  }

}

// Pan-cache and inspection methods are defined in ./gl/ and installed as own
// prototype methods, exactly as if declared in the class body above.
for (const mixin of [PanCache, FallbackCoverage, TileQueries]) {
  for (const [name, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(mixin.prototype))) {
    if (name === "constructor") continue;
    if (Object.hasOwn(NativeRenderer.prototype, name)) throw Error("NativeRenderer." + name + " is defined twice");
    Object.defineProperty(NativeRenderer.prototype, name, descriptor);
  }
}
