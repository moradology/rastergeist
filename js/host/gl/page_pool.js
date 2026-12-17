// GPU virtual page pool of the native renderer (js/host/gl_native.js), the host half of
// Manifest v4: one immutable TEXTURE_2D_ARRAY of fixed-size pages and one R32UI page-table
// texture that maps (level, page x, page y) to (slot, ready rows).
//
// Pure execution. Rust's residency ledger owns the pool: it sizes it, hands out every slot,
// places every window and names every page that leaves. This module allocates what POOL says,
// writes the page table entries the commands name, routes strips into the slots their pages
// are mapped to, and counts the rows that arrived. It never chooses a slot, a page to drop or
// a pool size, and it reports nothing back.
//
//   page  (px, py): texels [px·P, (px+1)·P) × [py·P, (py+1)·P) of one level (IFD lattice)
//   slot  s:        layer s >> 2a, atlas cell s & (4^a − 1), cell origin ((c & (2^a−1))·P, (c >> a)·P)
//   entry:          slot | ready << 15 | VALID << 24, at ((px mod W), (py mod W)) of its window
//
// Every sample is a manual texelFetch (NEAREST; integer textures cannot filter), so atlas
// cells need no padding and pages need no gutters.
import { GpuAllocationError, checkedAllocation, createTexture } from "./programs.js";
import { V4_FORMATS, V4_COMMIT, V4_EVICT, V4_MAP, V4_UNMAP, V4_WIN, V4_WIN_FREE } from "./manifest_codec.js";
import { withPackState, withReadFbo, withUnpackState } from "./gl_scope.js";

/** Page-table entry: slot in bits 0..14, ready rows in bits 15..23, VALID in bit 24. */
export const PT_READY_SHIFT = 15, PT_VALID = 1 << 24;
/** Texture units of the paged passes (gl.TEXTURE0..2): the pool, the colour ramp and the page table. */
export const POOL_UNIT = 0, LUT_UNIT = 1, PAGE_TABLE_UNIT = 2;
/** Outcome of a direct bitmap upload into the RGBA8 page pool. */
export const UPLOAD_STATUS = Object.freeze({
  WRITTEN: "written",
  SKIPPED: "skipped",
  FALLBACK: "fallback",
  CONTEXT_LOST: "context_lost",
});

/** Decode a POOL command's words into the pool and page-table geometry. */
export function poolGeometry([op, a, layers, c, rows]) {
  const format = V4_FORMATS[a >>> 16];
  if (!format) throw Error("Invalid POOL format");
  return { pageLog2: a & 0xff, atlasLog2: (a >>> 8) & 0xff, rgba: format === "RGBA8", layers,
    ...(op >>> 8 || a >>> 16 > 1 ? {poolId: op >>> 8, format} : {}),
    sideLog2: c & 0xffff, colsLog2: c >>> 16, rows };
}
/** `texStorage3D` bytes of the pool: R32UI and RGBA8 are both four bytes per texel. */
export function poolBytes(g) {
  const side = 1 << (g.pageLog2 + g.atlasLog2);
  return g.layers * side * side * texelBytes(g.format);
}
function texelBytes(format) {
  if (format === "R8UI") return 1;
  if (format === "R16UI" || format === "R16I") return 2;
  return 4;
}
/** Size in texels of the page table: `rows` rows of 2^colsLog2 windows of 2^sideLog2 pages. */
export function pageTableSize(g) {
  return [1 << (g.sideLog2 + g.colsLog2), g.rows << g.sideLog2];
}
export function pageTableBytes(g) {
  const [w, h] = pageTableSize(g);
  return w * h * 4;
}
/** Layer and texel origin of slot `slot`: the CPU twin of the shader's poolTexel(). */
export function slotOrigin(g, slot) {
  const bits = 2 * g.atlasLog2, cell = slot & ((1 << bits) - 1);
  return [(cell & ((1 << g.atlasLog2) - 1)) << g.pageLog2, (cell >> g.atlasLog2) << g.pageLog2, slot >> bits];
}

const pageKey = (group, ifd, px, py) => group + "/" + ifd + "/" + px + "/" + py;

export class PagePool {
  /** `account(delta)` hears every GPU byte the pool and the page table hold. */
  constructor(gl, account, pageChanged = null, accountCpu = null, accountStaging = account, { rawCpuMirror = true } = {}) {
    this.rawCpuMirror = rawCpuMirror;
    this.pageChanged = pageChanged;
    this.gl = gl;
    this.account = account;
    this.accountCpu = accountCpu;
    this.accountStaging = accountStaging;
    this._bitmapTex = this._bitmapFbo = null;
    this.bitmapWidth = this.bitmapHeight = this.bitmapBytes = 0;
    this.sampleBytes = 0;
    this.geometry = null;
    this.tex = this.table = this.readFbo = null;
    // CPU mirror of the page table, flushed to the texture once per frame.
    this.mirror = null;
    this.tableWidth = 0;
    // Per slot: the page it holds ({ group, ifd, px, py, ready, rows, win }; win < 0 while
    // parked) or null. `pages` finds the slot of a page key.
    this.slots = [];
    this.pages = new Map();
    // Per window: { group, ifd, ox, oy } or null, and the rows of its block that changed.
    this.windows = [];
    this.dirty = this.firstRow = this.bounds = null;
    this.scratch = null;
    // Readback: the pixel format the driver reads the R32UI attachment in (0 until probed)
    // and, only when that is RGBA_INTEGER, one reusable page of 4-word texels.
    this.readFormat = 0;
    this.readScratch = null;
    // Levels of the installed scene by IFD ({ dims, tile }) and its binding group: they
    // locate a strip's tile and bound a page's rows.
    this.group = 0;
    this.sceneLevels = new Map();
    // Row prefix of each tile that streamed into the installed view.
    this.prefix = new Map();
    // Bumped whenever a fragment could sample something else: the pan cache's signature.
    this.version = 0;
    this.stats = { pools: 0, maps: 0, warmMaps: 0, unmaps: 0, evicts: 0, windowMoves: 0, divergences: 0,
      ptFlushes: 0, ptFlushBytes: 0, stripSegments: 0, segmentsSkipped: 0 };
  }

  get bytes() { return this.geometry ? poolBytes(this.geometry) + pageTableBytes(this.geometry) : 0; }
  get pageSize() { return this.geometry ? 1 << this.geometry.pageLog2 : 0; }
  get slotCount() { return this.slots.length; }
  /** Resident pages, and how many of them are parked (resident but not addressable). */
  get used() { return this.pages.size; }
  get parked() {
    let n = 0;
    for (const page of this.slots) if (page && page.win < 0) n++;
    return n;
  }

  // POOL: delete the pool and the page table, then create them with `geometry`. Deleting
  // first keeps the peak at max(old, new). Every slot is free and every window empty.
  create(geometry) {
    const gl = this.gl;
    this.release();
    const side = 1 << (geometry.pageLog2 + geometry.atlasLog2);
    const tex = gl.createTexture();
    if (!tex) throw new GpuAllocationError("Cannot allocate the page pool texture");
    try {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
      // NEAREST everywhere: LINEAR would make the integer texture incomplete.
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const format = geometry.format ?? (geometry.rgba ? "RGBA8" : "R32UI");
      checkedAllocation(gl, { operation: "texStorage3D", label: `a ${side}x${side}x${geometry.layers} page pool`, format, width: side, height: side, layers: geometry.layers,
        bytes: poolBytes(geometry) }, () => gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl[format], side, side, geometry.layers));
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
      this.tex = tex;
      this.account(poolBytes(geometry));
      const [w, h] = pageTableSize(geometry);
      gl.activeTexture(gl.TEXTURE0);
      this.table = createTexture(gl, gl.R32UI, w, h);
      this.account(w * h * 4);
      this.tableWidth = w;
      this.mirror = new Uint32Array(w * h);
      this.scratch = new Uint32Array(1 << (2 * geometry.sideLog2));
    } catch (error) {
      if (!this.tex) gl.deleteTexture(tex);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
      // The byte counts are released with the objects.
      this.geometry = geometry;
      this.release();
      throw error;
    }
    this.geometry = geometry;
    const windows = geometry.rows << geometry.colsLog2;
    this.slots = Array(geometry.layers << (2 * geometry.atlasLog2)).fill(null);
    this.windows = Array(windows).fill(null);
    // Exclusive last dirty row per window. Zero is clean, -1 is a full clear.
    this.dirty = new Int32Array(windows);
    this.firstRow = new Uint16Array(windows);
    // Two [start, end) pairs per physical row, one per half. An end of
    // zero means empty. Opposite edges stay sparse across a toroidal seam.
    this.bounds = new Uint16Array(windows * (1 << geometry.sideLog2) * 4);
    this.pages.clear();
    this.prefix.clear();
    this.stats.pools++;
    this.version++;
  }

  // Delete both textures (a POOL re-init, a cleared layer leaving the paged path, dispose).
  release() {
    const gl = this.gl;
    if (this.tex) {
      gl.deleteTexture(this.tex);
      this.account(-poolBytes(this.geometry));
    }
    if (this.table) {
      gl.deleteTexture(this.table);
      this.account(-pageTableBytes(this.geometry));
    }
    this.releaseBitmap();
    this.releaseReadScratch();
    if (this.readFbo) gl.deleteFramebuffer(this.readFbo);
    this.tex = this.table = this.readFbo = this.mirror = this.scratch = this.geometry = null;
    this.readFormat = 0;
    this.accountCpu?.(-this.sampleBytes);
    this.sampleBytes = 0;
    this.slots = [];
    this.windows = [];
    this.dirty = this.firstRow = this.bounds = null;
    this.pages.clear();
    this.prefix.clear();
    this.version++;
  }

  // CLEAR_LAYER / DROP_PAGES: every page leaves its slot and every window is released. The
  // textures stay; their stale texels are unreachable without a page-table entry.
  freePages() {
    if (!this.geometry) return;
    this.accountCpu?.(-this.sampleBytes);
    this.sampleBytes = 0;
    this.slots.fill(null);
    this.pages.clear();
    this.prefix.clear();
    for (let win = 0; win < this.windows.length; win++) {
      if (this.windows[win]) this.clearWindow(win);
      this.windows[win] = null;
    }
    this.version++;
  }

  /** The scene whose strips arrive next: its binding group and levels ({ ifd, dims, tile }). */
  setScene(group, levels) {
    this.setScenes([{group, levels}]);
  }

  setScenes(records) {
    this.group = records[0]?.group;
    this.sceneLevels = new Map(records.map(({group, levels}) =>
      [group, new Map(levels.map(level => [level.ifd, level]))]));
    this.prefix.clear();
  }

  windowOf(group, ifd) {
    for (let win = 0; win < this.windows.length; win++) {
      const w = this.windows[win];
      if (w && w.group === group && w.ifd === ifd) return win;
    }
    return -1;
  }

  // ---- Page table mirror -------------------------------------------------------------

  texel(win, px, py) {
    const g = this.geometry, mask = (1 << g.sideLog2) - 1;
    const col = win & ((1 << g.colsLog2) - 1), row = win >> g.colsLog2;
    return ((row << g.sideLog2) + (py & mask)) * this.tableWidth + (col << g.sideLog2) + (px & mask);
  }

  inside(win, px, py) {
    const w = this.windows[win], side = 1 << this.geometry.sideLog2;
    return Boolean(w) && px >= w.ox && px < w.ox + side && py >= w.oy && py < w.oy + side;
  }

  write(win, px, py, entry) {
    const i = this.texel(win, px, py), old = this.mirror[i];
    if (old === entry) return;
    this.mirror[i] = entry;
    const prevRows = (old >>> PT_READY_SHIFT) & 511, nextRows = (entry >>> PT_READY_SHIFT) & 511;
    // A change from absent to mapped-but-empty still samples as absent. For a
    // growing prefix only the newly addressable rows can alter a cached pixel.
    const first = ((old ^ entry) & 0x7fff) ? 0 : Math.min(prevRows, nextRows);
    const end = Math.max(prevRows, nextRows);
    if (first < end) this.pageChanged?.(win, px, py, first, end, this.version + 1);
    const last = this.dirty[win];
    if (last >= 0) {
      const side = 1 << this.geometry.sideLog2, x = px & (side - 1), y = py & (side - 1);
      if (!last || y < this.firstRow[win]) this.firstRow[win] = y;
      if (y >= last) this.dirty[win] = y + 1;
      const offset = (win * side + y) * 4 + (x < side / 2 ? 0 : 2);
      const bounds = this.bounds;
      if (!bounds[offset + 1] || x < bounds[offset]) bounds[offset] = x;
      if (x >= bounds[offset + 1]) bounds[offset + 1] = x + 1;
    }
    this.version++;
  }

  clearWindow(win) {
    const g = this.geometry, side = 1 << g.sideLog2;
    const first = this.texel(win, 0, 0);
    for (let row = 0; row < side; row++) this.mirror.fill(0, first + row * this.tableWidth, first + row * this.tableWidth + side);
    // A full upload subsumes both earlier changes and subsequent remaps.
    this.dirty[win] = -1;
    this.version++;
  }

  park(slot) {
    const page = this.slots[slot];
    if (page.win < 0) return;
    this.write(page.win, page.px, page.py, 0);
    page.win = -1;
  }

  // ---- Commands ----------------------------------------------------------------------

  // Execute one page command. A command naming a slot, page or window this pool does not
  // hold that way is a divergence (counted, never fatal), except a warm MAP promising rows
  // the pool does not hold, which would show unwritten texels: that one throws.
  execute([op, a, b, c, d]) {
    const stats = this.stats;
    if (op === V4_COMMIT) {
      const page = this.slots[a];
      if (!page || page.ready !== page.rows) stats.divergences++;
    } else if (op === V4_EVICT) {
      const page = this.slots[a];
      if (!page) { stats.divergences++; return; }
      this.park(a);
      this.pages.delete(pageKey(page.group, page.ifd, page.px, page.py));
      if (page.samples) {
        this.sampleBytes -= page.samples.byteLength;
        this.accountCpu?.(-page.samples.byteLength);
      }
      this.slots[a] = null;
      stats.evicts++;
    } else if (op === V4_UNMAP) {
      const w = this.windows[a], slot = w ? this.pages.get(pageKey(w.group, w.ifd, b, c)) : undefined;
      if (slot === undefined || this.slots[slot].win !== a) { stats.divergences++; return; }
      this.park(slot);
      stats.unmaps++;
    } else if (op === V4_WIN_FREE) {
      if (!this.windows[a]) { stats.divergences++; return; }
      for (const page of this.slots) {
        if (page && page.win === a) {
          if (page.ready) this.pageChanged?.(a, page.px, page.py, 0, page.ready, this.version + 1);
          page.win = -1;
        }
      }
      this.clearWindow(a);
      this.windows[a] = null;
    } else if (op === V4_WIN) {
      const win = a & 0xffff;
      if (win >= this.windows.length) throw Error("Manifest v4 names a window outside the page table");
      if (this.windows[win]) stats.windowMoves++;
      this.windows[win] = { group: b, ifd: a >>> 16, ox: c | 0, oy: d | 0 };
      // Rust unmapped every page the window left behind before moving it.
      for (const page of this.slots) {
        if (page && page.win === win && !this.inside(win, page.px, page.py)) stats.divergences++;
      }
      this.version++;
    } else if (op === V4_MAP) {
      this.map(a, b, c, d & 0xffff, d >>> 16);
    } else {
      throw Error("Unknown Manifest v4 command " + op);
    }
  }

  map(win, px, py, slot, ready) {
    const w = this.windows[win], stats = this.stats;
    if (!w || slot >= this.slots.length || !this.inside(win, px, py)) {
      throw Error("Manifest v4 maps a page outside its window or pool");
    }
    const key = pageKey(w.group, w.ifd, px, py), held = this.pages.get(key);
    let page = this.slots[slot];
    if (page && held === slot && page.win < 0) {
      // A warm map: the parked page returns to its window with the rows it kept.
      if (ready > page.ready) throw Error(`Manifest v4 resumes ${ready} rows of a page holding ${page.ready}`);
      if (ready !== page.ready) stats.divergences++;
      stats.warmMaps++;
    } else if (!page && held === undefined) {
      if (ready) throw Error(`Manifest v4 resumes ${ready} rows of a page the pool does not hold`);
      const level = this.sceneLevels.get(w.group)?.get(w.ifd);
      if (!level) throw Error("Manifest v4 maps a page of a level its scene does not list");
      const size = this.pageSize;
      page = { group: w.group, ifd: w.ifd, px, py, ready: 0, rows: Math.min(size, level.dims[1] - py * size), win: -1 };
      this.slots[slot] = page;
      this.pages.set(key, slot);
    } else {
      // The slot holds another page, or the page lives elsewhere: leave both untouched.
      stats.divergences++;
      return;
    }
    stats.maps++;
    page.win = win;
    this.write(win, px, py, (slot | (page.ready << PT_READY_SHIFT) | PT_VALID) >>> 0);
  }

  // ---- Strips ------------------------------------------------------------------------

  readyOf(ifd, px, py, group) {
    const slot = this.pages.get(pageKey(group, ifd, px, py));
    return slot === undefined ? 0 : this.slots[slot].ready;
  }

  // Rows [0, n) of the tile at texels [x0, x1) × [y0, y1) that the pool holds: what the
  // ready rows of every page it overlaps cover. (`PageState::tile_rows` in rg-exec.)
  tileRows(ifd, x0, y0, x1, y1, group) {
    const log2 = this.geometry.pageLog2;
    let rows = 0;
    for (let py = y0 >> log2; py <= (y1 - 1) >> log2; py++) {
      const top = py << log2, bandEnd = Math.min((py + 1) << log2, y1);
      let have = Infinity;
      for (let px = x0 >> log2; px <= (x1 - 1) >> log2; px++) have = Math.min(have, top + this.readyOf(ifd, px, py, group));
      have = Math.min(have, bandEnd);
      if (have <= y0 + rows) break;
      rows = have - y0;
      if (have < bandEnd) break;
    }
    return rows;
  }

  // The row prefix of tile (tx, ty) while the installed view streams: what its strips
  // reached, or what the pages already held of it.
  tilePrefix(level, tx, ty, group) {
    const held = this.prefix.get(group + "/" + level.ifd + "/" + tx + "/" + ty);
    if (held !== undefined) return held;
    const [tw, th] = level.tile, x0 = tx * tw, y0 = ty * th;
    return this.tileRows(level.ifd, x0, y0, Math.min(x0 + tw, level.dims[0]), Math.min(y0 + th, level.dims[1]), group);
  }

  // The contiguous rows of `page` that every tile overlapping it has filled.
  // (`PageState::page_ready` in rg-exec; both sides run it on the same strips.)
  pageReady(level, page) {
    const group = page.group;
    const log2 = this.geometry.pageLog2, [tw, th] = level.tile;
    const top = page.py << log2, left = page.px << log2;
    const right = Math.min(left + (1 << log2), level.dims[0]);
    let ready = 0;
    for (let ty = Math.floor(top / th); ready < page.rows; ty++) {
      const bandEnd = Math.min((ty + 1) * th, level.dims[1], top + page.rows);
      let have = Infinity;
      for (let tx = Math.floor(left / tw); tx <= Math.floor((right - 1) / tw); tx++) {
        have = Math.min(have, ty * th + this.tilePrefix(level, tx, ty, group));
      }
      have = Math.min(have, bandEnd);
      if (have <= top + ready) break;
      ready = have - top;
      if (have < bandEnd) break;
    }
    return ready;
  }

  releaseBitmap() {
    if (this._bitmapFbo) this.gl.deleteFramebuffer(this._bitmapFbo);
    if (this._bitmapTex) this.gl.deleteTexture(this._bitmapTex);
    this._bitmapTex = this._bitmapFbo = null;
    const prev = this.bitmapBytes;
    this.bitmapWidth = this.bitmapHeight = this.bitmapBytes = 0;
    if (prev) this.accountStaging(-prev);
  }

  _stageBitmap(bitmap, available) {
    const gl = this.gl;
    const bytes = bitmap.width * bitmap.height * 4;
    if (bytes - this.bitmapBytes > available || typeof gl.copyTexSubImage3D !== "function") {
      throw Error("Bitmap staging unavailable");
    }
    this._bitmapTex ??= gl.createTexture();
    this._bitmapFbo ??= gl.createFramebuffer();
    if (!this._bitmapTex || !this._bitmapFbo) throw Error("Cannot allocate bitmap staging");
    gl.bindTexture(gl.TEXTURE_2D, this._bitmapTex);
    if (bitmap.width === this.bitmapWidth && bitmap.height === this.bitmapHeight) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this._bitmapFbo);
    gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._bitmapTex, 0);
    if (gl.getError() !== gl.NO_ERROR || gl.checkFramebufferStatus(gl.READ_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      throw Error("Incomplete bitmap staging framebuffer");
    }
    const delta = bytes - this.bitmapBytes;
    this.bitmapWidth = bitmap.width;
    this.bitmapHeight = bitmap.height;
    this.bitmapBytes = bytes;
    if (delta) this.accountStaging(delta);
  }

  uploadBitmap(ifd, tx, ty, w, h, bitmap, group, available) {
    const gl = this.gl;
    if (gl.isContextLost?.()) return UPLOAD_STATUS.CONTEXT_LOST;
    for (let i = 0; i < 16 && gl.getError() !== gl.NO_ERROR; i++) {}
    const active = gl.getParameter(gl.ACTIVE_TEXTURE);
    gl.activeTexture(gl.TEXTURE0);
    const bound = gl.getParameter(gl.TEXTURE_BINDING_2D);
    const array = gl.getParameter(gl.TEXTURE_BINDING_2D_ARRAY);
    const read = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
    let staged = false;
    try {
      return withUnpackState(gl, {
        unpackBuffer: null,
        flipY: false,
        premultiplyAlpha: false,
        colorspace: gl.NONE,
        rowLength: 0,
        skipPixels: 0,
        skipRows: 0,
        imageHeight: 0,
        skipImages: 0,
      }, () => {
        const result = this.upload(ifd, tx, ty, 0, h, w, h, null, group, (dx, dy, layer, sx, sy, width, height) => {
          if (!sx && !sy && width === bitmap.width && height === bitmap.height) {
            gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, dx, dy, layer, width, height, 1, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
            return;
          }
          if (!staged) {
            this._stageBitmap(bitmap, available);
            staged = true;
          }
          gl.copyTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, dx, dy, layer, sx, sy, width, height);
        });
        if (result === UPLOAD_STATUS.CONTEXT_LOST) return UPLOAD_STATUS.CONTEXT_LOST;
        return result ? UPLOAD_STATUS.WRITTEN : UPLOAD_STATUS.SKIPPED;
      });
    } catch {
      this.releaseBitmap();
      return gl.isContextLost?.() ? UPLOAD_STATUS.CONTEXT_LOST : UPLOAD_STATUS.FALLBACK;
    } finally {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, read);
      gl.bindTexture(gl.TEXTURE_2D, bound);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, array);
      gl.activeTexture(active);
    }
  }

  // Route rows [start, start + count) of tile (tx, ty) of `ifd` (w × h texels, `values`
  // tightly packed) into the pool: cut the strip at page boundaries, write each segment into
  // the slot its page is mapped to, and advance the row frontier of every page the tile
  // overlaps. Segments of unmapped or complete pages are skipped. Returns whether any
  // texel was written.
  upload(ifd, tx, ty, start, count, w, h, values, group = this.group, copy = null) {
    const gl = this.gl, g = this.geometry, level = this.sceneLevels.get(group)?.get(ifd);
    if (!g || !level) throw Error("Native strip differs from manifest: no such level");
    const [tw, th] = level.tile, x0 = tx * tw, y0 = ty * th;
    if (w !== Math.min(tw, level.dims[0] - x0) || h !== Math.min(th, level.dims[1] - y0) || !count || start + count > h) {
      throw Error("Native strip differs from manifest or row sequence");
    }
    const prefix = this.tilePrefix(level, tx, ty, group), end = start + count;
    if (start > prefix) throw Error("Native strip differs from manifest or row sequence");
    // A replayed strip: every row is already counted.
    if (end <= prefix) return false;
    const tileKey = group + "/" + ifd + "/" + tx + "/" + ty;
    // An unsupported bitmap transfer may fail after writing only some segments.
    // Publish no ready rows in that case, so the byte fallback rewrites them all.
    const pending = copy ? [] : null;
    if (!copy) this.prefix.set(tileKey, end);
    const advance = (page, slot) => {
      const ready = Math.max(page.ready, this.pageReady(level, page));
      if (ready !== page.ready) {
        page.ready = ready;
        this.write(page.win, page.px, page.py, (slot | (ready << PT_READY_SHIFT) | PT_VALID) >>> 0);
      }
    };
    const log2 = g.pageLog2, size = 1 << log2, stats = this.stats;
    const format = g.rgba ? gl.RGBA : g.format === "R32F" ? gl.RED : gl.RED_INTEGER;
    const type = g.rgba || g.format === "R8UI" ? gl.UNSIGNED_BYTE : g.format === "R16UI" ? gl.UNSIGNED_SHORT :
      g.format === "R16I" ? gl.SHORT : g.format === "R32F" ? gl.FLOAT : gl.UNSIGNED_INT;
    const alignment = texelBytes(g.format);
    const comps = g.rgba ? 4 : 1;
    const segments = [];
    for (let py = y0 >> log2; py <= (y0 + h - 1) >> log2; py++) {
      for (let px = x0 >> log2; px <= (x0 + w - 1) >> log2; px++) {
        const slot = this.pages.get(pageKey(group, ifd, px, py)), page = slot === undefined ? null : this.slots[slot];
        // The strip's rows that fall in this page, in tile rows and in page texels.
        const r0 = Math.max(prefix, (py << log2) - y0), r1 = Math.min(end, ((py + 1) << log2) - y0);
        if (r0 < r1) stats.stripSegments++;
        if (!page || page.win < 0 || page.ready === page.rows) {
          if (r0 < r1) stats.segmentsSkipped++;
          continue;
        }
        segments.push([page, slot, px, py, r0, r1]);
      }
    }
    const wrote = segments.some(([, , , , r0, r1]) => r0 < r1);
    if (wrote) {
      // The segment's rows are `w` texels apart in the strip. Its first texel is the
      // start of the view passed below: 3D uploads reject UNPACK_SKIP_ROWS beyond the
      // image height, so no skip state is used at all.
      const writeSegments = () => {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tex);
        try {
          for (const [page, slot, px, py, r0, r1] of segments) {
            if (r0 < r1) {
              const c0 = Math.max(x0, px << log2), c1 = Math.min(x0 + w, (px + 1) << log2);
              const [cellX, cellY, layer] = slotOrigin(g, slot);
              if (g.poolId && this.rawCpuMirror) {
                if (!page.samples) {
                  page.samples = new values.constructor(size * size);
                  this.sampleBytes += page.samples.byteLength;
                  this.accountCpu?.(page.samples.byteLength);
                }
                for (let r = r0; r < r1; r++) {
                  const src = (r - start) * w + c0 - x0;
                  page.samples.set(values.subarray(src, src + c1 - c0),
                    ((y0 + r) & (size - 1)) * size + (c0 & (size - 1)));
                }
              }
              const dx = cellX + c0 - (px << log2), dy = cellY + y0 + r0 - (py << log2);
              if (copy) {
                copy(dx, dy, layer, c0 - x0, r0, c1 - c0, r1 - r0);
              } else gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, dx, dy, layer,
                c1 - c0, r1 - r0, 1, format, type, values.subarray(comps * ((r0 - start) * w + c0 - x0)));
            }
            if (pending) pending.push([page, slot]);
            else advance(page, slot);
          }
        } finally {
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
        }
      };
      if (this.privateUnpack && !copy) {
        // The local worker establishes byte alignment, zero row length and no
        // unpack buffer at context creation. Typed strips are tightly packed,
        // so only the source stride changes. Avoid three GL queries per strip.
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, w);
        try {
          writeSegments();
        } finally {
          gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
        }
      } else {
        const unpackOpts = copy ? { alignment } : { alignment, rowLength: w, unpackBuffer: null };
        withUnpackState(gl, unpackOpts, writeSegments);
      }
    } else {
      for (const [page, slot] of segments) {
        if (pending) pending.push([page, slot]);
        else advance(page, slot);
      }
    }
    if (pending) {
      if (gl.isContextLost?.()) return UPLOAD_STATUS.CONTEXT_LOST;
      if (gl.getError() !== gl.NO_ERROR) throw Error("RGBA bitmap page copy failed");
      this.prefix.set(tileKey, end);
      for (const [page, slot] of pending) advance(page, slot);
    }
    return wrote;
  }

  // ---- Drawing -----------------------------------------------------------------------

  // Pack into reusable storage. WebGL consumes just width * height words,
  // so even a single texel needs no temporary views or unpack state changes.
  uploadRect(win, x, y, width, height) {
    const gl = this.gl, first = this.texel(win, x, y);
    let dst = 0;
    for (let row = 0; row < height; row++) {
      const src = first + row * this.tableWidth;
      for (let col = 0; col < width; col++) this.scratch[dst++] = this.mirror[src + col];
    }
    gl.texSubImage2D(gl.TEXTURE_2D, 0, first % this.tableWidth, Math.floor(first / this.tableWidth),
      width, height, gl.RED_INTEGER, gl.UNSIGNED_INT, this.scratch);
    return dst * 4;
  }

  flush() {
    const gl = this.gl, g = this.geometry, bounds = this.bounds;
    if (!g) return 0;
    const side = 1 << g.sideLog2;
    let bytes = 0;
    for (let win = 0; win < this.dirty.length; win++) {
      const last = this.dirty[win];
      if (!last) continue;
      if (!bytes) {
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this.table);
      }
      const first = last < 0 ? 0 : this.firstRow[win];
      const base = (win * side + first) * 4, end = (win * side + (last < 0 ? side : last)) * 4;
      if (last < 0) {
        bytes += this.uploadRect(win, 0, 0, side, side);
      } else {
        // Join touching halves before stacking identical spans vertically.
        for (let i = base; i < end; i += 4) {
          if (bounds[i + 1] && bounds[i + 3] && bounds[i + 1] === bounds[i + 2]) {
            bounds[i + 1] = bounds[i + 3];
            bounds[i + 3] = 0;
          }
        }
        const rects = [];
        collect: for (let half = 0; half < 4; half += 2) {
          for (let i = base + half; i < end;) {
            const left = bounds[i], right = bounds[i + 1];
            const y = first + (i - base - half) / 4;
            i += 4;
            if (!right) continue;
            let height = 1;
            while (i < end && bounds[i] === left && bounds[i + 1] === right) {
              height++;
              i += 4;
            }
            if (rects.length === 32) {
              rects.length = 0;
              bytes += this.uploadRect(win, 0, first, side, last - first);
              break collect;
            }
            rects.push(left, y, right - left, height);
          }
        }
        for (let r = 0; r < rects.length; r += 4) {
          bytes += this.uploadRect(win, rects[r], rects[r + 1], rects[r + 2], rects[r + 3]);
        }
      }
      bounds.fill(0, base, end);
      this.dirty[win] = 0;
    }
    if (bytes) {
      this.stats.ptFlushes++;
      this.stats.ptFlushBytes += bytes;
    }
    return bytes;
  }

  /** Flush the page table, then bind the pool and the page table to their units. */
  bind() {
    const gl = this.gl;
    this.flush();
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.table);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tex);
  }

  // Where texel (x, y) of level `ifd` lives: [pool x, pool y, layer], or null when its
  // page is unmapped or its row has not arrived. The CPU twin of the shader's lookup.
  locate(ifd, x, y, group = this.group) {
    const g = this.geometry, level = this.sceneLevels.get(group)?.get(ifd);
    if (!g || !level || x < 0 || y < 0 || x >= level.dims[0] || y >= level.dims[1]) return null;
    const log2 = g.pageLog2, mask = (1 << log2) - 1;
    const px = x >> log2, py = y >> log2;
    if (level.window < 0 || !this.inside(level.window, px, py)) return null;
    const slot = this.pages.get(pageKey(group, ifd, px, py));
    const page = slot === undefined ? null : this.slots[slot];
    if (!page || page.win !== level.window || (y & mask) >= page.ready) return null;
    const [cellX, cellY, layer] = slotOrigin(g, slot);
    return [cellX + (x & mask), cellY + (y & mask), layer];
  }

  rawWord(ifd, x, y, group) {
    if (!this.rawCpuMirror || !this.locate(ifd, x, y, group)) return null;
    const size = this.pageSize, slot = this.pages.get(pageKey(group, ifd, Math.floor(x/size), Math.floor(y/size)));
    const samples = this.slots[slot].samples, i = (y % size)*size + x % size;
    if (samples instanceof Float32Array) return new Uint32Array(samples.buffer)[i];
    return samples[i] >>> 0;
  }

  /** Whether the pool stores R32UI words, the only format read()/readRect() can read back. */
  get wordReadable() {
    const g = this.geometry;
    return Boolean(g) && !g.rgba && (g.format ?? "R32UI") === "R32UI";
  }

  // How the driver reads the R32UI attachment bound to READ_FRAMEBUFFER. RGBA_INTEGER +
  // UNSIGNED_INT is the one integer read every WebGL2 implementation must accept; many
  // also offer RED_INTEGER + UNSIGNED_INT as the implementation-chosen pair, which moves a
  // quarter of the bytes and lands each word where it belongs. Probed once per pool on
  // the real attachment; a probe that a lost or incomplete framebuffer answers with null
  // is not cached.
  probeReadFormat() {
    if (this.readFormat) return this.readFormat;
    const gl = this.gl, g = this.geometry;
    if (g.rgba || (g.format ?? "R32UI") !== "R32UI" || gl.IMPLEMENTATION_COLOR_READ_FORMAT === undefined) {
      return this.readFormat = gl.RGBA_INTEGER;
    }
    const format = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_FORMAT);
    const type = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_TYPE);
    if (format == null || type == null || gl.isContextLost?.()) return gl.RGBA_INTEGER;
    return this.readFormat = format === gl.RED_INTEGER && type === gl.UNSIGNED_INT ? gl.RED_INTEGER : gl.RGBA_INTEGER;
  }

  releaseReadScratch() {
    if (!this.readScratch) return;
    this.accountCpu?.(-this.readScratch.byteLength);
    this.readScratch = null;
  }

  // Read a Rust-requested band of a complete tile in page-sized rectangles into
  // `out[offset ..]` (a new array when `out` is null), row-major with stride `width`.
  // RED_INTEGER reads straight into `out` (PACK_ROW_LENGTH = width, dstOffset at the
  // rectangle); the RGBA_INTEGER fallback reads one rectangle at a time into a scratch
  // page that is reused across calls and freed with the pool or on context loss.
  readRect(group, ifd, x, y, width, height, out = null, offset = 0) {
    const gl = this.gl, size = this.pageSize;
    if (gl.isContextLost?.()) {
      this.releaseReadScratch();
      return null;
    }
    // An integer read of a normalized, signed or float attachment is INVALID_OPERATION and
    // leaves zeros behind: answer null like any other failed readback.
    if (!this.wordReadable) return null;
    if (out && out.length < offset + width * height) throw RangeError("readRect output is too short");
    const words = out ?? new Uint32Array(width * height);
    if (!width || !height) return words;
    this.readFbo ??= gl.createFramebuffer();
    if (!this.readFbo) return null;
    withReadFbo(gl, this.readFbo, () => {
      let layer = -1, red = false;
      const attach = (at) => {
        if (at[2] === layer) return;
        gl.framebufferTextureLayer(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.tex, 0, layer = at[2]);
      };
      const first = this.locate(ifd, x, y, group);
      if (!first) throw Error("Analytics requested an unmapped page");
      attach(first);
      red = this.probeReadFormat() === gl.RED_INTEGER;
      // Client-memory reads need no PIXEL_PACK_BUFFER, no skips, and 4-byte alignment; RED rows are `width` apart.
      withPackState(gl, { packBuffer: null, alignment: 4, rowLength: red ? width : 0, skipPixels: 0, skipRows: 0 }, () => {
        for (let j = 0; j < height;) {
          const h = Math.min(height - j, size - (y + j) % size);
          for (let i = 0; i < width;) {
            const w = Math.min(width - i, size - (x + i) % size);
            const at = this.locate(ifd, x + i, y + j, group);
            if (!at) throw Error("Analytics requested an unmapped page");
            attach(at);
            const base = offset + j * width + i;
            if (red) {
              gl.readPixels(at[0], at[1], w, h, gl.RED_INTEGER, gl.UNSIGNED_INT, words, base);
            } else {
              const need = 4 * w * h;
              if (!this.readScratch || this.readScratch.length < need) {
                this.releaseReadScratch();
                this.readScratch = new Uint32Array(need);
                this.accountCpu?.(this.readScratch.byteLength);
              }
              const rgba = this.readScratch;
              gl.readPixels(at[0], at[1], w, h, gl.RGBA_INTEGER, gl.UNSIGNED_INT, rgba);
              for (let row = 0, src = 0; row < h; row++) {
                const dst = base + row * width;
                for (let col = 0; col < w; col++, src += 4) words[dst + col] = rgba[src];
              }
            }
            i += w;
          }
          j += h;
        }
      });
    });
    // A context lost between reads leaves zeros in `words`: never hand those to a reduction.
    if (gl.isContextLost?.()) {
      this.releaseReadScratch();
      return null;
    }
    return words;
  }

  // The word of texel (x, y) of level `ifd`, read back from the R32UI pool (value
  // inspection; the pool keeps no CPU copy), or null when the texel is not resident.
  read(ifd, x, y, group = this.group) {
    const gl = this.gl, at = this.locate(ifd, x, y, group);
    if (!at || !this.wordReadable || gl.isContextLost?.()) return null;
    this.readFbo ??= gl.createFramebuffer();
    if (!this.readFbo) return null;
    return withReadFbo(gl, this.readFbo, gl.TEXTURE_2D_ARRAY, this.tex, at[2], () => {
      const format = this.probeReadFormat(), out = new Uint32Array(format === gl.RED_INTEGER ? 1 : 4);
      withPackState(gl, { packBuffer: null, alignment: 4, skipPixels: 0, skipRows: 0 },
        () => gl.readPixels(at[0], at[1], 1, 1, format, gl.UNSIGNED_INT, out));
      return gl.isContextLost?.() ? null : out[0];
    });
  }

  dispose() { this.release(); }
}
