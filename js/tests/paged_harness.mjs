// Test doubles for the paged native path (Manifest v4). No node:test import, so CI does not
// run it as a suite; js/tests/paged_sampling.test.mjs imports it in Node and in its
// SwiftShader page.
//
//   encodeV4()      the wire encoder (the mirror of rg_exec::manifest_v4::encode)
//   PagedFixture    a small raster pyramid cut into pages: it plays the ledger for a host under
//                   test (pool geometry, windows, slots) and is the CPU reference for what a
//                   fragment must resolve (which level, which texel, which filtered value)
//
// The fixture decides nothing the shipped host could decide: it hands out slots in order,
// exactly as a command stream from Rust would name them.

export const V4 = { MAGIC: 0x52474d34, POOL: 1, CLEAR_LAYER: 2, DROP_PAGES: 3, COMMIT: 4, EVICT: 5, UNMAP: 6, WIN_FREE: 7,
  WIN: 8, MAP: 9, FLAG_RGBA: 2, FLAG_ROW_STREAMING: 4, NO_WINDOW: 0xffffffff };
export const PT_VALID = 1 << 24, PT_READY_SHIFT = 15;

/** rg_core::r32ui::encode: 0 is nodata, anything else a finite binary32 XOR 0x7f800000. */
export function encodeR32ui(v) {
  if (v === null || !Number.isFinite(Math.fround(v))) return 0;
  return (new Uint32Array(Float32Array.of(v).buffer)[0] ^ 0x7f800000) >>> 0;
}

const split = (v) => { const hi = Math.fround(v); return [hi, Math.fround(v - hi)]; };

/**
 * Encode a Manifest v4. `commands` are [op, a, b, c, d]; `scene` (optional) is
 * { index, group, refLevel, key, origin, bounds, size, cells, levels, vertices, indices } with
 * `vertices` a Float32Array of 24 B records (offset hi.xy, offset lo.xy, q.xy) and `levels`
 * { ifd, dims, anchor, phase, scale, octave, window (-1: none), tile } finest first.
 */
export function encodeV4({ seq, flags = V4.FLAG_ROW_STREAMING, commands = [], scene = null, scenes = scene ? [scene] : [] }) {
  const nv = scenes.reduce((n, s) => n + s.vertices.length / 6, 0);
  const ni = scenes.reduce((n, s) => n + s.indices.length, 0);
  const sceneBytes = scenes.reduce((n, s) => n + 80 + 56 * s.levels.length, 0);
  const bytes = new Uint8Array(32 + 20 * commands.length + sceneBytes + 24 * nv + 2 * ni);
  const dv = new DataView(bytes.buffer), u32 = (at, v) => dv.setUint32(at, v >>> 0, true), f32 = (at, v) => dv.setFloat32(at, v, true);
  [V4.MAGIC, seq, flags, commands.length, scenes.length, nv, ni, 0].forEach((v, i) => u32(4 * i, v));
  let at = 32;
  for (const command of commands) for (let j = 0; j < 5; j++, at += 4) u32(at, command[j] ?? 0);
  let firstVertex = 0, firstIndex = 0;
  for (const scene of scenes) {
    const levels = scene.levels;
    u32(at, scene.index ?? 0); u32(at + 4, scene.group ?? 0); u32(at + 8, levels.length | (scene.refLevel ?? 0) << 16);
    u32(at + 12, firstVertex); u32(at + 16, scene.vertices.length/6); u32(at + 20, firstIndex); u32(at + 24, scene.indices.length); u32(at + 28, scene.key);
    dv.setFloat64(at + 32, scene.origin[0], true); dv.setFloat64(at + 40, scene.origin[1], true);
    scene.bounds.forEach((v, j) => f32(at + 48 + 4 * j, v));
    u32(at + 64, scene.size[0]); u32(at + 68, scene.size[1]); u32(at + 72, scene.cells ?? 1);
    f32(at + 76, scene.lodBias ?? 0);
    at += 80;
    for (const level of levels) {
      u32(at, level.ifd); u32(at + 4, level.dims[0]); u32(at + 8, level.dims[1]);
      dv.setInt32(at + 12, level.anchor[0], true); dv.setInt32(at + 16, level.anchor[1], true);
      f32(at + 20, level.phase[0]); f32(at + 24, level.phase[1]); f32(at + 28, level.scale[0]); f32(at + 32, level.scale[1]);
      f32(at + 36, level.octave ?? 0); u32(at + 40, level.window < 0 ? V4.NO_WINDOW : level.window);
      u32(at + 44, level.tile[0]); u32(at + 48, level.tile[1]);
      at += 56;
    }
    firstVertex += scene.vertices.length / 6;
    firstIndex += scene.indices.length;
  }
  for (const s of scenes) for (const v of s.vertices) { f32(at, v); at += 4; }
  for (const s of scenes) for (const i of s.indices) { dv.setUint16(at, i, true); at += 2; }
  return bytes;
}

let nextSeq = 1;
/** Sequence numbers only increase, across every fixture of a page or process. */
export const takeSeq = () => nextSeq++;

/**
 * A raster pyramid served through the page pool. `levels` are finest first:
 * { ifd, dims: [w, h], tile: [tw, th], value(x, y) -> number | null (nodata) }, each covering
 * the same ground: level l texel = reference texel * dims_l / dims_0. `origin` is the raster's
 * top-left corner in EPSG:3857 metres and `res` the reference texel size.
 */
export class PagedFixture {
  constructor({ levels, pageLog2 = 4, atlasLog2 = 0, origin = [0, 0], res = 1, group = 0, rgba = false, cells = 1, lodBias = 0 }) {
    this.levels = levels.map((level, l) => ({ ...level, scale: [level.dims[0] / levels[0].dims[0], level.dims[1] / levels[0].dims[1]],
      window: l }));
    Object.assign(this, { pageLog2, atlasLog2, origin, res, group, rgba, cells, lodBias });
    const pages = (level) => [0, 1].map((i) => Math.ceil(level.dims[i] / (1 << pageLog2)));
    const total = this.levels.reduce((n, level) => n + pages(level)[0] * pages(level)[1], 0);
    // Every page of every level fits; the window is the smallest power of two that spans a level.
    const side = Math.max(...this.levels.flatMap(pages));
    this.sideLog2 = Math.max(1, Math.ceil(Math.log2(side)));
    this.colsLog2 = 1;
    this.rows = Math.ceil(this.levels.length / 2);
    this.layers = Math.max(1, Math.ceil(total / (1 << (2 * atlasLog2))));
    this.nextSlot = 0;
    // "ifd/px/py" -> { slot, ready, rows } for every mapped page.
    this.mapped = new Map();
    this.prefix = new Map();
  }

  get page() { return 1 << this.pageLog2; }
  get poolBytes() { return this.layers * (this.page << this.atlasLog2) ** 2 * 4; }
  get tableBytes() { return (1 << (this.sideLog2 + this.colsLog2)) * (this.rows << this.sideLog2) * 4; }

  poolCommand() {
    return [V4.POOL, this.pageLog2 | this.atlasLog2 << 8 | (this.rgba ? 1 : 0) << 16, this.layers,
      this.sideLog2 | this.colsLog2 << 16, this.rows];
  }

  /** WIN commands: level l is addressed by window l from page (0, 0). */
  windowCommands() {
    return this.levels.map((level, l) => [V4.WIN, l | level.ifd << 16, this.group, 0, 0]);
  }

  /** MAP commands for pages `[px, py]` of level `l` (default: all of them), each in the next free slot. */
  mapCommands(l, pages = null) {
    const level = this.levels[l], size = this.page;
    pages ??= Array.from({ length: Math.ceil(level.dims[1] / size) }, (_, py) =>
      Array.from({ length: Math.ceil(level.dims[0] / size) }, (_, px) => [px, py])).flat();
    return pages.map(([px, py]) => {
      const slot = this.nextSlot++;
      this.mapped.set(level.ifd + "/" + px + "/" + py, { slot, ready: 0, rows: Math.min(size, level.dims[1] - py * size) });
      return [V4.MAP, l, px, py, slot];
    });
  }

  /** The scene: one n x n grid over the whole reference raster, q in reference texels. */
  scene(n = this.cells) {
    const [w, h] = this.levels[0].dims, vertices = [], indices = [];
    for (let j = 0; j <= n; j++) {
      for (let i = 0; i <= n; i++) {
        const qx = (w * i) / n, qy = (h * j) / n;
        const [xh, xl] = split(qx * this.res), [yh, yl] = split(-qy * this.res);
        vertices.push(xh, yh, xl, yl, qx, qy);
      }
    }
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const a = y * (n + 1) + x, b = a + 1, c = b + n + 1, d = c - 1;
        indices.push(a, b, c, a, c, d);
      }
    }
    return {
      index: 0, group: this.group, refLevel: 0, key: (0x9e3779b1 * (n + 7 * w + 13 * h)) >>> 0, origin: this.origin,
      bounds: [0, -h * this.res, w * this.res, 0], size: [w, h], cells: n, lodBias: this.lodBias,
      levels: this.levels.map((level) => ({ ifd: level.ifd, dims: level.dims, anchor: [0, 0], phase: [0, 0], scale: level.scale,
        octave: -0.5 * Math.log2(level.scale[0] * level.scale[1]), window: level.window, tile: level.tile })),
      vertices: Float32Array.from(vertices), indices: Uint16Array.from(indices),
    };
  }

  /** A first manifest: POOL, the windows, every page of `mapLevels` (default all) mapped, and the scene. */
  manifest({ mapLevels = this.levels.map((_, l) => l), pages = {}, extra = [] } = {}) {
    const commands = [this.poolCommand(), ...extra, ...this.windowCommands(),
      ...mapLevels.flatMap((l) => this.mapCommands(l, pages[l] ?? null))];
    return encodeV4({ seq: takeSeq(), flags: V4.FLAG_ROW_STREAMING | (this.rgba ? V4.FLAG_RGBA : 0), commands, scene: this.scene() });
  }

  /** A later manifest carrying `commands` and the unchanged scene. */
  update(commands = []) {
    return encodeV4({ seq: takeSeq(), flags: V4.FLAG_ROW_STREAMING | (this.rgba ? V4.FLAG_RGBA : 0), commands, scene: this.scene() });
  }

  tileRect(l, tx, ty) {
    const level = this.levels[l], [tw, th] = level.tile;
    return [tx * tw, ty * th, Math.min((tx + 1) * tw, level.dims[0]), Math.min((ty + 1) * th, level.dims[1])];
  }

  /** Tiles of level l: [tx, ty] in row-major order. */
  tiles(l) {
    const level = this.levels[l];
    return Array.from({ length: Math.ceil(level.dims[1] / level.tile[1]) }, (_, ty) =>
      Array.from({ length: Math.ceil(level.dims[0] / level.tile[0]) }, (_, tx) => [tx, ty])).flat();
  }

  /**
   * Rows [start, start + count) of tile (tx, ty) of level l as a strip: [desc, values]. Also
   * advances the fixture's own row frontiers (`mapped[..].ready`), by the rule both sides of
   * the wire share: a page's ready rows are those every tile overlapping it has filled.
   */
  strip(l, tx, ty, start = 0, count = Infinity, qid = 1) {
    const level = this.levels[l], [x0, y0, x1, y1] = this.tileRect(l, tx, ty), w = x1 - x0, h = y1 - y0;
    count = Math.min(count, h - start);
    const comps = this.rgba ? 4 : 1, values = new (this.rgba ? Uint8Array : Uint32Array)(count * w * comps);
    for (let r = 0; r < count; r++) {
      for (let c = 0; c < w; c++) {
        const v = level.value(x0 + c, y0 + start + r);
        if (this.rgba) values.set(v ?? [0, 0, 0, 0], 4 * (r * w + c));
        else values[r * w + c] = encodeR32ui(v);
      }
    }
    const key = level.ifd + "/" + tx + "/" + ty;
    this.prefix.set(key, Math.max(this.prefix.get(key) ?? 0, start + count));
    this.advance(l);
    return [Uint32Array.from([qid, 0, level.ifd, tx, ty, start, count, w, h, this.rgba ? 0 : 3, this.group]), values];
  }

  // Recompute every mapped page's ready rows of level l from the tile prefixes.
  advance(l) {
    const level = this.levels[l], size = this.page, [tw, th] = level.tile;
    for (const [key, page] of this.mapped) {
      const [ifd, px, py] = key.split("/").map(Number);
      if (ifd !== level.ifd) continue;
      const top = py * size, left = px * size, right = Math.min(left + size, level.dims[0]);
      let ready = 0;
      for (let ty = Math.floor(top / th); ready < page.rows; ty++) {
        const bandEnd = Math.min((ty + 1) * th, level.dims[1], top + page.rows);
        let have = Infinity;
        for (let tx = Math.floor(left / tw); tx <= Math.floor((right - 1) / tw); tx++) {
          have = Math.min(have, ty * th + (this.prefix.get(ifd + "/" + tx + "/" + ty) ?? 0));
        }
        have = Math.min(have, bandEnd);
        if (have <= top + ready) break;
        ready = have - top;
        if (have < bandEnd) break;
      }
      page.ready = Math.max(page.ready, ready);
    }
  }

  // ---- CPU reference ---------------------------------------------------------------------

  /** "absent" | "nodata" | the value of texel (x, y) of level l as the pool holds it. */
  texel(l, x, y) {
    const level = this.levels[l];
    if (x < 0 || y < 0 || x >= level.dims[0] || y >= level.dims[1]) return "nodata";
    const page = this.mapped.get(level.ifd + "/" + (x >> this.pageLog2) + "/" + (y >> this.pageLog2));
    if (!page || (y & (this.page - 1)) >= page.ready) return "absent";
    const v = level.value(x, y);
    return v === null ? "nodata" : v;
  }

  /** Where texel (x, y) of level l lives in the pool: [x, y, layer], by the wire's slot addressing. */
  poolTexel(l, x, y) {
    const page = this.mapped.get(this.levels[l].ifd + "/" + (x >> this.pageLog2) + "/" + (y >> this.pageLog2));
    if (!page) return null;
    const a = this.atlasLog2, cell = page.slot & ((1 << (2 * a)) - 1), mask = this.page - 1;
    return [((cell & ((1 << a) - 1)) << this.pageLog2) + (x & mask), ((cell >> a) << this.pageLog2) + (y & mask), page.slot >> (2 * a)];
  }

  /** The page-table entry of page (px, py) of level l, as the host's mirror must hold it. */
  entry(l, px, py) {
    const page = this.mapped.get(this.levels[l].ifd + "/" + px + "/" + py);
    return page ? (page.slot | page.ready << PT_READY_SHIFT | PT_VALID) >>> 0 : 0;
  }

  /**
   * What a fragment at reference coordinate q = [qx, qy] must show: `{ state: "absent" }`
   * (nothing resident: the background), `{ state: "nodata" }`, or `{ state: "value", level, own,
   * value }` with `own` the fragment's own texel and `value` the renormalised bilinear over the
   * present taps of that level (`own` when `bilinear` is false). The first level, finest first,
   * whose own texel has arrived wins; nodata never falls through.
   */
  resolve(q, { bilinear = true, fixedLevel = -1 } = {}) {
    const first = fixedLevel >= 0 ? fixedLevel : 0, end = fixedLevel >= 0 ? fixedLevel + 1 : this.levels.length;
    for (let l = first; l < end && l < this.levels.length; l++) {
      const level = this.levels[l], x = [q[0] * level.scale[0], q[1] * level.scale[1]];
      const own = [0, 1].map((i) => Math.min(level.dims[i] - 1, Math.max(0, Math.floor(x[i]))));
      const state = this.texel(l, own[0], own[1]);
      if (state === "absent") continue;
      if (state === "nodata") return { state: "nodata", level: l };
      if (!bilinear) return { state: "value", level: l, own: state, value: state };
      const bx = Math.floor(x[0] - 0.5), by = Math.floor(x[1] - 0.5), fx = x[0] - 0.5 - bx, fy = x[1] - 0.5 - by;
      let sum = 0, weight = 0;
      for (const [dx, dy, w] of [[0, 0, (1 - fx) * (1 - fy)], [1, 0, fx * (1 - fy)], [0, 1, (1 - fx) * fy], [1, 1, fx * fy]]) {
        const tap = this.texel(l, bx + dx, by + dy);
        if (typeof tap !== "number") continue;
        sum += tap * w;
        weight += w;
      }
      return { state: "value", level: l, own: state, value: weight > 0 ? sum / weight : state };
    }
    return { state: "absent" };
  }
}

/** The colour-ramp bin of `value` under a [lo, hi] stretch: the shader's rampIndex() in binary32. */
export function rampBin(value, lo, hi) {
  const f = Math.fround, mult = f(255 / f(f(hi) - f(lo)));
  return Math.trunc(Math.min(255, Math.max(0, f(f(f(value) - f(lo)) * mult))));
}

/** Overlapping, independently identifiable scenes sharing an atlas. Every interior
 * row exposes multiple layers and the left column has nodata in all of them. */
export function mosaicStack(count, options = {}) {
  const scenes = [], strips = [], windows = [], maps = [];
  const rgba = Boolean(options.rgba);
  for (let index = count - 1; index >= 0; index--) {
    const f = new PagedFixture({levels: [{ifd:0, dims:[32,32], tile:[16,16],
      value: (x,y) => {
        if (!(x && (x+y) % count >= index)) return null;
        if (!rgba) return index + 1;
        const v = (index + 1) * 32;
        return [v, v, v, 255];
      }}], pageLog2:5, group:index, ...options});
    const scene = f.scene();
    scene.index = scene.levels[0].window = index;
    scenes.push(scene);
    windows.push([V4.WIN,index,index,0,0]);
    maps.push([V4.MAP,index,0,0,index]);
    for (const [tx,ty] of f.tiles(0)) strips.push(f.strip(0,tx,ty));
  }
  const commands = [[V4.POOL, 5 | (rgba ? 1 << 16 : 0), count, 1 | 1 << 16, Math.ceil(count/2)], ...windows, ...maps];
  return { scenes, strips, manifest: encodeV4({seq:takeSeq(), flags: 5 | (rgba ? V4.FLAG_RGBA : 0), scenes, commands}) };
}
