// Tile coverage of the native renderer (js/host/gl_native.js): world-copy intersection,
// fallback tiles of earlier manifests (incremental pan) and their coverage proofs, and
// CPU value inspection of the drawn tiles.
import { CAP, WORLD } from "../../geo/mercator.js";

export function intersects(t, [x0, y0, x1, y1]) {
  const [ox, oy] = t.origin, [left, bottom, right, top] = t.bbox;
  return oy + top >= y0 && oy + bottom <= y1 &&
    Math.ceil((x0 - ox - right) / WORLD) <= Math.floor((x1 - ox - left) / WORLD);
}

// Provisional draws of tiles a new view dropped (incremental pan): Rust's residency ledger
// decides how long their textures live; at most this many are drawn below the new view.
export const MAX_FALLBACK_TILES = 64;

// Only a complete monotone tensor grid certifies a filled rectangle. A curved,
// clipped or folded mesh can have holes inside its axis-aligned bounding box.
export function solidRectangle(t) {
  if (t.solidRect !== undefined) return t.solidRect;
  t.solidRect = null;
  const n = t.cells, mesh = t.mesh, stride = 4 * (n + 1);
  if (!(n > 0) || (n & 0x80000000) || t.ni !== 6 * n * n || mesh.length !== stride * (n + 1)) return null;
  const left = mesh[0], right = mesh[4 * n], bottom = mesh[1], top = mesh[n * stride + 1];
  const dx = Math.sign(right - left), dy = Math.sign(top - bottom);
  if (!dx || !dy) return null;
  for (let j = 0; j <= n; j++) {
    const y = mesh[j * stride + 1];
    if (j && Math.sign(y - mesh[(j - 1) * stride + 1]) !== dy) return null;
    for (let i = 0; i <= n; i++) {
      const x = mesh[4 * i], k = j * stride + 4 * i;
      if (!j && i && Math.sign(x - mesh[4 * (i - 1)]) !== dx) return null;
      if (mesh[k] !== x || mesh[k + 1] !== y) return null;
    }
  }
  const [ox, oy] = t.origin;
  return t.solidRect = [ox + Math.min(left, right), oy + Math.min(bottom, top),
    ox + Math.max(left, right), oy + Math.max(bottom, top)];
}

// Irregular meshes can certify a replacement with the identical drawn triangles.
// The manifest's content key is a fast reject; verify the actual positions and topology too.
export function sameFootprint(a, b) {
  if (a.cells !== b.cells || a.origin[0] !== b.origin[0] || a.origin[1] !== b.origin[1] ||
      a.ni !== b.ni || a.mesh.length !== b.mesh.length) return false;
  for (let k = 0; k < a.mesh.length; k += 4) {
    if (a.mesh[k] !== b.mesh[k] || a.mesh[k + 1] !== b.mesh[k + 1]) return false;
  }
  return a.indices === b.indices || a.indices.every((idx, i) => idx === b.indices[i]);
}

// Subtract a proven rectangle from the remaining uncovered rectangles of ONE
// fallback. Touching boundaries have no area; adjacent replacements may jointly
// retire the tile. Limit fragmentation conservatively for adversarial layouts.
export function subtractCoverage(gaps, cover) {
  const next = [];
  for (const gap of gaps) {
    const [x0, y0, x1, y1] = gap;
    const l = Math.max(x0, cover[0]), b = Math.max(y0, cover[1]);
    const r = Math.min(x1, cover[2]), t = Math.min(y1, cover[3]);
    if (l >= r || b >= t) {
      next.push(gap);
    } else {
      if (x0 < l) next.push([x0, y0, l, y1]);
      if (r < x1) next.push([r, y0, x1, y1]);
      if (y0 < b) next.push([l, y0, r, b]);
      if (t < y1) next.push([l, t, r, y1]);
    }
    if (next.length > MAX_FALLBACK_TILES) return gaps;
  }
  return next;
}

// Decode one R32UI tile word exactly as the data shader does (0 = nodata), widened to a double.
const wordView = new DataView(new ArrayBuffer(4));
export function decodeR32ui(word) {
  if (word === 0) return NaN;
  wordView.setUint32(0, (word ^ 0x7f800000) >>> 0, true);
  return wordView.getFloat32(0, true);
}

// Barycentric inverse of a tile mesh. `mesh` holds [x, y, u, v] per vertex with x/y the
// origin-relative EPSG:3857 position reconstructed from the df64 words (hi + lo) in doubles,
// so the inversion sees the same positions the vertex shader's TwoSum draws.
export function meshPixel(mesh, indices, ni, x, y) {
  const v = mesh;
  for (let i = 0; i < ni; i += 3) {
    const a = 4 * indices[i], b = 4 * indices[i + 1], c = 4 * indices[i + 2];
    const dx = x - v[c], dy = y - v[c + 1];
    const det = (v[b + 1] - v[c + 1]) * (v[a] - v[c]) + (v[c] - v[b]) * (v[a + 1] - v[c + 1]);
    if (!det) continue;
    const l1 = ((v[b + 1] - v[c + 1]) * dx + (v[c] - v[b]) * dy) / det;
    const l2 = ((v[c + 1] - v[a + 1]) * dx + (v[a] - v[c]) * dy) / det;
    const l3 = 1 - l1 - l2;
    if (l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9) {
      return [l1 * v[a + 2] + l2 * v[b + 2] + l3 * v[c + 2], l1 * v[a + 3] + l2 * v[b + 3] + l3 * v[c + 3]];
    }
  }
  return null;
}

// 24 B vertices [off_hi.xy, off_lo.xy, px.uv] -> f64 [hi + lo, uv] per vertex.
export function meshFromVertices(verts) {
  const n = verts.length / 6, mesh = new Float64Array(4 * n);
  for (let i = 0; i < n; i++) {
    mesh[4 * i] = verts[6 * i] + verts[6 * i + 2];
    mesh[4 * i + 1] = verts[6 * i + 1] + verts[6 * i + 3];
    mesh[4 * i + 2] = verts[6 * i + 4];
    mesh[4 * i + 3] = verts[6 * i + 5];
  }
  return mesh;
}

// NativeRenderer methods managing the fallback tiles of earlier manifests, installed
// on its prototype by gl_native.js. `this` is the renderer.
export class FallbackCoverage {
  // Keep each dropped scene just above its preceding surviving painter, ordered
  // by the resolved painter indices in `this.sceneOrder`.
  updateSceneHistory() {
    const after = new Map(), retained = new Set(this.fallbackTiles.map(t => t.prefix));
    let anchor = null;
    for (const key of this.sceneHistory) {
      if (this.sceneOrder.has(key)) anchor = key;
      else if (retained.has(key)) {
        if (!after.has(anchor)) after.set(anchor, []);
        after.get(anchor).push(key);
      }
    }
    const ordered = [...this.sceneOrder.entries()].sort((a, b) => a[1] - b[1]).map(([key]) => key);
    this.sceneHistory = after.get(null) ?? [];
    for (const key of ordered) this.sceneHistory.push(key, ...(after.get(key) ?? []));
  }

  // Snapshot the previous painter order before changing the stack or manifest.
  // Rust's residency ledger owns every tile: a dropped tile survives only while
  // the ledger keeps it (an EVICT command releases its texture), and is drawn
  // below replacement pixels until the query settles. Draw at most
  // MAX_FALLBACK_TILES of them, most recently drawn first; never evict here.
  captureFallback(active) {
    const previous = new Set([...this.fallbackTiles, ...this.drawTiles]);
    this.fallbackTiles = [...previous].filter(t => t.tex && t.readyRows && !active(t));
    if (this.fallbackTiles.length > MAX_FALLBACK_TILES) {
      this.fallbackTiles.sort((a, b) => b.lastUse - a.lastUse);
      this.fallbackTiles.length = MAX_FALLBACK_TILES;
    }
  }

  // Coarse tiles only, in painter order: a mosaic's preview below its coverage
  // floor. The worker asks for this only when no coarse tile was omitted on
  // fine evidence or cancelled through the padded screen grid (only exact
  // coarse witnesses, valid at any size) and none was dropped here
  // (coarseDroppedViews), so no fine tile's proof is at stake and hidden coarse
  // tiles leave no hole. Settled frames drop underlays from drawTiles, so
  // collect the current manifest's from the resident set. Fallback underlays
  // still painted stay beneath them, but only those of a view `previewView(view)`
  // certifies the same way and that lost no coarse tile.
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

  // Stop painting fallback tiles. They stay resident until Rust's ledger evicts them.
  releaseFallback() {
    if (!this.fallbackTiles.length) return;
    this.fallbackTiles = [];
    this.updateSceneHistory();
    this.updatePaintOrder();
  }

  pruneFallback(t, notify = true) {
    if (!this.fallbackTiles.length || t.level !== 0 || !t.opaque || t.readyRows !== t.h) return;
    const rect = solidRectangle(t);
    const keep = this.fallbackTiles.filter(old => {
      if (rect) old.uncovered = subtractCoverage(old.uncovered, rect);
      return old.uncovered.length && !sameFootprint(old, t);
    });
    if (keep.length !== this.fallbackTiles.length) {
      this.fallbackTiles = keep;
      this.updatePaintOrder(notify);
    }
  }
}

// NativeRenderer methods for HUD labels and value inspection, installed on its
// prototype by gl_native.js. `this` is the renderer.
export class TileQueries {
  // Labels are consumed at HUD cadence. Reuse the records across frames and
  // avoid walking tile copies or building labels at all for an unobserved draw.
  frameLabels() {
    let count = 0;
    const bounds = this.drawBounds;
    if (bounds) {
      for (const t of this.drawTiles) {
        const ox = t.origin[0], oy = t.origin[1];
        if (oy + t.bbox[3] < bounds[1] || oy + t.bbox[1] > bounds[3]) continue;
        // Label the world-space bounds center: a regular tile's origin is its IFD's anchor.
        const cx = ox + (t.bbox[0] + t.bbox[2]) / 2, cy = oy + (t.bbox[1] + t.bbox[3]) / 2;
        const last = Math.floor((bounds[2] - ox - t.bbox[0]) / WORLD);
        for (let k = Math.ceil((bounds[0] - ox - t.bbox[2]) / WORLD); k <= last; k++) {
          const label = this.labelPool[count] ??= {};
          label.key = t.key;
          label.x = cx + k * WORLD;
          label.y = cy;
          label.rows = t.readyRows;
          label.h = t.h;
          this.labels[count++] = label;
        }
      }
    }
    this.labels.length = count;
    return this.labels;
  }

  // Exact scalar value under an EPSG:3857 point, as drawn: the fine level wins over the
  // underlay, rows past the ready frontier fall through (the shader discards them), and nodata
  // texels are opaque hits with `valid: false`. Inverts the drawn df64 mesh, so curved
  // polar/UTM tiles resolve exactly. Always null for RGBA8 layers (see `cpuBytes`).
  // Mosaic painters discard nodata, so the topmost valid drawn texel wins there; a location
  // every covering painter leaves nodata reports the topmost one. `scene` is its painter index.
  lookup(x, y) {
    // A paged view resolves the point through its scene mesh and the pool (./paged_view.js).
    if (this.pagedView) return this._pagedLookup(x, y);
    if (this.isRgba || !(Math.abs(y) < CAP)) return null;
    if (this.sceneKeys) {
      let hidden = null;
      for (let j = this.paintTiles.length - 1; j >= 0; j--) {
        const hit = this.hit(this.paintTiles[j], x, y);
        if (!hit) continue;
        if (hit.valid) return hit;
        hidden ??= hit;
      }
      return hidden;
    }
    const levels = this.underlayIfd == null ? [this.ifd] : [this.ifd, this.underlayIfd];
    for (const ifd of levels) {
      for (const t of this.tiles.values()) {
        if (t.ifd !== ifd) continue;
        const hit = this.hit(t, x, y);
        if (hit) return hit;
      }
    }
    return null;
  }

  hit(t, x, y) {
    if (!t.tex || !t.values || !t.mesh || !t.readyRows) return null;
    const [left, bottom, right, top] = t.bbox;
    const ly = y - t.origin[1];
    if (ly < bottom || ly > top) return null;
    let lx = x - t.origin[0];
    lx -= Math.round((lx - (left + right) / 2) / WORLD) * WORLD;
    if (lx < left || lx > right) return null;
    const px = meshPixel(t.mesh, t.indices, t.ni, lx, ly);
    if (!px) return null;
    const col = Math.min(t.w - 1, Math.max(0, Math.floor(px[0])));
    const row = Math.min(t.h - 1, Math.max(0, Math.floor(px[1])));
    if (row >= t.readyRows) return null;
    const value = decodeR32ui(t.values[row * t.w + col]);
    const hit = { value, valid: !Number.isNaN(value), ifd: t.ifd, tx: t.tx, ty: t.ty, col, row };
    if (this.sceneKeys) {
      const scene = this.drawable(t) ? (t.scene ?? this.sceneOrder.get(t.prefix)) : this.sceneOrder.get(t.prefix);
      if (scene !== undefined) hit.scene = scene;
      if (!this.drawable(t)) {
        hit.fallback = true;
        hit.sceneKey = t.prefix;
      }
    }
    return hit;
  }
}
