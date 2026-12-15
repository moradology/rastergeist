import { CAP, WORLD } from "../../geo/mercator.js";

const wordView = new DataView(new ArrayBuffer(4));
export function decodeR32ui(word) {
  if (word === 0) return NaN;
  wordView.setUint32(0, (word ^ 0x7f800000) >>> 0, true);
  return wordView.getFloat32(0, true);
}

// Barycentric inverse of a tile mesh. `mesh` holds [x, y, u, v] per vertex with x/y the
// origin-relative EPSG:3857 position reconstructed from the df64 words (hi + lo) in doubles,
// so the inversion sees the same positions the vertex shader's TwoSum draws.
export function meshPixel(mesh, indices, ni, x, y, forward = false) {
  const v = mesh, source = forward ? 2 : 0, target = forward ? 0 : 2;
  for (let i = 0; i < ni; i += 3) {
    const a = source + 4 * indices[i], b = source + 4 * indices[i + 1], c = source + 4 * indices[i + 2];
    const dx = x - v[c], dy = y - v[c + 1];
    const det = (v[b + 1] - v[c + 1]) * (v[a] - v[c]) + (v[c] - v[b]) * (v[a + 1] - v[c + 1]);
    if (!det) continue;
    const l1 = ((v[b + 1] - v[c + 1]) * dx + (v[c] - v[b]) * dy) / det;
    const l2 = ((v[c + 1] - v[a + 1]) * dx + (v[a] - v[c]) * dy) / det;
    const l3 = 1 - l1 - l2;
    if (l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9) {
      const offset = target - source;
      return [l1 * v[a + offset] + l2 * v[b + offset] + l3 * v[c + offset],
        l1 * v[a + offset + 1] + l2 * v[b + offset + 1] + l3 * v[c + offset + 1]];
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

// Sutherland-Hodgman scratch: [x, y, u, v] per vertex, reused across calls (no per-probe garbage).
let clipIn = new Float64Array(64), clipOut = new Float64Array(64);
// Keep the part of the `n`-gon in `src` where f0*x + f1*y + f2*u + f3*v + f4 >= 0; returns its size.
function clipPolygon(src, n, dst, f0, f1, f2, f3, f4) {
  let m = 0, p = 4 * (n - 1);
  let dp = f0 * src[p] + f1 * src[p + 1] + f2 * src[p + 2] + f3 * src[p + 3] + f4;
  for (let j = 0; j < n; j++) {
    const q = 4 * j, dq = f0 * src[q] + f1 * src[q + 1] + f2 * src[q + 2] + f3 * src[q + 3] + f4;
    if ((dp >= 0) !== (dq >= 0)) {
      const t = dp / (dp - dq);
      for (let k = 0; k < 4; k++) dst[4 * m + k] = src[p + k] + t * (src[q + k] - src[p + k]);
      m++;
    }
    if (dq >= 0) {
      for (let k = 0; k < 4; k++) dst[4 * m + k] = src[q + k];
      m++;
    }
    p = q;
    dp = dq;
  }
  return m;
}

// Whether the part of a tile mesh whose pixel coordinates lie in [u0, u1] x [v0, v1] meets,
// with positive area, the convex region where every plane [a, b, c] holds a*x + b*y + c >= 0
// (x, y origin-relative EPSG:3857). Each triangle is clipped against the rectangle in (u, v)
// and the planes in (x, y), so the answer is exact for the piecewise-affine mesh that is drawn.
export function meshRectMeets(mesh, indices, ni, rect, planes, envelope = null) {
  const u0 = rect[0], v0 = rect[1], u1 = rect[2], v1 = rect[3], np = planes.length;
  // Each clip adds at most one vertex to a convex polygon.
  if (clipIn.length < 4 * (7 + np)) {
    clipIn = new Float64Array(4 * (7 + np));
    clipOut = new Float64Array(4 * (7 + np));
  }
  for (let i = 0; i < ni; i += 3) {
    const a = 4 * indices[i], b = 4 * indices[i + 1], c = 4 * indices[i + 2];
    if (Math.max(mesh[a + 2], mesh[b + 2], mesh[c + 2]) <= u0 || Math.min(mesh[a + 2], mesh[b + 2], mesh[c + 2]) >= u1 ||
        Math.max(mesh[a + 3], mesh[b + 3], mesh[c + 3]) <= v0 || Math.min(mesh[a + 3], mesh[b + 3], mesh[c + 3]) >= v1) continue;
    let src = clipIn, dst = clipOut, n = 3, swap;
    for (let k = 0; k < 4; k++) {
      src[k] = mesh[a + k];
      src[4 + k] = mesh[b + k];
      src[8 + k] = mesh[c + k];
    }
    for (let f = 0; f < 4 + np && n >= 3; f++) {
      if (f === 0) n = clipPolygon(src, n, dst, 0, 0, 1, 0, -u0);
      else if (f === 1) n = clipPolygon(src, n, dst, 0, 0, -1, 0, u1);
      else if (f === 2) n = clipPolygon(src, n, dst, 0, 0, 0, 1, -v0);
      else if (f === 3) n = clipPolygon(src, n, dst, 0, 0, 0, -1, v1);
      else n = clipPolygon(src, n, dst, planes[f - 4][0], planes[f - 4][1], 0, 0, planes[f - 4][2]);
      swap = src;
      src = dst;
      dst = swap;
    }
    if (n < 3) continue;
    let area = 0;
    for (let j = 0, p = 4 * (n - 1); j < n; p = 4 * j++) area += src[p + 2] * src[4 * j + 3] - src[4 * j + 2] * src[p + 3];
    if (!(Math.abs(area) > 1e-9)) continue;
    if (!envelope) return true;
    // At batch retirement keep the envelope of the clipped, uploaded rows.
    for (let j = 0; j < 4 * n; j += 4) {
      envelope[0] = Math.min(envelope[0], src[j]);
      envelope[1] = Math.min(envelope[1], src[j + 1]);
      envelope[2] = Math.max(envelope[2], src[j]);
      envelope[3] = Math.max(envelope[3], src[j + 1]);
    }
  }
  return envelope !== null && envelope[0] < envelope[2];
}

// The region of PagedView.stripVisible for an axis-aligned camera `bounds` (EPSG:3857, clipped
// to the Mercator cap): one plane set per world copy of a scene at origin (ox, oy) whose mesh
// spans [left, right] that can meet the bounds. The returned lists are scratch: the next call
// reuses them.
export function boundsRegion([x0, y0, x1, y1]) {
  const lo = Math.max(y0, -CAP), hi = Math.min(y1, CAP);
  const slots = [], copies = [];
  return (ox, oy, left, right) => {
    copies.length = 0;
    for (let k = Math.ceil((x0 - ox - right) / WORLD); k <= Math.floor((x1 - ox - left) / WORLD); k++) {
      const dx = ox + k * WORLD, planes = slots[copies.length] ??= [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]];
      planes.originX = dx;
      planes[0][2] = dx - x0;
      planes[1][2] = x1 - dx;
      planes[2][2] = oy - lo;
      planes[3][2] = hi - oy;
      copies.push(planes);
    }
    return copies;
  };
}

// World rectangle [x0, y0, x1, y1] of the pixel rectangle [x, y, w, h] of a width x height grid
// stretched over `bounds` with row 0 at the top (a viewport composite, a screen-patch frame).
export function gridRect([x0, y0, x1, y1], width, height, [x, y, w, h]) {
  const sx = (x1 - x0) / width, sy = (y1 - y0) / height;
  return [x0 + x * sx, y1 - (y + h) * sy, x0 + (x + w) * sx, y1 - y * sy];
}

/** The world-copy shift NativeRenderer.drawComposite gives a grid over `bounds` for a camera centred at `cx`. */
export function drawnCopy(bounds, cx) {
  return WORLD * Math.round((cx - (bounds[0] + bounds[2]) / 2) / WORLD);
}

// The part of the camera covered by the single displayed overview copy,
// expressed in the original build's coordinates.
export function overviewView(bounds, [l, b, r, t]) {
  const shift = drawnCopy(bounds, (l + r) / 2);
  const view = [Math.max(l - shift, bounds[0]), Math.max(b, bounds[1]),
    Math.min(r - shift, bounds[2]), Math.min(t, bounds[3])];
  return view[0] < view[2] && view[1] < view[3] ? view : null;
}

/** Whether two [x0, y0, x1, y1] rectangles overlap with positive area. */
export function rectsMeet(a, b) {
  return Math.min(a[2], b[2]) > Math.max(a[0], b[0]) && Math.min(a[3], b[3]) > Math.max(a[1], b[1]);
}

const QUAD_INDICES = Uint8Array.of(0, 1, 2, 2, 1, 3), UNIT_RECT = [0, 0, 1, 1];
const quad = Float64Array.of(0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1);
/** meshRectMeets for a world rectangle [x0, y0, x1, y1]; `planes` are relative to its top-left corner. */
export function worldRectMeets([x0, y0, x1, y1], planes) {
  quad[4] = quad[12] = x1 - x0;
  quad[9] = quad[13] = y0 - y1;
  return meshRectMeets(quad, QUAD_INDICES, 6, UNIT_RECT, planes);
}

/** Append to a list that keeps only its `limit` newest entries. */
export function keepNewest(list, item, limit = 64) {
  if (list.length >= limit) list.shift();
  list.push(item);
}

/**
 * The strips of one query uploaded so far, kept until their first paint is decided: a camera
 * that looks away when they arrive may come back to them without another upload. Rows of one
 * tile merge into runs (strip descriptors with a widened row range), exactly: only touching or
 * overlapping rows merge. At most `limit` runs are kept; past that the tile least recently
 * added to is forgotten (never the one being appended to while another remains), which can
 * only delay a first paint, never claim one for rows that were not uploaded.
 */
export class StripCoverage {
  constructor(limit = 256) {
    this.limit = limit;
    this.tiles = new Map();
    this.size = 0;
  }

  /** Record an uploaded strip (`desc` as PagedView.upload takes it). */
  add(desc) {
    const key = `${desc[2]}/${desc[3]}/${desc[4]}/${desc[7]}/${desc[10]}`;
    let start = desc[5], end = start + desc[6], runs = this.tiles.get(key);
    // Map order is recency order: re-insert the tile being appended to as the newest.
    if (runs) this.tiles.delete(key);
    this.tiles.set(key, runs ??= []);
    for (let i = runs.length - 1; i >= 0; i--) {
      const run = runs[i];
      if (run[5] > end || run[5] + run[6] < start) continue;
      start = Math.min(start, run[5]);
      end = Math.max(end, run[5] + run[6]);
      runs.splice(i, 1);
      this.size--;
    }
    const run = Array.from(desc);
    run[5] = start;
    run[6] = end - start;
    runs.push(run);
    this.size++;
    while (this.size > this.limit) {
      const [oldest, dropped] = this.tiles.entries().next().value;
      if (dropped === runs) {
        // The active tile is the newest key, so it is first only when it is the only one.
        runs.shift();
        this.size--;
      } else {
        this.tiles.delete(oldest);
        this.size -= dropped.length;
      }
    }
  }

  *runs() {
    for (const runs of this.tiles.values()) yield* runs;
  }

  /** Whether `test(desc)` holds for any run. */
  some(test) {
    for (const runs of this.tiles.values()) for (const run of runs) if (test(run)) return true;
    return false;
  }

  clear() {
    this.tiles.clear();
    this.size = 0;
  }
}
