// Web Mercator (EPSG:3857) constants and pure math shared by the client (`rastergeist.js`),
// the worker host (`host/worker.js`), the native renderer (`host/gl_native.js`), the MapLibre
// layer internals and the STAC mosaic builder (`stac/mosaic.js`). Zero dependencies.

/** EPSG:3857 half-extent in meters (π · 6378137, bit-identical to `Math.PI * 6378137`). */
export const CAP = 20037508.342789244;
/** Alias of `CAP` under its historical client name. */
export const ORIGIN_SHIFT = CAP;
/** EPSG:3857 world width in meters. */
export const WORLD = 2 * CAP;
/** Latitude (degrees) at which Web Mercator y reaches ±CAP. */
export const MAX_LAT = 85.0511287798066;

/** Lon/lat (degrees) → EPSG:3857 meters. Unclamped: ±90° latitude maps to ±Infinity. */
export function lonLatTo3857(lon, lat) {
  const x = (lon * ORIGIN_SHIFT) / 180.0;
  const y = (Math.log(Math.tan(((90.0 + lat) * Math.PI) / 360.0)) / (Math.PI / 180.0)) * (ORIGIN_SHIFT / 180.0);
  return [x, y];
}

/** EPSG:3857 meters → lon/lat (degrees). Unclamped inverse of `lonLatTo3857`. */
export function mercator3857ToLonLat(x, y) {
  const lon = (x / ORIGIN_SHIFT) * 180.0;
  const lat = (Math.atan(Math.exp((y / ORIGIN_SHIFT) * Math.PI)) * 360.0) / Math.PI - 90.0;
  return [lon, lat];
}

/**
 * Lon/lat (degrees) → EPSG:3857 meters with latitude clamped to the Mercator cap
 * (|lat| >= MAX_LAT maps to ±CAP; lat 0 maps to exactly 0). The STAC module's `lonLatTo3857`.
 */
export function lonLatTo3857Clamped(lon, lat) {
  const x = (lon * ORIGIN_SHIFT) / 180.0;
  if (lat === 0) return [x, 0];
  if (lat >= MAX_LAT) return [x, ORIGIN_SHIFT];
  if (lat <= -MAX_LAT) return [x, -ORIGIN_SHIFT];
  const y =
    (Math.log(Math.tan(((90.0 + lat) * Math.PI) / 360.0)) /
      (Math.PI / 180.0)) *
    (ORIGIN_SHIFT / 180.0);
  return [x, y];
}

/** EPSG:3857 meters → lon/lat (degrees), clamped to [-180, 180] × [-MAX_LAT, MAX_LAT]. */
export function epsg3857ToLonLat(x, y) {
  const lon = (x / ORIGIN_SHIFT) * 180.0;
  const latRad =
    2.0 * Math.atan(Math.exp((y / ORIGIN_SHIFT) * Math.PI)) - Math.PI / 2.0;
  const lat = (latRad * 180.0) / Math.PI;
  return [
    Math.max(-180, Math.min(180, lon)),
    Math.max(-MAX_LAT, Math.min(MAX_LAT, lat)),
  ];
}

/** EPSG:3857 `[minX, minY, maxX, maxY]` → clamped EPSG:4326 `[west, south, east, north]`. */
export function bounds3857ToBbox4326(bounds3857) {
  const [west, south] = epsg3857ToLonLat(bounds3857[0], bounds3857[1]);
  const [east, north] = epsg3857ToLonLat(bounds3857[2], bounds3857[3]);
  return [west, south, east, north];
}

/** Inclusive world-copy index range of a tile (origin + local bbox) intersecting `[x0, x1]`. */
export function worldCopyRange(originX, left, right, x0, x1) {
  return [Math.ceil((x0 - originX - right) / WORLD) || 0, Math.floor((x1 - originX - left) / WORLD) || 0];
}

/**
 * rg_plan's Camera3857::intersects: the camera `[x0, y0, x1, y1]` clipped to the Mercator cap
 * and reduced to at most two pieces in [-CAP, CAP], against periodic bounds `b`.
 */
export function cameraIntersects([x0, y0, x1, y1], b) {
  const lo = Math.max(y0, -CAP), hi = Math.min(y1, CAP);
  if (lo >= hi) return false;
  let pieces;
  if (x1 - x0 >= WORLD) pieces = [[-CAP, lo, CAP, hi]];
  else {
    let x = x0 % WORLD;
    x = x >= CAP ? x - WORLD : x < -CAP ? x + WORLD : x;
    const end = x + (x1 - x0);
    pieces = [[x, lo, Math.min(end, CAP), hi]];
    if (end > CAP) pieces.push([-CAP, lo, end - WORLD, hi]);
  }
  return pieces.some(p => b[1] <= p[3] && b[3] >= p[1] &&
    Math.ceil((p[0] - b[2]) / WORLD) <= Math.floor((p[2] - b[0]) / WORLD));
}
