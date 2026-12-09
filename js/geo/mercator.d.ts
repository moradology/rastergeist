/** EPSG:3857 half-extent in meters (π · 6378137, bit-identical to `Math.PI * 6378137`). */
export declare const CAP: 20037508.342789244;
/** Alias of `CAP` under its historical client name. */
export declare const ORIGIN_SHIFT: 20037508.342789244;
/** EPSG:3857 world width in meters. */
export declare const WORLD: number;
/** Latitude (degrees) at which Web Mercator y reaches ±CAP. */
export declare const MAX_LAT: 85.0511287798066;
/** Lon/lat (degrees) → EPSG:3857 meters. Unclamped: ±90° latitude maps to ±Infinity. */
export declare function lonLatTo3857(lon: number, lat: number): [number, number];
/** EPSG:3857 meters → lon/lat (degrees). Unclamped inverse of `lonLatTo3857`. */
export declare function mercator3857ToLonLat(x: number, y: number): [number, number];
/**
 * Lon/lat (degrees) → EPSG:3857 meters with latitude clamped to the Mercator cap
 * (|lat| >= MAX_LAT maps to ±CAP; lat 0 maps to exactly 0). The STAC module's `lonLatTo3857`.
 */
export declare function lonLatTo3857Clamped(lon: number, lat: number): [number, number];
/** EPSG:3857 meters → lon/lat (degrees), clamped to [-180, 180] × [-MAX_LAT, MAX_LAT]. */
export declare function epsg3857ToLonLat(x: number, y: number): [number, number];
/** EPSG:3857 `[minX, minY, maxX, maxY]` → clamped EPSG:4326 `[west, south, east, north]`. */
export declare function bounds3857ToBbox4326(bounds3857: readonly [number, number, number, number]): [number, number, number, number];
/** Inclusive world-copy index range of a tile (origin + local bbox) intersecting `[x0, x1]`. */
export declare function worldCopyRange(originX: number, left: number, right: number, x0: number, x1: number): [number, number];
/**
 * rg_plan's Camera3857::intersects: the camera `[x0, y0, x1, y1]` clipped to the Mercator cap
 * and reduced to at most two pieces in [-CAP, CAP], against periodic bounds `b`.
 */
export declare function cameraIntersects(camera: readonly [number, number, number, number], b: readonly number[]): boolean;
