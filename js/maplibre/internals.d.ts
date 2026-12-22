// Type declarations for rastergeist/maplibre/internals — not part of the stable API.
// GL state hygiene, float64 projection math, the layer's GLSL and the tile-cache renderer.

import type {
  Colormap, ColorLike, ColormapName, HillshadeOptions, Mat4Like, MapLibreV5RenderOptions, RangeSpec, SourceSpec, UploadBudget,
} from "./rastergeist-layer.js";

export declare const COLORMAPS: readonly ColormapName[];
export declare const DEFAULT_UPLOAD_BUDGET: Readonly<UploadBudget>;
export declare const DEFAULT_HILLSHADE: Readonly<Required<HillshadeOptions>>;
/** Web Mercator latitude limit (degrees). */
export declare const MAX_LAT: number;
export declare const TELEMETRY_INTERVAL_MS: number;
/** Texture units (0..14) the GL state guard tracks by default. */
export declare const TEXTURE_UNITS: readonly number[];
/** Minimal GLStateGuard scope computed for one MapLibre frame. */
export interface FrameGuardScope {
  units: readonly number[]; full: boolean; upload: boolean; draw: boolean; ubo: boolean;
}
export declare function frameGuardScope(
  renderer: unknown, queue: readonly unknown[], queueHead: number, budgetBytes: number, sourceScenes?: boolean,
): FrameGuardScope;
/** Stretch for RGB sources without an explicit `range`. */
export declare const RGB_DEFAULT_RANGE: readonly [number, number];
export declare function normalizeHillshade(base: Required<HillshadeOptions>, value: boolean | HillshadeOptions | undefined): Required<HillshadeOptions>;
export declare function normalizeRange(range: RangeSpec | null | undefined): { auto: boolean; vmin: number | null; vmax: number | null };
export declare function resolveSceneUrls<T extends { inputs: { url: string }[] }[]>(scenes: T): T;
export declare function normalizeSource(source: SourceSpec | string | readonly string[]): {
  urls: string[]; env: Record<string, unknown>; formula: string; rgb: string[] | null; gamma: number;
  irBytes: Uint8Array | null; rgbIrBytes: Uint8Array[] | null;
};
export declare function filterName(resample: 0 | 1): "nearest" | "bilinear";

/** EPSG:3857 half-extent in meters (π · 6378137). */
export declare const CAP: number;
/** EPSG:3857 world width in meters. */
export declare const WORLD: number;

/** WebGL2 state snapshot/restore used around every GL-touching section. */
export declare class GLStateGuard {
  constructor(gl: WebGL2RenderingContext, options?: { units?: readonly number[] });
  readonly checks: number;
  readonly leaks: number;
  readonly lastLeak: string[] | null;
  static snapshot(gl: WebGL2RenderingContext, units?: readonly number[], full?: boolean): Record<string, unknown>;
  static apply(gl: WebGL2RenderingContext, snapshot: Record<string, unknown>, units?: readonly number[]): void;
  static diff(gl: WebGL2RenderingContext, snapshot: Record<string, unknown>, units?: readonly number[]): string[];
  save(full?: boolean): void;
  restore(verify?: boolean): string[];
  run<T>(fn: () => T, options?: { full?: boolean; verify?: boolean }): T;
  prepareUploads(): void;
  prepareReadback(): void;
  prepareDraw(): void;
}

/** Normalize MapLibre's render argument to a float64 Mercator-[0,1] → clip matrix. */
export declare function extractMatrix(arg: Mat4Like | MapLibreV5RenderOptions, worldSize?: number):
  { matrix: Float64Array; projection: "mercator" | "globe"; version: 4 | 5 } | null;
export declare function toMercatorUnits(x: number, y: number): [number, number];
export declare function fromMercatorUnits(mx: number, my: number): [number, number];
export declare function transform4(m: ArrayLike<number>, x: number, y: number, z?: number, w?: number): [number, number, number, number];
export declare function invert4(m: ArrayLike<number>): Float64Array | null;
export declare function cameraCenter3857(m: ArrayLike<number>): [number, number] | null;
export declare function relativeMatrix(m: ArrayLike<number>, center: readonly [number, number]): Float64Array;
export declare function splitDf64(v: number): [number, number];
/**
 * Per world copy of a scene at origin (ox, oy): planes [a, b, c], a*x + b*y + c >= 0 inside.
 * The returned lists are scratch storage, valid until the next call.
 */
export type StripRegion = (ox: number, oy: number, left: number, right: number) => number[][][];
/**
 * The view frustum (sides, near and far) and Mercator cap of one frame; `u64` is
 * `relativeMatrix(m, center)`, `copies` the world-copy indices the frame drew. `at(x, y)` is
 * the plane set of a single origin at world (x, y).
 */
export declare function frustumRegion(u64: ArrayLike<number>, center: readonly [number, number], copies: Iterable<number>):
  StripRegion & { at(x: number, y: number): number[][] };
export declare function emulateVertexF32(u32: ArrayLike<number>, originHi: readonly number[], originLo: readonly number[],
  offHi: readonly number[], offLo: readonly number[]): [number, number, number, number];
export declare function visibleBounds3857(m: ArrayLike<number>, width: number, height: number, options?: { maxExtent?: number }):
  { bounds: [number, number, number, number]; center: [number, number]; resolution: number; clamped: boolean } | null;
export declare function planViewport(m: ArrayLike<number>, width: number, height: number, options?: { maxExtent?: number; maxPixels?: number }):
  { bounds: [number, number, number, number]; width: number; height: number; center: [number, number]; resolution: number; clamped: boolean } | null;
export declare function worldCopyRange(originX: number, left: number, right: number, x0: number, x1: number): [number, number];
export declare function outsideFrustum(u: ArrayLike<number>, rx: number, ry: number, left: number, bottom: number, right: number, top: number): boolean;
export declare function toLngLat(value: unknown): [number, number] | null;
export declare function colorRampLut(colors: readonly ColorLike[]): Uint8Array;
export declare function normalizeColormap(colormap: Colormap, options?: { discrete?: boolean }):
  { rampKind?: number | string; paletteBytes: Uint8Array | null; discrete: boolean; name: ColormapName | "custom" | (string & {}) };
export declare function lightVector(azimuth: number, altitude: number): [number, number, number];
export declare const LAYER_VERTEX_SHADER: string;
/** Data passes of paged views (Manifest v4): one fragment resolves the fine level, its row frontier and the root fallback. */
export declare const LAYER_PAGED_DATA_SHADER: string;
export declare const LAYER_PAGED_RGBA_SHADER: string;
/** NativeRenderer subclass drawing the replayed tile cache with the layer's programs. */
export declare class SharedTileRenderer {
  constructor(gl: WebGL2RenderingContext, capabilities: Record<string, unknown>, ledger?: unknown,
    options?: { pagedNative?: boolean });
  /** Bytes of an op on the relay wire. */
  static wireBytes(op: { op: string; [key: string]: unknown }): number;
  /** Upload-budget bytes of an op: its wire bytes plus, for a `POOL`-bearing Manifest v4, the pool it allocates. */
  static cost(op: { op: string; [key: string]: unknown }): number;
  apply(op: { op: string; [key: string]: unknown }): boolean | void;
  dispose(): void;
  readonly gpuBytes: number;
  /** Whether the installed view is a paged one (Manifest v4). */
  readonly pagedView: boolean;
  /** Whether a frame has data to draw: a paged scene, or tiles. */
  readonly drawsData: boolean;
  /** Upload the page-table rows that changed; returns the bytes sent. */
  flushPages(): number;
  /** Whether a strip's rows are drawn inside `region` (see `frustumRegion`). */
  stripVisible(desc: ArrayLike<number>, region: StripRegion): boolean;
}
