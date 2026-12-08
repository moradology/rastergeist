// Type declarations for rastergeist/maplibre — a MapLibre GL JS custom layer that renders
// Rastergeist's native COG tile meshes inside MapLibre's own WebGL2 context.
//
// The declarations are structural: they do not import `maplibre-gl`, so they type-check
// against MapLibre GL JS v4 (`render(gl, matrix)`) and v5 (`render(gl, options)`) alike, and
// `RastergeistLayer` is assignable to both versions' `CustomLayerInterface`.

/** EPSG:3857 half-extent in meters (π · 6378137). */
export declare const CAP: number;
/** EPSG:3857 world width in meters. */
export declare const WORLD: number;
/** Built-in colormap names: grayscale, ndvi, viridis, magma, nlcd, worldcover. */
export declare const COLORMAPS: readonly ColormapName[];
export declare const DEFAULT_UPLOAD_BUDGET: Readonly<UploadBudget>;
export declare const DEFAULT_HILLSHADE: Readonly<Required<HillshadeOptions>>;

export type ColormapName = "grayscale" | "ndvi" | "viridis" | "magma" | "nlcd" | "worldcover";
/** RGBA color: `#rrggbb`, `#rrggbbaa`, `#rgb`, `rgb()/rgba()`, or `[r, g, b, a?]` (0–255). */
export type ColorLike = string | readonly [number, number, number] | readonly [number, number, number, number];
/**
 * A built-in name or ramp id (0–5), a list of ≥ 2 colors interpolated into a continuous
 * 256-entry LUT, or a 1024-byte RGBA8 LUT.
 */
export type Colormap = ColormapName | 0 | 1 | 2 | 3 | 4 | 5 | readonly ColorLike[] | Uint8Array;
export type FilterMode = "nearest" | "bilinear" | 0 | 1;
/** `[min, max]` (finite, min < max) or `"auto"` (the first completed viewport's P2–P98). */
export type RangeSpec = readonly [number, number] | { min: number; max: number } | "auto";
/** `{ lng, lat }` (e.g. a MapLibre `LngLat`), `{ lon, lat }` or `[lng, lat]`. */
export type LngLatLike = { lng: number; lat: number } | { lon: number; lat: number } | readonly [number, number];
/** MapLibre's camera matrix argument: a v4 `mat4` or a v5 render options object. */
export type Mat4Like = ArrayLike<number> & { readonly length: number };

export interface MapLibreV5RenderOptions {
  defaultProjectionData?: { mainMatrix: Mat4Like; fallbackMatrix?: Mat4Like; [key: string]: unknown };
  modelViewProjectionMatrix?: Mat4Like;
  projectionMatrix?: Mat4Like;
  farZ?: number;
  nearZ?: number;
  fov?: number;
  [key: string]: unknown;
}

/** The subset of `maplibregl.Map` the layer uses. */
export interface MapLike {
  triggerRepaint(): void;
  on(type: string, listener: (...args: any[]) => void): unknown;
  off(type: string, listener: (...args: any[]) => void): unknown;
  once?(type: string, listener: (...args: any[]) => void): unknown;
  getZoom?(): number;
  getRenderWorldCopies?(): boolean;
  fitBounds?(bounds: [[number, number], [number, number]], options?: Record<string, unknown>): unknown;
  addLayer?(layer: any, beforeId?: string): unknown;
  getLayer?(id: string): unknown;
  getLayersOrder?(): string[];
  isStyleLoaded?(): boolean | void;
}

export interface HillshadeOptions {
  enabled?: boolean;
  /** Light azimuth in degrees clockwise from north (default 315, i.e. north-west). */
  azimuth?: number;
  /** Light altitude above the horizon in degrees, 1–90 (default 45). */
  altitude?: number;
  /** Blend of relief into the colormap, 0–1 (default 0.65). */
  strength?: number;
  /** Vertical exaggeration applied to the elevation gradient (default 1). */
  exaggeration?: number;
}

export interface UploadBudget {
  /** Max bytes replayed into the GPU per MapLibre frame (default 4 MiB). At least one op always runs. */
  bytes: number;
  /** Max milliseconds spent on uploads per frame (default 4). */
  ms: number;
}

export interface SourceSpec {
  /** One COG URL, a comma-separated list, or an array of band URLs (bound as b0, b1, …). */
  url?: string | readonly string[];
  urls?: readonly string[];
  /** Scalar expression over the bands (default `"b0"`), e.g. `"(b1 - b0) / (b1 + b0)"`. */
  formula?: string;
  /** Band bindings for `formula` (default `{ b0: 0, b1: 1, … }`). */
  env?: Record<string, number | { idx: number; addOffset?: number; scale?: number }>;
  /** True-Color: three channel formulas, a `"r, g, b"` string, or `true` (b0, b1, b2). */
  rgb?: true | string | readonly [string, string, string];
  /** RGB display gamma (default 1). */
  gamma?: number;
  colormap?: Colormap;
  ramp?: Colormap;
  discrete?: boolean;
  range?: RangeSpec;
  filter?: FilterMode;
  resample?: FilterMode;
}

export interface RastergeistLayerOptions extends SourceSpec {
  /** MapLibre layer id (default `"rastergeist"`). */
  id?: string;
  /** Opacity, 0–1 (default 1). */
  opacity?: number;
  vmin?: number;
  vmax?: number;
  hillshade?: boolean | HillshadeOptions;
  /** Draw the curved tile meshes and streaming row frontier on top (debug). */
  showMesh?: boolean;
  /** Per-frame upload budget (default `{ bytes: 4 MiB, ms: 4 }`). */
  uploadBudget?: Partial<UploadBudget>;
  /** Max relayed bytes in flight before the worker pauses decoding (default 8 MiB). */
  relayWindow?: number;
  /** WASM arena budget in bytes (default 32 MiB). */
  arenaBytes?: number;
  /** GPU tile-cache budget in bytes (default: device tier, 32–192 MiB). */
  gpuBudgetBytes?: number;
  /** Run the GLSL decode/df64 self-test on MapLibre's context in `onAdd` (default true). */
  selfTest?: boolean;
  /** Re-read GL state after restoring it: `"sampled"` (default), `"always"`/`true`, or `false`. */
  verifyState?: "sampled" | "always" | boolean;
  /** Debounce and max wait between camera changes and worker re-plans (ms; defaults 90 / 350). */
  planDelayMs?: number;
  planMaxWaitMs?: number;
  /** Max world copies drawn on each side of the camera (default 4). */
  maxWorldCopies?: number;
  /** Horizon clamp for pitched views, in multiples of the near footprint radius (default 6). */
  maxPitchExtent?: number;
  /** Re-add the layer after MapLibre v5 removes it on WebGL context loss (default true). */
  restoreOnContextLoss?: boolean;
  /** Worker module URL (default `../host/worker.js` next to this module). */
  workerUrl?: string | URL;
  /** Worker constructor override (tests, bundlers). */
  workerFactory?: (url: string | URL) => WorkerLike;
  /** Throttled telemetry callback (≤ 4 Hz plus state changes). */
  onTelemetry?: (telemetry: RastergeistTelemetry) => void;
}

export interface WorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
  onmessage: ((ev: { data: any }) => void) | null;
  onerror: ((ev: any) => void) | null;
}

export interface StateHygieneStatus {
  /** Number of post-restore verifications performed. */
  checks: number;
  /** Total GL state values found different from their pre-frame snapshot (0 = clean). */
  leaks: number;
  lastLeak: string[] | null;
  ok: boolean;
  mode: "sampled" | "always" | boolean;
}

export interface ViewportSketch {
  valid: number;
  invalid: number;
  min: number;
  max: number;
  mean: number;
  stddev: number;
  p2: number;
  p50: number;
  p98: number;
  bins: number[];
  rampColors: string[];
}

export interface RastergeistTelemetry {
  state: "starting" | "streaming" | "uploading" | "idle" | "context-lost" | "failed" | "removed";
  apiVersion: 4 | 5 | null;
  projection: "mercator" | "globe" | null;
  bytesFetched: number;
  httpRequests: number;
  /** Tiles drawn this frame (fine level plus any coarser underlay). */
  activeTiles: number;
  residentTiles: number;
  drawCalls: number;
  culledCopies: number;
  worldCopies: number[];
  queuedUploads: number;
  queuedBytes: number;
  uploadedBytes: number;
  uploadedOps: number;
  strips: number;
  maxUploadBytesPerFrame: number;
  uploadBudget: UploadBudget;
  lastUploadMs: number;
  lastDrawMs: number;
  gpuBytes: number;
  gpuBudgetBytes: number | null;
  frames: number;
  drawFrames: number;
  repaintsRequested: number;
  plans: number;
  ifd: number | null;
  sketch: ViewportSketch | null;
  stateHygiene: StateHygieneStatus;
  selfTest: { tested: boolean; df64Verified: boolean; tier: string | null } | null;
  contextLosses: number;
  contextRestores: number;
  resyncs: number;
  errors: number;
  lastError: string | null;
}

export interface InspectResult {
  lng: number;
  lat: number;
  /** EPSG:3857 meters. */
  x: number;
  y: number;
  /** `"gpu"`: the drawn R32UI texel; `"engine"`: the WASM engine's warm-cache readout. */
  source: "gpu" | "engine";
  kind: "scalar" | "rgb";
  valid: boolean;
  /** NaN when `valid` is false (nodata). */
  value: number;
  rgb: [number, number, number] | null;
  rgba: [number, number, number, number] | null;
  ifd: number | null;
  tile: { tx: number; ty: number; col: number; row: number } | null;
  gpu: { value: number; valid: boolean; ifd: number; tx: number; ty: number; col: number; row: number } | null;
  exact: Record<string, unknown> | null;
}

export interface LayerStyle {
  colormap: ColormapName | "custom";
  range: [number, number];
  autoRange: boolean;
  filter: "nearest" | "bilinear";
  discrete: boolean;
  opacity: number;
  hillshade: Required<HillshadeOptions>;
  meshOverlay: boolean;
}

export interface RastergeistLayerEvents {
  ready: { renderer: string; capabilities: Record<string, unknown> };
  view: { rowStreaming: boolean; proof: Record<string, unknown> };
  progress: Record<string, unknown>;
  done: Record<string, unknown>;
  styled: Record<string, unknown>;
  error: { message: string; fatal?: boolean; error?: Error };
  telemetry: RastergeistTelemetry;
  context: { state: "lost" | "restored" | "removed" };
}

export declare class RastergeistLayer {
  constructor(options?: RastergeistLayerOptions);
  readonly id: string;
  readonly type: "custom";
  readonly renderingMode: "2d";
  /** The map while added, otherwise null. */
  map: MapLike | null;
  /** True once the worker and WASM engine are ready. */
  readonly ready: boolean;

  // CustomLayerInterface
  onAdd(map: MapLike, gl: WebGL2RenderingContext | WebGLRenderingContext): void;
  render(gl: WebGL2RenderingContext | WebGLRenderingContext, matrixOrOptions: Mat4Like | MapLibreV5RenderOptions): void;
  onRemove(map: MapLike, gl: WebGL2RenderingContext | WebGLRenderingContext): void;

  // Source
  setUrl(url: string | readonly string[], options?: Omit<SourceSpec, "url" | "urls">): this;
  setSource(source: SourceSpec | string | readonly string[]): this;
  getSource(): { urls: string[]; formula: string | null; rgb: string[] | null; gamma: number } | null;
  /** Probe the TIFF headers and resolve the footprint as `[[west, south], [east, north]]`. */
  getSourceBounds(options?: { timeoutMs?: number }): Promise<[[number, number], [number, number]] | null>;
  /** `map.fitBounds` to the source footprint. */
  fitToSource(options?: Record<string, unknown>): Promise<[[number, number], [number, number]] | null>;

  // Style
  setColormap(colormap: Colormap, options?: { discrete?: boolean }): this;
  setRamp(colormap: Colormap, options?: { discrete?: boolean }): this;
  setRange(min: number, max: number): this;
  setRange(range: RangeSpec): this;
  setOpacity(opacity: number): this;
  setFilter(mode: FilterMode): this;
  setResample(mode: FilterMode): this;
  setHillshade(options: boolean | HillshadeOptions): this;
  setMeshOverlay(enabled: boolean): this;
  getStyle(): LayerStyle;

  // Queries
  inspect(lngLat: LngLatLike, options?: { timeoutMs?: number }): Promise<InspectResult | null>;
  inspectRendered(lngLat: LngLatLike): InspectResult | null;
  getTelemetry(): RastergeistTelemetry;

  // Events
  on<K extends keyof RastergeistLayerEvents>(event: K, handler: (payload: RastergeistLayerEvents[K]) => void): () => void;
  off<K extends keyof RastergeistLayerEvents>(event: K, handler: (payload: RastergeistLayerEvents[K]) => void): void;
}

export declare function createRastergeistLayer(options?: RastergeistLayerOptions): RastergeistLayer;
export default RastergeistLayer;

// ------------------------------------------------------------------ advanced / testing exports

/** WebGL2 state snapshot/restore used around every GL-touching section. */
export declare class GLStateGuard {
  constructor(gl: WebGL2RenderingContext, options?: { units?: number[] });
  readonly checks: number;
  readonly leaks: number;
  readonly lastLeak: string[] | null;
  static snapshot(gl: WebGL2RenderingContext, units?: number[], full?: boolean): Record<string, unknown>;
  static apply(gl: WebGL2RenderingContext, snapshot: Record<string, unknown>, units?: number[]): void;
  static diff(gl: WebGL2RenderingContext, snapshot: Record<string, unknown>, units?: number[]): string[];
  save(full?: boolean): void;
  restore(verify?: boolean): string[];
  run<T>(fn: () => T, options?: { full?: boolean; verify?: boolean }): T;
  prepareUploads(): void;
  prepareDraw(): void;
}

export declare class MirrorDriftError extends Error {}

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
  { rampKind?: number; paletteBytes: Uint8Array | null; discrete: boolean; name: ColormapName | "custom" };
export declare function lightVector(azimuth: number, altitude: number): [number, number, number];
export declare const LAYER_VERTEX_SHADER: string;
export declare const LAYER_DATA_SHADER: string;
export declare const LAYER_RGBA_SHADER: string;
/** NativeRenderer subclass drawing the replayed tile cache with the layer's programs. */
export declare class SharedTileRenderer {
  constructor(gl: WebGL2RenderingContext, capabilities: Record<string, unknown>, ledger?: unknown);
  static cost(op: { op: string; [key: string]: unknown }): number;
  apply(op: { op: string; [key: string]: unknown }): void;
  dispose(): void;
  readonly tiles: Map<string, unknown>;
  readonly drawTiles: unknown[];
  readonly gpuBytes: number;
}
