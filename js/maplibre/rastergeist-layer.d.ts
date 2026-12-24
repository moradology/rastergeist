// Type declarations for rastergeist/maplibre — a MapLibre GL JS custom layer that renders
// Rastergeist's native COG tile meshes inside MapLibre's own WebGL2 context.
//
// The declarations are structural: they do not import `maplibre-gl`, so they type-check
// against MapLibre GL JS v4 (`render(gl, matrix)`) and v5 (`render(gl, options)`) alike, and
// `RastergeistLayer` is assignable to both versions' `CustomLayerInterface`.
//
// This entry point is the stable API. GL hygiene, projection math, shaders and the tile-cache
// renderer live in `rastergeist/maplibre/internals` (`./internals.d.ts`).

import type {
  RastergeistClientOptions, RequestContext, Capabilities, CompositeSpec, InspectSeriesOptions, SeriesResult, DoneMessage, ExactReadout, FormulaEnv, GpuReadout, MosaicScene, PagedNativeOptions, ProgressMessage, RastergeistEventMap, RequestError, StyledMessage, ViewMessage,
  ViewportSketch as CoreViewportSketch,
} from "../rastergeist.js";

export type { ExactReadout, GpuReadout } from "../rastergeist.js";

/** Built-in colormap names: grayscale, ndvi, viridis, magma, nlcd, worldcover. */
export declare const COLORMAPS: readonly ColormapName[];
export declare const DEFAULT_UPLOAD_BUDGET: Readonly<UploadBudget>;
export declare const DEFAULT_HILLSHADE: Readonly<Required<HillshadeOptions>>;

export type ColormapName = "grayscale" | "ndvi" | "viridis" | "magma" | "nlcd" | "worldcover";
/** RGBA color: `#rrggbb`, `#rrggbbaa`, `#rgb`, `rgb()/rgba()`, or `[r, g, b, a?]` (0–255). */
export type ColorLike = string | readonly [number, number, number] | readonly [number, number, number, number];
/**
 * A built-in name or ramp id (0–5), any `cmaps` colormap name, a list of ≥ 2 colors interpolated into a continuous
 * 256-entry LUT, or a 1024-byte RGBA8 LUT.
 */
export type Colormap = ColormapName | (string & {}) | 0 | 1 | 2 | 3 | 4 | 5 | readonly ColorLike[] | Uint8Array;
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

/** `map.fitBounds` options (padding keeps the footprint clear of overlaid UI). Unknown keys pass through. */
export interface FitOptions {
  padding?: number | { top?: number; bottom?: number; left?: number; right?: number };
  maxZoom?: number;
  duration?: number;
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
  fitBounds?(bounds: [[number, number], [number, number]], options?: FitOptions): unknown;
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
  composite?: CompositeSpec;
  /** Scalar or RGB mosaic scenes in bottom-to-top painter order. */
  scenes?: MosaicScene[];
  mosaic?: MosaicScene[];
  /** One COG URL, a comma-separated list, or an array of band URLs (bound as b0, b1, …). */
  url?: string | readonly string[];
  /** @deprecated Alias of `url` (array form). */
  urls?: readonly string[];
  /** @deprecated Alias of `url` (array form), matching `RenderOptions.sources` of the core client. */
  sources?: readonly string[];
  /** Scalar expression over the bands (default `"b0"`), e.g. `"(b1 - b0) / (b1 + b0)"`. */
  formula?: string;
  /** Band bindings for `formula` (default `{ b0: 0, b1: 1, … }`). */
  env?: FormulaEnv;
  /** True-Color: three channel formulas, a `"r, g, b"` string, or `true` (b0, b1, b2). */
  rgb?: true | string | readonly [string, string, string];
  /** RGB display gamma (default 1; > 1 brightens). */
  gamma?: number;
  colormap?: Colormap;
  /** @deprecated Alias of `colormap`. */
  ramp?: Colormap;
  /** Force categorical (nearest-class) lookup; defaults to true for `nlcd` / `worldcover`. */
  discrete?: boolean;
  /**
   * Stretch. Defaults: `"auto"` (viewport P2–P98) for scalar sources and `[0, 255]` for RGB
   * sources, which carry no viewport sketch. In `setSource()`, an omitted range keeps the current
   * scalar stretch when staying scalar, becomes `"auto"` when leaving RGB, and `[0, 255]` when
   * entering RGB.
   */
  range?: RangeSpec;
  filter?: FilterMode;
  /** @deprecated Alias of `filter`. */
  resample?: FilterMode;
}

export interface RastergeistLayerOptions extends SourceSpec, Pick<RastergeistClientOptions, "decodeWorkers" | "decodeWorkerUrl" | "decodeWorkerFactory" | "decoders"> {
  /** MapLibre layer id (default `"rastergeist"`). */
  id?: string;
  /** Opacity in [0, 1] (default 1). Out-of-range or non-numeric values throw `RangeError`. */
  opacity?: number;
  /** @deprecated Use `range: [vmin, vmax]`. */
  vmin?: number;
  /** @deprecated Use `range: [vmin, vmax]`. */
  vmax?: number;
  /** `true`, or options (hillshade stays off unless `enabled: true` or `true` is given). */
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
  /**
   * Re-add the layer after MapLibre v5 removes it on WebGL context loss (default true), below the
   * nearest layer formerly above it that the restored style holds. Not if another layer has taken its
   * id by then. v5 has no style to call `removeLayer` on until the restore; `layer.onRemove(map, gl)`,
   * `map.remove()` and closing the layer's `requests` cancel the re-add.
   */
  restoreOnContextLoss?: boolean;
  /**
   * Use the GPU virtual page pool (Manifest v4): the layer's view lives in one
   * `TEXTURE_2D_ARRAY` of fixed-size pages plus a page table and is drawn with one instanced
   * call, so layer opacity is applied once per pixel. Needs `selfTest` (the probe verifies
   * array sampling on MapLibre's context). Default true.
   */
  pagedNative?: boolean | PagedNativeOptions;
  /** Evaluate eligible expressions over native band textures. Default true. */
  gpuExpr?: boolean;
  /** Worker module URL. Default: a statically bundled `new Worker(new URL("../host/worker.js", import.meta.url))`. */
  workerUrl?: string | URL;
  /** Worker constructor override (tests, bundlers). */
  workerFactory?: (url: string | URL) => WorkerLike;
  /** Throttled telemetry callback (≤ 4 Hz plus state changes). */
  onTelemetry?: (telemetry: RastergeistTelemetry) => void;
  /**
   * Access scope from `createRequestContext()`. Closing it retires the worker tree and GPU bands,
   * fails the layer with `RequestContextClosedError` and suppresses the context-restore re-add. The
   * scope holds the layer only while it is added; a removed layer fails when it is added back.
   * Route hooks reach every worker incarnation through its own MessagePort broker.
   */
  requests?: RequestContext;
}

export interface WorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
  onmessage: ((ev: { data: any }) => void) | null;
  onerror: ((ev: any) => void) | null;
}

/** Counters of the Manifest v4 executor (`RastergeistTelemetry.paged`). */
export interface PagedTelemetry {
  manifests: number;
  commands: number;
  /** Commands naming a slot, page or window the renderer does not hold that way (0 when in lockstep). */
  divergences: number;
  pools: number;
  maps: number;
  /** Parked pages mapped back without an upload. */
  warmMaps: number;
  unmaps: number;
  evicts: number;
  windowMoves: number;
  ptFlushes: number;
  ptFlushBytes: number;
  stripSegments: number;
  segmentsSkipped: number;
  pool: { pageSize: number; atlas: number; layers: number; slots: number; used: number; parked: number; rgba: boolean } | null;
  pageTable: { windows: number; bytes: number } | null;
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

/** The core viewport sketch plus the 64 CSS colours of the active ramp (one per bin). */
export interface ViewportSketch extends CoreViewportSketch {
  rampColors: string[];
}

export interface RastergeistTelemetry {
  /** `"detached"` until the first `onAdd`; `"removed"` after `onRemove`. */
  state: "detached" | "starting" | "streaming" | "uploading" | "idle" | "context-lost" | "failed" | "removed";
  apiVersion: 4 | 5 | null;
  projection: "mercator" | "globe" | null;
  bytesFetched: number;
  httpRequests: number;
  /** Tiles drawn this frame (fine level plus any coarser underlay). */
  mappedPages: number;
  residentPages: number;
  /** Manifest v4 executor, page pool and page table counters; null unless `pagedNative` is active. */
  paged: PagedTelemetry | null;
  /** Paged scenes the last frame's data pass drew (0 or 1 for a single view). */
  scenesDrawn: number;
  claimTarget: "direct" | "private" | "budget-exceeded";
  /** Instanced draw calls of the last frame: one per drawn tile and pass, whatever the number of world copies. */
  drawCalls: number;
  /** World copies those draws covered (instances). */
  instances: number;
  culledCopies: number;
  worldCopies: number[];
  queuedUploads: number;
  queuedBytes: number;
  uploadedBytes: number;
  /** Page-table bytes flushed to the GPU (once per frame, after the frame's uploads). */
  pageTableBytes: number;
  uploadedOps: number;
  strips: number;
  maxUploadBytesPerFrame: number;
  uploadBudget: UploadBudget;
  lastUploadMs: number;
  lastDrawMs: number;
  /**
   * Milliseconds from posting the latest plan to the first frame that drew pixels its own query
   * uploaded (strip rows or a composite patch) inside the view frustum. Null until then, and for
   * a plan that failed first. Unlike the worker's `firstEmitMs`, it follows the upload and the
   * draw and ignores off-screen rows; rows uploaded while the camera looked away count on the
   * frame that shows them.
   */
  firstPaintMs: number | null;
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
  /** The texel MapLibre is drawing (scalar layers; main-thread cache). */
  gpu: GpuReadout | null;
  /** The engine's exact readout from its warm block cache (null from `inspectRendered`). */
  exact: ExactReadout | null;
}

export interface LayerStyle {
  /** `"custom"` for a color list or LUT. */
  colormap: ColormapName | "custom" | (string & {});
  range: [number, number];
  autoRange: boolean;
  filter: "nearest" | "bilinear";
  discrete: boolean;
  opacity: number;
  hillshade: Required<HillshadeOptions>;
  meshOverlay: boolean;
}

export interface LayerReadyEvent {
  /** Always `"relay"`: the worker decodes, MapLibre's context draws. */
  renderer: "relay";
  /** Self-test result and GPU budget tier of MapLibre's context. */
  capabilities: Capabilities;
}
export interface LayerErrorEvent {
  message: string;
  /** True when the layer stopped (no WebGL2, failed self-test, unrecoverable cache drift). */
  fatal: boolean;
  error?: Error;
}
export interface LayerContextEvent { state: "lost" | "restored" | "removed"; }

/** Event payloads. Worker messages reuse the core client's message types. */
export interface RastergeistLayerEvents {
  ready: LayerReadyEvent;
  /** A new tile manifest (query plan) reached the main thread. */
  view: ViewMessage;
  /** Streaming progress of the query in flight (throttled by the worker). */
  progress: ProgressMessage;
  /** The latest plan's first visible pixels were drawn (`RastergeistTelemetry.firstPaintMs`). */
  firstPaint: { type: "firstPaint"; viewportId: number; firstPaintMs: number };
  /** The query completed; carries the viewport sketch used by `range: "auto"`. */
  done: DoneMessage;
  /** A style change was applied by the worker (re-binned histogram, zero GETs). */
  styled: StyledMessage;
  error: LayerErrorEvent;
  /** A read failed: redacted and typed (see `RequestError`). */
  requestError: RequestError;
  telemetry: RastergeistTelemetry;
  context: LayerContextEvent;
  /** `installHeaderPack` finished: one outcome per entry. */
  packInstalled: RastergeistEventMap["packInstalled"][0];
  packError: RastergeistEventMap["packError"][0];
  /** `attachBlockStats` failed, or (with a `viewportId`) the viewport statistics of a plan did. */
  statsError: RastergeistEventMap["statsError"][0];
}

export declare class RastergeistLayer {
  installHeaderPack(bytes: Uint8Array, trust?: "verified" | "unverified"): boolean;
  attachBlockStats(source: string | number, bytes: Uint8Array, revision?: unknown): boolean;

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
  /**
   * Stop the worker and release GPU memory and listeners; the layer can be added again. Runs by itself
   * on `map.removeLayer()`, on `map.remove()`, and when a style set without a diff has loaded without
   * the layer or met a map `error` before it loaded. After `map.setStyle(null)`, which MapLibre does not
   * report, it runs one to two seconds later (later where the browser slows timers down, as in a
   * background tab). Another style set within a second always prevents that; the layer then stays until
   * that style has loaded. A style that never finishes loading is not detected: call
   * `map.removeLayer(id)` before, or this method after, setting it.
   */
  onRemove(map: MapLike, gl: WebGL2RenderingContext | WebGLRenderingContext): void;

  // Source
  setUrl(url: string | readonly string[], options?: Omit<SourceSpec, "url" | "urls">): this;
  setSource(source: SourceSpec | string | readonly string[]): this;
  setComposite(spec: CompositeSpec): this;
  getComposite(): CompositeSpec;
  getSource(): { scenes?: MosaicScene[]; urls: string[]; formula: string | null; rgb: string[] | null; gamma: number } | null;
  /**
   * Probe the TIFF headers and resolve the footprint as `[[west, south], [east, north]]`. Rejects
   * at once with `error.superseded === true` when a newer plan or probe replaces it.
   */
  getSourceBounds(options?: { timeoutMs?: number }): Promise<[[number, number], [number, number]] | null>;
  /** `map.fitBounds` to the source footprint. */
  fitToSource(options?: FitOptions): Promise<[[number, number], [number, number]] | null>;

  // Style
  setColormap(colormap: Colormap, options?: { discrete?: boolean }): this;
  setRamp(colormap: Colormap, options?: { discrete?: boolean }): this;
  setRange(min: number, max: number): this;
  setRange(range: RangeSpec): this;
  /** @throws RangeError unless `0 <= opacity <= 1`. */
  setOpacity(opacity: number): this;
  setFilter(mode: FilterMode): this;
  setResample(mode: FilterMode): this;
  /** `true`/`false` toggles; an options object updates the light and keeps the on/off state unless `enabled` is given. */
  setHillshade(options: boolean | HillshadeOptions): this;
  setMeshOverlay(enabled: boolean): this;
  getStyle(): LayerStyle;

  // Queries
  /** RGB series evaluate the first channel before styling. */
  inspectSeries(lngLat: LngLatLike, scenes?: MosaicScene[], opts?: Omit<InspectSeriesOptions, "scenes">): Promise<SeriesResult>;
  inspect(lngLat: LngLatLike, options?: { timeoutMs?: number }): Promise<InspectResult | null>;
  inspectRendered(lngLat: LngLatLike): InspectResult | null;
  getTelemetry(): RastergeistTelemetry;

  // Events
  on<K extends keyof RastergeistLayerEvents>(event: K, handler: (payload: RastergeistLayerEvents[K]) => void): () => void;
  off<K extends keyof RastergeistLayerEvents>(event: K, handler: (payload: RastergeistLayerEvents[K]) => void): void;
}

export declare function createRastergeistLayer(options?: RastergeistLayerOptions): RastergeistLayer;
export default RastergeistLayer;
