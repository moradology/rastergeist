// Type declarations for the Rastergeist embeddable ES module (`rastergeist.js`).

// ----- Expression builder (re-exported from ./host/expr.js) -----

export declare class ExprRef {

  readonly id: number;
  add(other: ExprRef | number): ExprRef;
  sub(other: ExprRef | number): ExprRef;
  mul(other: ExprRef | number): ExprRef;
  div(other: ExprRef | number): ExprRef;
  gt(other: ExprRef | number): ExprRef;
  lt(other: ExprRef | number): ExprRef;
  abs(): ExprRef;
  sqrt(): ExprRef;
  log10(): ExprRef;
  clamp(lo: number, hi: number): ExprRef;
  coalesce(other: ExprRef | number): ExprRef;
  focalMean(window: number): ExprRef;
  focalMin(window: number): ExprRef;
  focalMax(window: number): ExprRef;
  focalStd(window: number): ExprRef;
  slope(): ExprRef;
  aspect(): ExprRef;
  tri(): ExprRef;
  tpi(window: number): ExprRef;
  roughness(): ExprRef;
  lee(window: number, looks: number): ExprRef;
  gammaMap(window: number, looks: number): ExprRef;
}

export declare class ExprBuilder {
  nodes: unknown[][];
  band(inputIdx: number, scale?: number, addOffset?: number): ExprRef;
  const(val: number): ExprRef;
  add(a: ExprRef | number, b: ExprRef | number): ExprRef;
  sub(a: ExprRef | number, b: ExprRef | number): ExprRef;
  mul(a: ExprRef | number, b: ExprRef | number): ExprRef;
  div(a: ExprRef | number, b: ExprRef | number): ExprRef;
  abs(x: ExprRef | number): ExprRef;
  sqrt(x: ExprRef | number): ExprRef;
  log10(x: ExprRef | number): ExprRef;
  clamp(x: ExprRef | number, lo: number, hi: number): ExprRef;
  gt(a: ExprRef | number, b: ExprRef | number): ExprRef;
  lt(a: ExprRef | number, b: ExprRef | number): ExprRef;
  where(cond: ExprRef | number, thenV: ExprRef | number, elseV: ExprRef | number): ExprRef;
  coalesce(a: ExprRef | number, b: ExprRef | number): ExprRef;
  isValid(x: ExprRef | number): ExprRef;
  focalMean(x: ExprRef | number, window: number): ExprRef;
  focalMin(x: ExprRef | number, window: number): ExprRef;
  focalMax(x: ExprRef | number, window: number): ExprRef;
  focalStd(x: ExprRef | number, window: number): ExprRef;
  slope(x: ExprRef | number): ExprRef;
  aspect(x: ExprRef | number): ExprRef;
  tri(x: ExprRef | number): ExprRef;
  tpi(x: ExprRef | number, window: number): ExprRef;
  roughness(x: ExprRef | number): ExprRef;
  lee(x: ExprRef | number, window: number, looks: number): ExprRef;
  gammaMap(x: ExprRef | number, window: number, looks: number): ExprRef;
  /** Encode all nodes into Rastergeist's compact little-endian binary IR. */
  encode(): Uint8Array;
}

/** Band binding: a bare input index, or an index with linear scale/offset. */
export type BandSpec = number | { idx: number; scale?: number; addOffset?: number };
export type FormulaEnv = Record<string, BandSpec>;

/** Compile e.g. `(nir - red) / (nir + red)` into binary IR. Throws on syntax/unknown-band errors. */
export declare function compileFormula(src: string, env: FormulaEnv): Uint8Array;

/** Adaptive wheel-zoom submit delay in ms (re-exported from ./host/wheel.js). */
export declare function wheelMotion(gapMs: number, deltaHistory?: number[]): "notch" | "continuous";
export declare function wheelSubmitDelay(gapMs: number): number;

/**
 * Stable `code`s on the error an `init()` rejects with (and on the worker's startup `error`
 * message). Browser capability failures (`wasm-unavailable`, `wasm-simd-unsupported`,
 * `wasm-compile-blocked`) are detected before any WASM binary is fetched; deployment faults
 * (`wasm-http-status`, `wasm-mime-type`, `wasm-invalid-module`, `wasm-abi-mismatch`) after.
 */
export declare const STARTUP_ERROR: Readonly<{
  WASM_UNAVAILABLE: "wasm-unavailable";
  SIMD_UNSUPPORTED: "wasm-simd-unsupported";
  COMPILE_BLOCKED: "wasm-compile-blocked";
  FETCH_FAILED: "wasm-fetch-failed";
  HTTP_STATUS: "wasm-http-status";
  MIME_TYPE: "wasm-mime-type";
  INVALID_MODULE: "wasm-invalid-module";
  ABI_MISMATCH: "wasm-abi-mismatch";
  NO_DRAWING_SURFACE: "no-drawing-surface";
  CANVAS_TRANSFER: "canvas-transfer-failed";
}>;
export type StartupErrorCode = (typeof STARTUP_ERROR)[keyof typeof STARTUP_ERROR];

/** One disk-cache instance's state (`proof.l2Diagnostics`). */
export interface DiskCacheDiagnostics {
  mode: "off" | "idb" | "auto" | "opfs";
  writerMode: "async" | "sync";
  backend: "off" | "opfs" | "idb";
  /** `createWritable` (planner), `createSyncAccessHandle` (decoders), `idb` blobs, or null when off. */
  writer: "createWritable" | "createSyncAccessHandle" | "idb" | null;
  /** Why OPFS or the whole cache is not in use, e.g. "opfs-probe-failed", "idb-blocked". */
  fallbackReason: string | null;
  opfsError: string | null;
  idbError: string | null;
  estimate: "unknown" | "ok" | "missing" | "stalled" | "error";
  lastWriteError: string | null;
  lastClear: { segments: number; removed: number; retained: number } | null;
  init: "uninit" | "opening" | "ready" | "failed";
  l2Hits: number;
  l2Misses: number;
  l2WriteDrops: number;
  l2QuotaDrops: number;
  l2MissingSegments: number;
  l2Corruptions: number;
  [key: string]: unknown;
}

// ----- Constants & helpers -----

export declare const ORIGIN_SHIFT: 20037508.342789244;
export declare const WORLD_SPAN: number;

export type RampName = "grayscale" | "ndvi" | "viridis" | "magma" | "nlcd" | "worldcover";
export type RampKind = 0 | 1 | 2 | 3 | 4 | 5;
export declare const RAMP: Readonly<{ grayscale: 0; ndvi: 1; viridis: 2; magma: 3; nlcd: 4; worldcover: 5 }>;

export type ResampleName = "nearest" | "bilinear";
export type ResampleKind = 0 | 1;
export declare const RESAMPLE: Readonly<{ nearest: 0; bilinear: 1 }>;

/** True for discrete categorical palettes (4 / "nlcd", 5 / "worldcover"). */
export declare function isDiscreteRamp(ramp: RampKind | RampName | number | string): boolean;
/** Accepts 0..5 or a case-insensitive `RAMP` name. Throws `RangeError` otherwise. */
export declare function normalizeRamp(ramp: RampKind | RampName | number | string): RampKind;
/** Accepts 0/1 or "nearest"/"bilinear". Throws `RangeError` otherwise. */
export declare function normalizeResample(resample: ResampleKind | ResampleName | number | string): ResampleKind;

/**
 * Split a True-Color channel list such as `"r, g, b"` at its top-level commas (commas inside
 * function-call parentheses are kept). Throws `SyntaxError` unless exactly 3 non-empty parts.
 */
export declare function splitChannelFormulas(expr: string): [string, string, string];

/** [minX, minY, maxX, maxY] in EPSG:3857 meters. */
export type Bounds3857 = [number, number, number, number];
export interface Camera {
  /** Center X (EPSG:3857 m). */
  cx: number;
  /** Center Y (EPSG:3857 m). */
  cy: number;
  /** Resolution in meters per CSS pixel. */
  res: number;
}

export declare function lonLatTo3857(lon: number, lat: number): [number, number];
export declare function mercator3857ToLonLat(x: number, y: number): [number, number];
export declare function zoomToResolution(zoom: number): number;
export declare function resolutionToZoom(res: number): number;
export declare function viewportBounds(cx: number, cy: number, res: number, width: number, height: number): Bounds3857;
/** Pan by screen pixels (dx right, dy down); returns a new camera. */
export declare function panCamera(cam: Camera, dxPx: number, dyPx: number): Camera;
/** Pointer-anchored zoom: `factor` multiplies `res` (clamped to [minRes, maxRes]). */
export declare function zoomCameraAt(
  cam: Camera, factor: number, px: number, py: number, width: number, height: number,
  minRes?: number, maxRes?: number,
): Camera;

export interface FitCameraOptions {
  /** Fraction of the view the footprint may fill. Default 0.9. */
  fill?: number;
  /** CSS pixels reserved on the left (e.g. a HUD); the footprint centers in the rest. Default 0. */
  insetLeft?: number;
  /** Default 2. */
  minRes?: number;
  /** Default 5000. */
  maxRes?: number;
}
/** Camera framing EPSG:3857 `bounds` (e.g. a `probe()` footprint). Throws `RangeError` on empty bounds. */
export declare function fitCamera(bounds: Bounds3857, width: number, height: number, opts?: FitCameraOptions): Camera;

/**
 * Max source URLs (bands) per layer or mosaic scene. This is the client's UX cap. The engine's
 * hard caps live in one place, `rg-session`'s `limits` (read by the worker through
 * `Cmd::Limits`): 1024 scenes per mosaic, 256 inputs per scene, 4096 inputs per mosaic. The UX
 * cap is deliberately tighter; it is never looser than the engine's.
 */
export declare const MAX_SOURCES: 16;
/**
 * Parse comma-separated http(s) COG URLs (or an array), one per band. Relative URLs resolve
 * against `base`. Throws `TypeError` with a user-facing message.
 */
export declare function parseSourceUrls(text: string | string[], base?: string | URL): string[];

export type SlowMo = "off" | "net1" | "net02" | "paced" | "step";

/** Validated hash state; invalid or absent fields are `null`. */
export interface HashState {
  scene: string | null;
  mode: "native" | "patches";
  mesh: boolean;
  slow: SlowMo | null;
  grid: boolean;
  expr: string | null;
  arena: number | null;
  resample: ResampleKind | null;
  ramp: RampKind | null;
  /** `vmin`/`vmax` are both `null` unless both are finite and vmin < vmax. */
  vmin: number | null;
  vmax: number | null;
  /** `null` unless finite and 2 <= res <= 5000. */
  camera: Camera | null;
  /** Custom COG source URLs (`cog=` comma-separated absolute http(s) URLs), or `null`. */
  cog: string[] | null;
}

export interface HashStateInput {
  scene?: string | null;
  mode?: "native" | "patches" | null;
  mesh?: boolean | number | null;
  slow?: string | null;
  grid?: boolean | number | null;
  expr?: string | null;
  arena?: number | string | null;
  resample?: number | string | null;
  ramp?: number | string | null;
  vmin?: number | string | null;
  vmax?: number | string | null;
  camera?: Camera | [number, number, number] | null;
  cog?: string[] | null;
}

export declare function parseHashState(hashString?: string): HashState;
/**
 * Returns `"#" + URLSearchParams`; `null`/`undefined` fields are omitted, booleans become 1/0.
 * Signed or protected URLs (credentials in the URL, or a protected route of `requests`) are never
 * serialized: they are dropped from `cog`, and a `scene` that is one is omitted. Ordinary query
 * parameters of public URLs are kept.
 */
export declare function formatHashState(state: HashStateInput, options?: { requests?: RequestContext | null }): string;
/** True when `url` must stay out of share links: it carries credentials or a protected route of `requests` owns it. */
export declare function isUnshareableUrl(url: string, requests?: RequestContext | null): boolean;

// ----- Access scopes & redaction -----

/** What a request reads: raster bytes, a virtual store's child object, or catalog data. */
export type RequestKind = "raster" | "child" | "stac-search" | "parquet-manifest" | "parquet-range" | "header-pack";

/** One attempt of a protected request, as `transformRequest` and `refresh` see it. */
export interface RasterRequest {
  readonly kind: RequestKind;
  /** The resolved logical HTTP(S) object (unsigned). */
  readonly url: string;
  /** For `kind: "child"`: the virtual store it was resolved from (origin + path only). */
  readonly parentUrl?: string;
  readonly method: "GET" | "HEAD" | "POST";
  readonly mode: "range" | "head" | "whole" | "json";
  /** The exact `bytes=start-end` of this attempt, including suffix resumes. */
  readonly range?: string;
  readonly ifMatch?: string;
  /** The serialized STAC POST body (caller-thread searches only). */
  readonly body?: string;
  readonly attempt: number;
  readonly reason: "initial" | "refresh" | "retry" | "resume";
  /** Aborted when the request is cancelled, times out (provider deadline) or the scope closes. */
  readonly signal: AbortSignal;
}

/**
 * A signer's patch. v1 may change only the query of `url` (never origin, path or version
 * selectors) and add headers that are not engine-owned (`Range`, conditionals, `Host`,
 * `Content-Type`, `Cookie`, `Origin`, `Proxy-*`, `Sec-*`... are rejected). `expiresAtMs` is the
 * positive expiry evidence a later 403 needs to trigger `refresh`.
 */
export interface RequestPatch {
  url?: string;
  headers?: Record<string, string>;
  expiresAtMs?: number;
}

/**
 * A route classifying request URLs of one access scope. Every given criterion must hold
 * (`match`, `origin` + `pathPrefix`, `kinds`); the first matching route wins.
 */
export interface RequestRoute {
  /** Opaque, non-secret id (1-128 of `[A-Za-z0-9._:-]`; "signed" and "public" are reserved). */
  id: string;
  /** Absolute URL prefix(es) without query, fragment or credentials, or RegExp(s) tested against the href. */
  match?: string | RegExp | ReadonlyArray<string | RegExp>;
  /** Exact origin (scheme, host, port). Protected routes require HTTPS (loopback HTTP is allowed). */
  origin?: string;
  /** Normalized path prefix under `origin`, matched segment-wise (`/a` matches `/a/b`, not `/ab`). Default `/`. */
  pathPrefix?: string;
  /** Request kinds this route owns (default: all). A STAC route never signs rasters unless listed. */
  kinds?: readonly RequestKind[];
  /** Default `"protected"`: no persistent L2 reads or writes, `cache: "no-store"`, omitted from diagnostics and share links. */
  access?: "public" | "protected";
  /**
   * Opt-in L2 partition for a protected route: an app-issued opaque, non-secret id (never a token).
   * Partitioned entries are keyed by SHA-256 over ["rg-l2-v2", "scoped", partition, routeId,
   * logicalUrl, revision] and readable only after a live network read in the current scope pinned
   * a strong ETag and the object's length.
   */
  cachePartition?: string;
  /** Fetch credentials mode for this route's requests (protected routes only). Default `"omit"`. */
  credentials?: RequestCredentials;
  /** Static headers (e.g. `Authorization`), rotated with `RequestContext.updateHeaders`. Protected routes only. */
  headers?: Record<string, string>;
  /**
   * Sign one exact operation (method, range and suffix resume are each signed separately). Runs on
   * the thread that created the context; worker reads reach it through a MessagePort. Bounded by
   * the context's `providerTimeoutMs` (default 5 s). Protected routes only.
   */
  transformRequest?: (request: RasterRequest) => Promise<RequestPatch> | RequestPatch;
  /** `"route"` (default): one refresh per credential generation; `"object"`: per logical object too. */
  refreshScope?: "route" | "object";
  /**
   * Refresh credentials after a readable 401 (or a 403 with expiry evidence). One call is shared
   * by every waiting request; `"retry"` advances the credential generation and each waiter is
   * re-signed once, `"deny"` (or a throw or timeout) fails them. Never loops, never goes anonymous.
   */
  refresh?: (request: RasterRequest, status: 401 | 403) => Promise<"retry" | "deny">;
  /** Allow speculative prefetch on this route (default: true for public routes, false for protected ones). */
  prefetch?: boolean;
  /**
   * HTTP policy of reads this route owns (see docs/cors.md). Unrouted reads keep one attempt per
   * request (plus the existing conditional suffix resume) and compatible range handling.
   */
  http?: RequestHttpPolicy;
}

/**
 * Transient throttling and range policy of a configured route. One logical read spends at most
 * four physical attempts across credential refresh, throttle retries and suffix resume.
 */
export interface RequestHttpPolicy {
  /**
   * Retries of a `429`/`503` on a foreground `GET`/`HEAD` (never `POST`, `404`, `412`, `416` or a
   * changed pin). A visible `Retry-After` (seconds or HTTP-date) is honored, else capped exponential
   * backoff with full jitter; the origin cools down for every read of this scope. `transformRequest`
   * runs again after each wait. Default `2`.
   */
  maxTransientRetries?: 0 | 1 | 2;
  /**
   * Total time (ms) one read may wait on throttling. A `Retry-After` longer than what remains fails
   * the read with `retryAfterMs` instead of being shortened. Default `8000`.
   */
  maxWaitMs?: number;
  /**
   * `"strict"` requires a `Content-Range` on every `206` (default for protected routes);
   * `"compatible"` tolerates a CORS-hidden one when the whole requested body arrives (default for public routes).
   */
  rangeMode?: "compatible" | "strict";
  /** Send a strong `If-Match` on cross-origin range reads. Needs `Access-Control-Allow-Headers: If-Match`. Default `false`. */
  crossOriginIfMatch?: boolean;
}

/** Why a read failed, as classified without ever reading a server body. */
export type RequestErrorCode =
  | "unauthorized" | "forbidden" | "rate-limited" | "unavailable" | "network-or-cors" | "timeout" | "provider"
  | "range-ignored" | "range-unavailable" | "range-invalid" | "truncated" | "source-changed" | "http";

/**
 * A redacted network diagnostic: no URL query, header, validator or body ever appears in it.
 * An opaque Fetch `TypeError` is `"network-or-cors"` and never carries a guessed `status`.
 */
export interface RequestError {
  name: "RequestError";
  /** A fixed phrase for `code`. */
  message: string;
  code: RequestErrorCode;
  /** Opaque id of the logical read. */
  requestId: string;
  kind: RequestKind;
  phase: "prepare" | "headers" | "body" | "resume";
  method: "GET" | "HEAD" | "POST";
  /** Only for a status the server actually sent. */
  status?: number;
  /** Physical attempts spent so far (1-based). */
  attempt: number;
  /** The visible `Retry-After` in ms, e.g. when it exceeded the remaining `maxWaitMs`. */
  retryAfterMs?: number;
  /** Origin of the request (never a path or query). */
  origin?: string;
  /** Redacted source: origin + path, or `"[protected]"`. */
  sourceRef?: string;
  queryId?: number;
  seq?: number;
}

/** Classification of one URL under a `RequestContext`. */
export interface RequestAccess {
  scopeId: string;
  generation: number;
  routeId: string;
  access: "public" | "protected";
  partition: string | null;
  /** Path plus version selectors (`versionId`, `generation`, `snapshot`); never a signature. */
  logicalUrl: string | null;
  /** A protected route owns the URL: its signature is a managed wire credential outside the source identity. */
  managed: boolean;
}

/**
 * One immutable access scope (account, grant and representation). Bind clients, MapLibre layers
 * and STAC/GeoParquet/header-pack caches to it; `close()` rejects new work, fences late replies and
 * cache writes, retires workers and GPU bands, clears catalog/pack/footer caches and suppresses
 * MapLibre re-adds. `RastergeistClient.clearDiskCache()` remains the explicit global purge.
 */
export interface RequestContext {
  readonly scopeId: string;
  readonly generation: number;
  readonly closed: boolean;
  readonly signal: AbortSignal;
  readonly routes: readonly RequestRouteInfo[];
  resolve(url: string, base?: string | URL): RequestAccess;
  isProtected(url: string, base?: string | URL): boolean;
  assertOpen(): void;
  isCurrent(generation: number): boolean;
  guard<T>(promise: PromiseLike<T> | T): Promise<T>;
  onClose(fn: () => unknown): () => void;
  wire(): { scopeId: string; generation: number; routes: unknown[] };
  /**
   * Replace the static headers of a protected route (e.g. a rotated token) and advance its
   * credential generation. A public route is never promoted in place (throws `TypeError`).
   */
  updateHeaders(routeId: string, headers: Record<string, string>, options?: { expiresAtMs?: number }): void;
  /**
   * A `fetch` applying this scope's request hooks to caller-thread reads of `kind`: protected
   * routes get headers, credentials and signatures, no redirects and the shared 401/403
   * refresh; any other URL goes to `fetchImpl` untouched.
   */
  fetcher(kind: RequestKind, fetchImpl?: typeof fetch): typeof fetch;
  /** Internal: the MessagePort broker a worker tree reaches this thread's hooks through. */
  openBroker(options?: { workerGen?: number }): { port: MessagePort; close(): void };
  close(): Promise<void>;
}

/** The normalized (structured-clonable, function-free) form of a route. */
export interface RequestRouteInfo {
  readonly id: string;
  readonly access: "public" | "protected";
  readonly match: readonly (string | RegExp)[] | null;
  readonly origin: string | null;
  readonly pathPrefix: string | null;
  readonly kinds: readonly RequestKind[] | null;
  readonly cachePartition: string | null;
  readonly credentials: RequestCredentials;
  /** The route has a `transformRequest` (its requests are prepared on the caller thread). */
  readonly hooked: boolean;
  readonly refreshable: boolean;
  readonly refreshScope: "route" | "object";
  readonly prefetch: boolean;
}

export declare function createRequestContext(options?: {
  routes?: readonly RequestRoute[];
  /** Deadline for one `transformRequest` or `refresh` call. Default 5000 ms. */
  providerTimeoutMs?: number;
}): RequestContext;
/** All request kinds. */
export declare const REQUEST_KINDS: readonly RequestKind[];
/** A protected request the route policy refused (userinfo, plain HTTP, a redirect, an invalid patch, a provider timeout...). */
export declare class RequestRejectedError extends Error {
  constructor(code: string, message?: string);
  readonly name: "RequestRejectedError";
  readonly code: string;
}
/** A 401/403 that could not (or may no longer) be refreshed. */
export declare class RequestAuthError extends Error {
  constructor(status: number, message?: string);
  readonly name: "RequestAuthError";
  readonly status: number;
}
/** True for auth denials, route rejections and closed scopes: discovery stops instead of falling back. */
export declare function isRequestDenial(error: unknown): boolean;
export declare function isRequestContext(value: unknown): value is RequestContext;
export declare class RequestContextClosedError extends Error {
  constructor(message?: string);
  readonly name: "RequestContextClosedError";
}
/** `origin + pathname` of `url`: no query, fragment or userinfo. */
export declare function redactUrl(url: string | URL, base?: string | URL): string;

// ----- Client -----

export type RenderMode = "native" | "patches";
export type RenderType = "nativeTiles3857" | "nativeMosaic3857" | "pixelGrid2D" | "viewport3857" | "xyzTile" | "run";
export type TargetGrid = "mercator" | "pixel";
/** [left, top, right, bottom] in canonical Y-down source pixel-edge coordinates. */
export type PixelBounds = [number, number, number, number];
export interface TargetCameraOptions {
  grid: TargetGrid;
  bounds: Bounds3857 | PixelBounds;
}

export interface StyleOptions {
  /** Alias of `rampKind`; accepts names. */
  ramp?: RampKind | RampName | number | string;
  rampKind?: RampKind | RampName | number | string;
  vmin?: number;
  vmax?: number;
  resample?: ResampleKind | ResampleName;
  /** Custom 256-entry RGBA LUT. Dropped whenever a new ramp is set without one. */
  paletteBytes?: Uint8Array | null;
  /** Discrete categorical sampling; forces `resample = 0`. Defaults to `isDiscreteRamp(ramp)`. Ignored for RGB. */
  discrete?: boolean;
  /**
   * RGB only: display gamma (finite, > 0; default 1 = linear) applied after the `[vmin, vmax]`
   * stretch. Changing `vmin`, `vmax` or `gamma` of an RGB render re-renders (the stretch is
   * baked into RGBA8 strips); resampling changes stay zero-GET GPU updates.
   */
  gamma?: number;
}

/** Normalized style as sent to the worker. */
export interface NormalizedStyle {
  rampKind?: RampKind;
  vmin?: number;
  vmax?: number;
  resample?: ResampleKind;
  paletteBytes?: Uint8Array | null;
  discrete?: boolean;
  gamma?: number;
}

export interface AnalysisOptions {
  inputs: SourceInput[];
  sourceRevision?: string | number;
  formula?: string;
  env?: FormulaEnv;
  irBytes?: Uint8Array;
  signal?: AbortSignal;
  timeoutMs?: number;
}

export interface VectorOptions extends AnalysisOptions {
  /** EPSG:3857 pixel edges. */
  bounds: Bounds3857;
  width: number;
  height: number;
  resample?: "nearest" | "bilinear";
  output?: "geojson" | "mvt";
  /** MVT clipping bounds, defaulting to bounds. */
  tileBounds?: Bounds3857;
  layer?: string;
  extent?: number;
  buffer?: number;
}
export interface ContourOptions extends VectorOptions { levels: number[] }
export interface IsobandOptions extends VectorOptions { breaks: number[] }
export interface PolygonizeOptions extends VectorOptions { resample?: "nearest" }

export interface VectorCollection<P, G extends "MultiLineString" | "MultiPolygon"> {
  type: "FeatureCollection";
  features: Array<{
    type: "Feature";
    id: number;
    properties: P;
    geometry: {type: G; coordinates: G extends "MultiLineString" ? number[][][] : number[][][][]};
  }>;
}
export type ContourCollection = VectorCollection<{level: number}, "MultiLineString">;
export type IsobandCollection = VectorCollection<{lower: number; upper: number}, "MultiPolygon">;
export type ClassCollection = VectorCollection<{class: number}, "MultiPolygon">;

export interface ZonalOptions extends AnalysisOptions {
  geometry: {type: "Polygon"; coordinates: number[][][]} | {type: "MultiPolygon"; coordinates: number[][][][]};
  geometryCrs?: "EPSG:4326" | "EPSG:3857" | "source";
  ifd?: number;
  weighting?: "area" | "coverage";
  quantiles?: number[];
}

export interface ZonalStats {
  min: number | null;
  max: number | null;
  mean: number | null;
  std: number | null;
  /** Sum and count always use fractional coverage. */
  sum: number;
  count: number;
  /** Authalic on geographic grids, map-plane on projected grids. */
  areaM2: number | null;
  validPixels: number;
  maskedPixels: number;
  validPercent: number;
  /** Approximate DDSketch estimates over valid pixel samples. */
  quantiles: (number | null)[];
}

export interface SourceInput {
  /** Requires the optional format-virtual-zarr WASM build. */
  sourceKind?: "kerchunk" | "icechunk";
  /** Array path inside a Kerchunk or Icechunk store, defaulting to the root. */
  selection?: string;
  /** Icechunk branch name (default `"main"`). Mutually exclusive with `tag` and `snapshot`. */
  branch?: string;
  /** Icechunk tag name. Mutually exclusive with `branch` and `snapshot`. */
  tag?: string;
  /** Icechunk immutable snapshot ID. Mutually exclusive with `branch` and `tag`. */
  snapshot?: string;
  prefetch?: false;
  /** Set to `"off"` to opt this source out of persistent L2 disk caching. */
  cache?: "off";
  /** Override the matching formula operand. Value = (raw + addOffset) * scale.
   * Each RGB mosaic scene may supply its own coefficients. */
  scale?: number;
  addOffset?: number;
  url: string;
  band?: number;
  revision?: string | number;
}

/**
 * One painter scene of a native mosaic: a COG URL, one source, or several band inputs on the
 * same grid (an expression's `b0`, `b1`, … bind to them in order). Optional `bounds3857` lets
 * the planner skip scenes outside the viewport without reading their headers.
 */
export type MosaicScene =
  | string
  | (SourceInput & { bounds3857?: Bounds3857; id?: string; datetime?: string | null })
  | { inputs: SourceInput[]; prefetch?: false; cache?: "off"; bounds3857?: Bounds3857; id?: string; datetime?: string | null };
/** Max scenes per mosaic; equals the engine's hard cap (`MAX_SCENES` in `rg-session`). */
export declare const MAX_MOSAIC_SCENES: 1024;
/** Validate mosaic scenes into the worker's `{ inputs, id?, datetime?, bounds3857? }` records (throws `TypeError`). */
export declare function normalizeMosaic(
  mosaic: MosaicScene[],
  limit?: number,
): { inputs: SourceInput[]; id?: string; datetime?: string; bounds3857?: Bounds3857 }[];

export type CompositeSpec = "first-valid" | "min" | "max" | "mean" | "count" | "median" |
  { op: "percentile"; q: number } |
  { op: "best"; key: string; env?: FormulaEnv; maximize?: boolean };
export interface CompositeOptions {
  op: number;
  q?: number;
  keyIr?: Uint8Array;
  maximize?: boolean;
}
/** Planner operation and optional compiled per-pixel comparison key. */
export declare function compositeOptions(spec?: CompositeSpec | null, env?: FormulaEnv): CompositeOptions;
export interface SeriesRequest {
  type: "inspectSeries";
  x: number;
  y: number;
  level: number;
  fetch: boolean;
  scenes?: { inputs: SourceInput[]; bounds3857?: Bounds3857 }[];
  irBytes: Uint8Array;
}
export declare function seriesRequest(
  x: number,
  y: number,
  opts?: InspectSeriesOptions,
  irBytes?: Uint8Array,
): SeriesRequest;
export interface SeriesSample {
  scene: number; id?: string; datetime?: string;
  status: "ok" | "nodata" | "outside" | "sparse" | "not-resident" | "error";
  valid: boolean; value: number; raw: number; ifd: number; srcX: number; srcY: number;
}
export interface SeriesResult {
  x: number; y: number; samples: SeriesSample[];
  bytesFetched: number; httpGets: number; fromCache: number; ms: number;
}
export interface InspectSeriesOptions {
  scenes?: MosaicScene[];
  /** A cold fetching drill supersedes the active render. A cache-only drill never submits. */
  fetch?: boolean;
  level?: "render" | "finest" | number;
  onSample?: (sample: SeriesSample) => void;
  timeoutMs?: number;
}
export interface RenderOptions extends StyleOptions {
  /** Standalone scalar mosaics only. Skip full analytics and emit sketch after
   * paint on a grid up to 256 px per side. done.sketch is null in this mode.
   * Composites, including calibrated first-valid mosaics requiring per-scene
   * programs, ignore this option and retain exact analytics on done. */
  viewportStats?: "sampled";
  /** Standalone RGB and sampled scalar mosaics switch automatically.
   * Use false to force native, true or limits to force bounded batches.
   * The default limits are 48 MiB of scratch and 16 scenes per batch. */
  overview?: boolean | { scratchCap?: number; maxBatchScenes?: number };
  composite?: CompositeSpec;
  /** Target coordinate grid (`"mercator"` default, or `"pixel"` for PixelGrid2D). */
  targetGrid?: TargetGrid;
  /** Explicit target camera specification (alternative to `targetGrid` + `bounds`). */
  camera?: TargetCameraOptions;
  /** Defaults to the client's current mode. */
  mode?: RenderMode;
  /** Explicit worker message type (overrides `mode`). */
  type?: RenderType;
  sources?: string[];
  inputs?: SourceInput[];
  /**
   * Native multi-COG mosaic, painter order bottom first: each scene keeps its own grid and CRS
   * (e.g. adjacent UTM zones) and draws where it has valid data, so a scene's nodata reveals
   * the scenes beneath it. Implies `type: "nativeMosaic3857"` and native mode; replaces
   * `sources`/`inputs`. Supports scalar formulas and 3-band `rgb` (non-`first-valid` composites
   * require a scalar formula). The viewport sketch counts each location once, from the topmost
   * scene whose footprint covers it; `inspect()` reports the drawn scene's painter index as `scene`.
   */
  mosaic?: MosaicScene[];
  /** Compiled with `compileFormula(formula, env)`; compile errors are thrown synchronously. */
  formula?: string;
  env?: FormulaEnv;
  irBytes?: Uint8Array;
  /**
   * 3-band True-Color render. Either three channel formulas (red, green, blue), one
   * comma-separated string (`"r, g, b"`, see `splitChannelFormulas`), or `true` to split
   * `formula`. Each channel is compiled with `env` and stretched with `vmin`/`vmax`/`gamma`;
   * `ramp`, `paletteBytes` and `discrete` do not apply. Not supported for `xyzTile`/`run`.
   */
  rgb?: boolean | string | [string, string, string];
  /** Precompiled RGB channel IR (alternative to `rgb`). */
  rgbIrBytes?: [Uint8Array, Uint8Array, Uint8Array];
  bounds?: Bounds3857 | null;
  width?: number;
  height?: number;
  /** Default 33554432 (32 MiB). */
  arenaBytes?: number;
  /** Default 16. */
  bandRows?: number;
  /** Native mesh overlay. Default true. */
  mesh?: boolean;
  /** Native mode only; default "off". */
  slowMo?: SlowMo;
  forceReplay?: boolean;
  coldReload?: boolean;
  noStore?: boolean;
  gpuBytes?: number;
  /** Ratio of requested framebuffer pixels to logical viewport pixels. */
  dpr?: number;
  sourceRevision?: string | number;
  ifd?: number;
  x0?: number;
  y0?: number;
  z?: number;
  tx?: number;
  ty?: number;
  tmsFlip?: number;
  throttleMbps?: number;
  /** Worker frame-slice budget in ms for engine + GL work per event-loop turn (default 6). */
  sliceMs?: number;
  /** Upload backpressure watchdog in ms: releases the pace gate when frames stall (default 100). */
  paceWatchdogMs?: number;
  /**
   * Network deadlines in ms: `headerMs` until response headers (default 20000), `idleMs` per body
   * read (default 30000; time parked on the worker's own backpressure is not counted). `0` disables.
   */
  fetchTimeouts?: { headerMs?: number; idleMs?: number };
  /** `requestRender`/`scheduleRender`: post even when identical to the last submitted render. */
  force?: boolean;
}

/**
 * Outcome of a render submission.
 * - `submitted`: posted to the worker as `renderId`.
 * - `queued`: accepted before `ready`; posted on `ready` as `renderId`.
 * - `deduped`: identical (canonical worker request minus `viewportId`/`forceReplay`/`coldReload`)
 *   to the last submitted render `renderId`, still streaming or complete; nothing was posted.
 * - `skipped`: a `scheduleRender` factory returned null/undefined.
 * - `cancelled`: a pending `scheduleRender` was dropped by `cancelPendingRender`/`cancel`/`probe`.
 * - `disposed`: the client is disposed.
 * - `error`: building the request threw (formula/option error) or `init` had failed; see `error`.
 */
export type RenderStatus = "submitted" | "queued" | "deduped" | "skipped" | "cancelled" | "disposed" | "error";
export interface RenderResult {
  status: RenderStatus;
  /** The render now current (`client.renderId`) when the submission settled. */
  renderId: number;
  error?: unknown;
}

export interface ScheduleRenderOptions {
  /** Trailing-edge delay in ms. Default: the client's `debounceMs`. */
  delayMs?: number;
  /** Fire on the next animation frame instead of after `delayMs` (falls back to ~16 ms). */
  frame?: boolean;
  /** Bypass dedup; sticky for the whole coalesced batch. */
  force?: boolean;
}

export type DiskCacheMode = "auto" | "opfs" | "idb" | "off";

export interface RastergeistClientOptions {
  /**
   * Access scope from `createRequestContext()`. Closing it disposes the client: pending work
   * rejects with `RequestContextClosedError`, late worker replies are dropped and the worker tree
   * is retired. Protected requests skip the persistent L2 cache unless their route opts into a
   * `cachePartition`, even with `diskCache: "auto"`. Route hooks (`headers`, `credentials`,
   * `transformRequest`, `refresh`) apply to planner and decoder reads alike; callbacks run on this
   * thread through a MessagePort transferred at `init`, and protected routes skip speculative
   * prefetch unless they set `prefetch: true`.
   */
  requests?: RequestContext;
  /** Persistent L2 compressed-byte cache backend. Defaults to `"off"`. */
  diskCache?: DiskCacheMode;
  /** Maximum persistent L2 disk cache budget in bytes. Defaults to 256 MiB (`256 * 1024 * 1024`). */
  diskCacheBytes?: number;
  /** Predictive compressed-block prefetch. Defaults to off. */
  prefetch?: "auto" | "off";
  /**
   * Planner worker module URL. When omitted (and no `workerFactory` is given) the client spawns
   * `new Worker(new URL("./host/worker.js", import.meta.url), { type: "module" })`, which Vite,
   * Webpack 5 and Next.js/Turbopack bundle automatically. esbuild users copy the assets and pass
   * this (see README "Bundlers").
   */
  workerUrl?: string | URL;
  /** Custom worker construction (tests, bundlers). Receives `workerUrl`, or the unbundled
   * default `./host/worker.js` URL next to this module. */
  workerFactory?: (url: string | URL) => Worker;
  decodeWorkers?: "auto" | number;
  /** Decoder worker module URL. Default: a statically bundled `host/decode_worker.js`. */
  decodeWorkerUrl?: string | URL;
  /** Spawns decoder workers on the UI thread. Receives `decodeWorkerUrl`, or the unbundled
   * default `host/decode_worker.js` URL. */
  decodeWorkerFactory?: (url: string | URL) => Worker;
  /** jpegBitmap opts identity RGB JPEG camera views into display-only GPU decode
   * when the planner handles the JPEG and a local WebGL2 renderer is available. */
  decoders?: { jpegBitmap?: boolean; jpeg?: "auto" | "native" | "wasm"; deflate?: "wasm" | "native" };
  /** Enables `readPixels()`. Default false. */
  testHooks?: boolean;
  /**
   * Use the GPU virtual page pool for single views and mosaics (Manifest v4): one `TEXTURE_2D_ARRAY`
   * of fixed-size pages plus a page table, drawn with one instanced draw per visible scene. Takes
   * effect where the WebGL2 capability probe verifies it (`capabilities.pagedNative`);
   * other standalone views use screen patches. Default true.
   */
  pagedNative?: boolean | PagedNativeOptions;
  /** Evaluate eligible expressions over native band textures. Defaults to true after a successful WebGL2 probe. */
  gpuExpr?: boolean;
  /** Default `scheduleRender` delay. Default 80 ms. */
  debounceMs?: number;
  /** Deduplicate `requestRender`/`scheduleRender` submissions. Default true. */
  dedupe?: boolean;
}

/** Overrides of the page pool's shape, for tests and diagnostics. */
export interface PagedNativeOptions {
  /** Page side in texels: a power of two from 8 to 256. Default: 256, or 128 for small tiles or budgets. */
  pageSize?: number;
  /** Lower `MAX_ARRAY_TEXTURE_LAYERS` as the engine sees it (forces several pages per layer). */
  maxArrayTextureLayers?: number;
  /** Lower `MAX_TEXTURE_SIZE` as the engine sees it. */
  maxTextureSize?: number;
}

/** Opt-in `rg-wasm` Cargo features a client can request at `init()`. */
export type WasmFeature = "zonal-stats" | "contours" | "stencils" | "format-virtual-zarr" | "pixel-grid";
/** Shipped WASM profiles (scripts/wasm-profiles.json), smallest first. */
export type WasmProfile = "display" | "analysis" | "full";

export interface InitOptions {
  /**
   * WASM features to load. Requests are deduplicated and `init()` loads the first profile, in
   * `display` -> `analysis` -> `full` order, that provides all of them. An unknown name rejects
   * `init()` before the canvas is transferred. The module is verified against the profile's ABI
   * version and capability masks before `ready`; a mismatched binary fails `init()`.
   */
  features?: WasmFeature[];
  /** Alias for `features: ["zonal-stats", "contours", "stencils"]` (unioned with `features`). */
  analysis?: boolean;
  /** Persistent L2 compressed-byte cache backend. Overrides constructor `diskCache`. */
  diskCache?: DiskCacheMode;
  /** Maximum persistent L2 disk cache budget in bytes. Overrides constructor `diskCacheBytes`. */
  diskCacheBytes?: number;
  /** Allow up to 512 MiB of GPU residency on desktop for large mosaics. */
  largeDesktopMosaic?: boolean;
  /** Use the preserved native drawable for camera previews instead of the pan ring. */
  singleViewport?: boolean;
  testHooks?: boolean;
  pagedNative?: boolean | PagedNativeOptions;
  /** Evaluate eligible expressions over native band textures. Defaults to true after a successful WebGL2 probe. */
  gpuExpr?: boolean;
}

/** Cumulative compressed-tier telemetry for the current engine. */
export interface PrefetchStats {
  /** Hit-rate governor state. The client and connection policy also govern issuance. */
  state: "Probation" | "Active" | "Throttled" | "Disabled";
  issuedBytes: number; issuedBlocks: number; hitBytes: number; hitBlocks: number;
  missBytes: number; pendingBytes: number; promotedBlocks: number; promotedBytesSaved: number;
  supersededBlocks: number; preemptions: number; compressedBytes: number; compressedBudget: number;
  predictedHitRate: number; hitRate: number; brier: number;
  horizonMsByOrigin: Record<number, number>;
  forecast: {idle: boolean; vx: number; vy: number; vz: number; sigma: number};
}
export interface ProofCounters {
  prefetch: PrefetchStats;
  decodePool?: {
    M: number; M_p: number; M_d: number; K: number;
    peakPlanner: number; peakWorkers: number[];
    workers: Array<{ worker: number; startupMs: number; memBytes: number; held: number;
      caps: { imageDecoder: boolean; decompressionStream: boolean; copyToRGBA: boolean } }>;
  };
  wasmCpuMs: number;
  warpPx: number;
  warpCalls: number;
  visible: number;
  resident: number;
  /** Exact resident tiles and lower tiles fully covered by valid resident pixels. */
  residentCoveredTilesSkipped: number;
  /** Subset hidden beneath opaque resident tiles from higher priority scenes. */
  residentHiddenTiles: number;
  /** Partial rows Rust retained from the preceding render instead of streaming them again. */
  retainedRows: number;
  gpuBytes: number;
  verts: number;
  cells: number;
  error: number;
  strips: number;
  blockLen: number;
  firstBytes: number;
  drawMs: number;
  rows: number;
  /** Instanced tile draw calls of the last frame: one per drawn tile and pass, whatever the number of world copies. */
  draws: number;
  /** World copies those draws covered (instances). */
  instances: number;
  /** Paged scenes the last frame's data pass drew: one draw each, whatever their tiles and levels. */
  scenesDrawn: number;
  /**
   * Manifest v4 executor and page pool counters when the renderer runs with `pagedNative`
   * (`manifests`, `commands`, `divergences`, `maps`, `warmMaps`, `unmaps`, `evicts`,
   * `windowMoves`, `ptFlushBytes`, `stripSegments`, `segmentsSkipped`, `pool`, `pageTable`); null otherwise.
   */
  paged: Record<string, unknown> | null;
  /**
   * The residency ledger's side of the page pool when the client asked for `pagedNative`:
   * `gpuBytes` (everything Rust believes the context holds; equals `gpuBytes` when host and
   * ledger agree), `poolBytes`, `pageTableBytes`, `resident`, `mapped`, `complete`,
   * `truncated`, `streaming`, `overflows`. Null otherwise.
   */
  pagedLedger: Record<string, number> | null;
  /** GPU pan cache: frames served by shifting the cached view and shading only the exposed edge strips. */
  panBlits: number;
  /** Frames whose data pass shaded the whole view (cache misses, bypasses, no cache). */
  fullDraws: number;
  /** Fraction of presented view pixels, over every frame, that the data pass did not shade. */
  panSavedRatio: number;
  /** GPU bytes held by the pan cache ring (width × height × 4), included in `gpuBytes`. */
  panCacheBytes: number;
  /**
   * Times a change to what the cached view shows (style or palette, strip upload, commit,
   * clear, layer or scene change, draw-list change, eviction, remesh) made it stale.
   * Camera-side misses (zoom, resize, mesh toggle, quality step) are counted in `fullDraws`.
   */
  panInvalidations: number;
  /** Times the ring was released so resident tiles fit the GPU budget. */
  panBudgetEvictions: number;
  /** Pan frames snapped to whole pixels (shown up to half a pixel off until the settle frame). */
  panSubpixelSnaps: number;
  l2Hits?: number;
  l2BytesServed?: number;
  l2Misses?: number;
  l2Corruptions?: number;
  l2Backend?: "off" | "opfs" | "idb";
  /** Planner and per-decoder disk-cache state (writers, backend, fallback reason, drops). */
  l2Diagnostics?: { planner: DiskCacheDiagnostics; decoders: Array<DiskCacheDiagnostics & { worker: number }> };
  [key: string]: unknown;
}

export interface GpuProfile {
  tier: "mobile-low" | "mobile-mid" | "desktop";
  gpuBudgetBytes: number;
}
export interface Capabilities extends GpuProfile {
  zonalStats?: boolean;
  contours?: boolean;
  /** Spatial stencil formulas (`stencils` feature). */
  stencils?: boolean;
  pixelGrid?: boolean;
  /** Kerchunk v1 virtual Zarr sources (`format-virtual-zarr`: source capability bits 0 and 1). */
  kerchunk?: boolean;
  /** Icechunk repositories (`format-virtual-zarr`: source capability bits 0, 2 and 3). */
  icechunk?: boolean;
  tested: boolean;
  reason: string | null;
  maxTextureSize?: number;
  /** `MAX_ARRAY_TEXTURE_LAYERS`: bounds the layers of the page pool. */
  maxArrayTextureLayers?: number;
  max3dTextureSize?: number;
  df64Verified?: boolean;
  floatPrecision?: number;
  intRange?: number;
  /**
   * The GPU page pool (Manifest v4) passed its probe on this context; `pagedReason` says why
   * not. Probed only for a client that asked for `pagedNative`; false otherwise.
   */
  pagedNative?: boolean;
  /** Maximum resident scenes per fragment reduction on the probed context. */
  stackLimit?: number;
  /** The context passed the typed band texture and uniform-buffer expression probe. */
  gpuExpr?: boolean;
  pagedReason?: string | null;
}
export interface ReadyMessage extends GpuProfile {
  type: "ready";
  renderer: "webgl2" | "2d";
  capabilities: Capabilities;
  /** The verified WASM profile the worker loaded. */
  profile: WasmProfile;
  /** Opt-in features compiled into that profile, in canonical order. */
  features: WasmFeature[];
  generation: number;
}
export interface ProgressMessage {
  type: "progress";
  /** The render (`RenderResult.renderId`) this progress belongs to. */
  viewportId?: number;
  /** Worker-side first emit: precedes any draw and may be rows outside the viewport. */
  firstEmitMs: number | null;
  /** See `FirstPaintMessage.firstPaintMs`; null until that frame (always null when relayed). */
  firstPaintMs?: number | null;
  elapsedMs: number;
  arenaPeak: number;
  fragsEmitted: number;
  bytesIn: number;
  proof?: ProofCounters;
  [key: string]: unknown;
}
export interface DecodePathStats { nativeJpeg: number; zuneJpeg: number; nativeFallbacks: number; }
export interface RunStats {
  decodePaths: DecodePathStats;
  bytesMeta: number;
  totalPlannedBytes: number;
  firstEmitBlockBytes: number;
  /** Exact resident tiles and lower tiles fully covered by valid resident pixels. */
  residentCoveredTilesSkipped: number;
  /** Subset hidden beneath opaque resident tiles from higher priority scenes. */
  residentHiddenTiles: number;
  resolvedIfd: number;
  httpBlockFetches: number;
  blocksFetched: number;
  keyFirstValueBlocksSkipped: number;
  keyFirstBytesSaved: number;
  bytesBlocks: number;
  unitsEmitted: number;
  peakArenaBytes: number;
  l2Hits?: number;
  l2BytesServed?: number;
  l2Misses?: number;
  l2Corruptions?: number;
  l2Backend?: "off" | "opfs" | "idb";
  /** Planner and per-decoder disk-cache state (writers, backend, fallback reason, drops). */
  l2Diagnostics?: { planner: DiskCacheDiagnostics; decoders: Array<DiskCacheDiagnostics & { worker: number }> };
}
/** Viewport DDSketch summary for a native render (fixed-bin counts in `bins`). */
export interface ViewportSketch {
  /** Present for sampled sketches. Counts and moments refer to covered grid points. */
  sampleWidth?: number;
  sampleHeight?: number;
  /** Finite visible pixels and masked, nodata or non-finite visible pixels. */
  valid: number;
  invalid: number;
  /** Exact extrema and moments. NaN when `valid` is 0. */
  min: number;
  max: number;
  mean: number;
  stddev: number;
  /** DDSketch percentiles (at most 0.39% relative error), or linear quantiles of the sampled grid. */
  p2: number;
  p50: number;
  p98: number;
  /** 64 counts re-binned over the current `[vmin, vmax]` stretch. */
  bins: number[];
}
/**
 * Sent at most once per worker-drawn render, possibly after its `done`; never for a render that
 * was cancelled, superseded or failed before that frame.
 */
export interface FirstPaintMessage {
  type: "firstPaint";
  viewportId?: number;
  /**
   * Milliseconds from the render's start to the first presented frame that holds its pixels
   * inside the viewport: a native strip whose rows meet the camera, or a composite or screen
   * patch that overlaps it. Pixels uploaded while the camera looked elsewhere count on the frame
   * that shows them.
   */
  firstPaintMs: number;
  firstEmitMs: number | null;
  [key: string]: unknown;
}
export interface DoneMessage {
  type: "done";
  /** `RastergeistClient.renderId` of the render this completes. */
  viewportId?: number;
  /** Native renders only; null for patches or before WASM produced a sketch. */
  sketch?: ViewportSketch | null;
  /** 64 CSS colours sampled from the active ramp, one per sketch bin. */
  rampColors?: string[];
  stats: RunStats;
  /** Worker-side first emit: precedes any draw and may be rows outside the viewport. */
  firstEmitMs: number | null;
  /**
   * See `FirstPaintMessage.firstPaintMs`. Null when the render completed before that frame
   * (`firstPaint` follows), when no newly uploaded row was visible, or when relayed.
   */
  firstPaintMs?: number | null;
  elapsedMs: number;
  httpGets: number;
  /** Distinct source URLs this render issued GETs for. */
  fetchedUrls?: string[];
  stripBytes?: number;
  proof?: ProofCounters;
  [key: string]: unknown;
}
export interface FallbackMessage { type: "fallback"; reason: string; scope?: "query" | "device"; viewportId?: number; }
/** Worker-reported errors, or `{ type: "error", message, error }` for Worker `onerror`. */
export interface ErrorMessage { type: "error"; message: string; error?: unknown; }
/**
 * A display frame failed to draw. Non-fatal: streaming continues, upload
 * backpressure is released and the next frame retries.
 */
export interface RenderErrorMessage { type: "renderError"; message: string; generation: number; }
export interface TileLabel { key: string; x: number; y: number; rows: number; h: number; [key: string]: unknown; }
export interface ManifestLabelsMessage { type: "manifestLabels"; labels: TileLabel[]; bounds?: Bounds3857; }
export interface StyledMessage {
  type: "nativeStyled";
  /** The worker's native query carries the style; `styled` never fires for a refused one. */
  applied?: boolean;
  qid?: number;
  rows: number;
  uploads: number;
  gets: number;
  viewportId?: number;
  /** The completed sketch re-binned over the new stretch, without SIMD rows or GETs. */
  bins?: number[] | null;
  rampColors?: string[];
  styleMs?: number;
}
/** Latest render's sketch, emitted on completion and again after each restyle re-bin. */
export interface SketchEvent {
  viewportId: number;
  reason: "done" | "styled";
  sketch: ViewportSketch;
  rampColors: string[];
}
export interface ViewMessage {
  type: "nativeView";
  /** The render (`RenderResult.renderId`) whose geometry was installed. */
  viewportId?: number;
  rowStreaming: boolean;
  proof?: ProofCounters;
}
export interface CancelledMessage {
  type: "cancelled";
  /** True when it answers `cancel({ clear: true })`: the display shows only the background. */
  cleared?: boolean;
}
export interface CancelOptions {
  /**
   * Also blank the display until the next render: the worker draws only the background and
   * posts empty `labels`, but keeps resident tiles so re-rendering the same area stays warm.
   */
  clear?: boolean;
}
export interface PixelsMessage {
  type: "pixels";
  glError: number;
  pixels: Uint8Array;
  width: number;
  height: number;
  bounds: Bounds3857 | null;
  counters: ProofCounters;
  totals: Record<string, number>;
  tiles: { key: string; rows: number }[];
}

export interface RastergeistEventMap {
  ready: [ReadyMessage];
  restored: [Omit<ReadyMessage, "type"> & { type: "restored" }];
  quality: [{ type: "quality"; maxTaps: number; effectiveDpr: number; dprScale: number; frameMs: number; gpuBudgetBytes: number }];
  context: [{ type: "context"; state: "lost" | "restoring" | "active" | "failed"; generation: number; reason?: string }];
  progress: [ProgressMessage];
  firstPaint: [FirstPaintMessage];
  done: [DoneMessage];
  analysisResult: [{ type: "analysisResult"; seq: number; result: ZonalStats | ContourCollection | IsobandCollection | ClassCollection | Uint8Array; bytesFetched: number; httpGets: number }];
  /** The client's `mode` is already `"patches"` when this fires. */
  fallback: [FallbackMessage];
  error: [ErrorMessage];
  /** A read failed: redacted and typed. Stale renders' reports are dropped. */
  requestError: [RequestError];
  renderError: [RenderErrorMessage];
  /** Payload is the label array itself; the raw worker message is the second argument. */
  labels: [TileLabel[], ManifestLabelsMessage];
  /** A same-viewport replay started. Completion is reported by done. */
  replayStarted: [{ type: "replayStarted"; viewportId: number }];
  styled: [StyledMessage];
  view: [ViewMessage];
  cancelled: [CancelledMessage];
  sketch: [SketchEvent];
  statsError: [{ type: "statsError"; message: string; viewportId?: number; qid?: number }];
  /** Header-pack install failed in the worker. */
  packError: [{ type: "packError"; message: string }];
  packInstalled: [{ type: "packInstalled"; entries: ("Installed" | "Partial" | "Rejected")[] }];
  provisionalStretch: [{ type: "provisionalStretch"; qid: number; viewportId?: number; p02: number; p98: number; approx: "block-footprint" }];
}
export type RastergeistEvent = keyof RastergeistEventMap;

/** Engine readout from the warm block cache (`rg_inspect_3857`). */
export interface ExactReadout {
  /** Canonical scene index for a mosaic selection with an identifiable source. */
  scene?: number;
  kind: "scalar" | "rgb";
  /** Scalar: finite & valid. RGB: all three channels valid (the drawn texel is opaque). */
  valid: boolean;
  /** Scalar output decoded from the rendered R32UI word; NaN when invalid and for RGB. */
  value: number;
  /** Primary input's pixel column/row in `ifd`. */
  srcX: number;
  srcY: number;
  /** Primary IFD used for readout. Composite selections use the level resolved by the plan. */
  ifd: number;
  /** Primary input's raw sample (nodata sentinel on nodata pixels; NaN for sparse blocks). */
  raw: number;
  /** RGB only: channel expression outputs before the stretch (NaN per invalid channel). */
  rgb: [number, number, number] | null;
  /** RGB only: displayed RGBA8 texel after stretch + gamma (`[0,0,0,0]` when invalid). */
  rgba: [number, number, number, number] | null;
}
/** The resident texel under the cursor in a native view. */
export interface GpuReadout {
  rgb?: [number, number, number];
  rgba?: [number, number, number, number];
  value: number;
  valid: boolean;
  ifd: number;
  tx: number;
  ty: number;
  col: number;
  row: number;
  /** Mosaic renders: painter index if the drawn scene belongs to the active stack. */
  scene?: number;
  /** True for a provisional tile retained from a previous view. */
  fallback?: boolean;
  /** Stable scene binding of a provisional tile. */
  sceneKey?: string;
}
export interface InspectResult {
  x: number;
  y: number;
  /** "gpu": the drawn native texel (scalar layers); "engine": `rg_inspect_3857` (patches mode, RGB, or no drawn tile). */
  source: "gpu" | "engine";
  kind: "scalar" | "rgb";
  valid: boolean;
  /** Scalar value (NaN for nodata and for RGB). */
  value: number;
  rgb: [number, number, number] | null;
  rgba: [number, number, number, number] | null;
  ifd: number;
  srcX: number | null;
  srcY: number | null;
  raw: number | null;
  tile: { tx: number; ty: number; col: number; row: number } | null;
  /** Canonical index of the answering mosaic scene, or null for reductions without a single winner. */
  scene: number | null;
  gpu: GpuReadout | null;
  exact: ExactReadout | null;
}
export interface ProbeOptions {
  /** Default 20000; `0` disables. A timeout cancels this probe only, never a newer render. */
  timeoutMs?: number;
  /** Base for relative URLs. */
  base?: string | URL;
  sourceRevision?: string | number;
}
export interface SourceFootprint {
  /** EPSG:3857 [minX, minY, maxX, maxY]; x may extend past ±20037508 across the antimeridian. */
  bounds: Bounds3857;
  /** Full-resolution (IFD 0) size in pixels. */
  width: number;
  height: number;
}
export interface ProbeResult {
  sources: string[];
  /** Per source; `null` without a usable CRS / geotransform. */
  footprints: (SourceFootprint | null)[];
  /** Footprint of the first (primary) source, or `null`. */
  bounds: Bounds3857 | null;
  /** Header bytes fetched (0 when cached). */
  bytesMeta: number;
  httpGets: number;
}

/** `probe()` rejection when a newer render, probe or `cancel()` replaced it. */
export interface SupersededError extends Error { superseded: true; }
export interface InspectOptions {
  /** Default 5000; `0` disables. */
  timeoutMs?: number;
}

export declare class RastergeistClient {
  installHeaderPack(bytes: Uint8Array, trust?: "verified" | "unverified"): boolean;
  attachBlockStats(source: string | number, bytes: Uint8Array, revision?: unknown): boolean;

  constructor(options?: RastergeistClientOptions);
  /** The bound access scope, or null. */
  readonly requests: RequestContext | null;
  readonly ready: boolean;
  readonly disposed: boolean;
  /**
   * True once `init()` has failed (terminal): queued renders are dropped, `requestRender` and
   * `scheduleRender` report status "error", and `init`/`inspect`/`probe` reject with the cause.
   */
  readonly failed: boolean;
  readonly mode: RenderMode;
  readonly renderer: "webgl2" | "2d" | null;
  /** True when the last render used the 3-band True-Color (RGB) path. */
  readonly rgb: boolean;
  /** Last options passed to `render` (without forceReplay/coldReload), with style merged in. */
  lastRenderOpts: RenderOptions | null;
  lastStyle: NormalizedStyle;
  /** Incremented by each `render`; sent to the worker as `viewportId`. */
  readonly renderId: number;
  /** Latest completed native viewport sketch (null until one completes, reset by `render`). */
  readonly sketch: ViewportSketch | null;
  /** Latest worker WebGL context state, or null before the worker reported one. */
  readonly contextState: "active" | "lost" | "restoring" | "failed" | null;
  /** True while a `scheduleRender` is waiting to fire. */
  readonly renderPending: boolean;

  /** Transfers control of `canvas` to the worker; resolves on the worker's `ready`. */
  init(canvas: HTMLCanvasElement | OffscreenCanvas, opts?: InitOptions): Promise<{ renderer: "webgl2" | "2d" }>;
  on<E extends RastergeistEvent>(event: E, handler: (...args: RastergeistEventMap[E]) => void): () => void;
  off<E extends RastergeistEvent>(event: E, handler: (...args: RastergeistEventMap[E]) => void): void;

  /** Cancel pending sampled analytics and forget the current sampled sketch. */
  cancelViewportStats(): void;
  /** Reproject resident content. With automatic prefetch, movement can fetch compressed source blocks. */
  setCamera(bounds: Bounds3857, width: number, height: number, opts?: {
    reverseWheel?: boolean; dpr?: number; motion?: "drag" | "notch" | "continuous" | "program" | "unknown";
    intent?: {bounds: Bounds3857; etaMs: number};
  }): boolean;
  /** Change the network opt-in. Returns true when the policy message was posted to the worker. */
  setPrefetch(mode: "auto" | "off"): boolean;
  /**
   * Submit a render unconditionally (no dedup). Returns true when posted, false when disposed or
   * queued until ready. Throws synchronously on formula compile errors or invalid options.
   * Supersedes a pending `scheduleRender`, whose promise resolves with this render's result.
   */
  render(opts: RenderOptions): boolean;
  /**
   * Deduplicating `render`: skips (status "deduped") when the canonical request (scenes/sources,
   * formula IR, bounds, size, style and render options) equals the last submitted render, unless
   * `force`/`forceReplay`/`coldReload`. Throws synchronously like `render`.
   */
  requestRender(opts: RenderOptions): RenderResult;
  /**
   * Trailing-edge, latest-wins coalesced + deduplicated render. Calls while one is pending
   * restart its wait, replace its options and share one promise, which resolves (never rejects)
   * with the eventual result. A factory (returning options, or null to skip) runs at fire time.
   */
  scheduleRender(
    optsOrFactory: RenderOptions | (() => RenderOptions | null | undefined),
    delayOrOptions?: number | ScheduleRenderOptions,
  ): Promise<RenderResult>;
  /** Runs any pending scheduled render now; returns false if none was pending. */
  flushPendingRender(): boolean;
  /** Drops a pending scheduled render; its promise resolves `{ status: "cancelled" }`. */
  cancelPendingRender(): void;
  /** Forget the dedup key so the next identical `requestRender`/`scheduleRender` posts. */
  invalidateRender(): void;
  /**
   * Live restyle: zero-GET GPU update in native mode, re-render in patches mode, and a
   * re-render when an RGB render's `vmin`/`vmax`/`gamma` change. Returns the merged style.
   */
  setStyle(style: StyleOptions): NormalizedStyle | null;
  /** `setStyle` to the latest sketch's P2–P98. Null if there is no non-empty sketch. */
  autoStretch(): NormalizedStyle | null;
  /**
   * Toggle the tile-mesh overlay live (no re-render). Updates `lastRenderOpts.mesh` and the dedup
   * key in place, so re-requesting the same view with the same `mesh` stays "deduped".
   */
  setMeshOverlay(enabled: boolean): boolean;
  /** Releases one network chunk in Slow-Mo `"step"` mode. */
  step(): boolean;
  /** Re-submits the last render cold (fresh arena, GPU tiles and HTTP cache). */
  clearCache(opts?: RenderOptions): boolean;
  /** Clear the persistent L2 disk cache (OPFS/IDB) and await confirmation from the worker. */
  clearDiskCache(): Promise<void>;
  /**
   * Aborts the worker's active query; drops a pending/queued render and the dedup key. With
   * `{ clear: true }` the display is also blanked (see `CancelOptions`). Returns true when posted.
   */
  cancel(opts?: CancelOptions): boolean;
  /** Requires `testHooks`. */
  readPixels(): Promise<PixelsMessage>;
  readonly supportsContours: boolean;
  contours(options: ContourOptions & {output: "mvt"}): Promise<Uint8Array>;
  contours(options: ContourOptions & {output?: "geojson"}): Promise<ContourCollection>;
  contours(options: ContourOptions): Promise<ContourCollection | Uint8Array>;
  isobands(options: IsobandOptions & {output: "mvt"}): Promise<Uint8Array>;
  isobands(options: IsobandOptions & {output?: "geojson"}): Promise<IsobandCollection>;
  isobands(options: IsobandOptions): Promise<IsobandCollection | Uint8Array>;
  polygonize(options: PolygonizeOptions & {output: "mvt"}): Promise<Uint8Array>;
  polygonize(options: PolygonizeOptions & {output?: "geojson"}): Promise<ClassCollection>;
  polygonize(options: PolygonizeOptions): Promise<ClassCollection | Uint8Array>;
  readonly supportsZonalStats: boolean;
  /** True when the loaded WASM module includes the spatial `stencils` feature. */
  readonly supportsStencils: boolean;
  readonly supportsPixelGrid: boolean;
  /** True when the loaded WASM module reads Kerchunk v1 virtual Zarr sources. */
  readonly supportsKerchunk: boolean;
  /** True when the loaded WASM module reads Icechunk repositories. */
  readonly supportsIcechunk: boolean;
  /** The verified WASM profile loaded by `init()`; null before `ready`. */
  readonly profile: WasmProfile | null;
  /** Opt-in features compiled into the loaded module; empty before `ready`. */
  readonly features: readonly WasmFeature[];
  zonalStats(options: ZonalOptions): Promise<ZonalStats>;
  /** Read one sample per acquisition. RGB uses the first channel before styling. A fetching drill supersedes the active render on a cache miss. */
  inspectSeries(x: number, y: number, opts?: InspectSeriesOptions): Promise<SeriesResult>;
  /**
   * Value at an EPSG:3857 point from already-resident data (never fetches or renders).
   * Resolves `null` where nothing is loaded or before `ready`. Rejects on a worker error, a failed
   * `init`, `dispose` or a timeout.
   */
  inspect(x: number, y: number, opts?: InspectOptions): Promise<InspectResult | null>;
  /**
   * Value at a canonical PixelGrid2D source pixel-edge coordinate `(u, v)` from already-resident
   * data (never fetches or renders). Requires a WASM build with the `pixel-grid` feature.
   */
  inspectPixelPoint(u: number, v: number, opts?: InspectOptions): Promise<InspectResult | null>;
  /**
   * Header-only probe of `urls` (one per band): resolves EPSG:3857 footprints without fetching
   * pixel blocks. Supersedes the active render. Rejects on HTTP/CORS/Range/TIFF errors or timeout,
   * and with a `SupersededError` when replaced.
   */
  probe(urls: string | string[], opts?: ProbeOptions): Promise<ProbeResult>;
  /** Idempotent: terminates the worker, rejects pending promises, drops listeners. */
  dispose(): void;
}

/*
 * Engine ABI notes (worker <-> WASM; see `host/abi.js`)
 *
 * The worker talks to the engine through two control-plane exports, `rg_command` (one binary
 * `Cmd` in, binary events out) and `rg_poll` (one tagged `PollRecord` out), plus a handful of
 * direct data-plane exports (`rg_alloc`/`rg_free`, `rg_ingest_bytes`, `rg_release_frag`,
 * `rg_fragment_ptr`/`rg_fragment_len`, `rg_view_ptr`/`rg_view_len`). Source ids and origin ids
 * are assigned by the engine (`ResolveSource` / `ResolveOrigin`); hosts keep no registry.
 *
 * Decoded strips from decode workers are written in place: `rg_remote_reserve` validates the
 * strip and returns the address of its destination rows, the host copies the transferred slab
 * there through a freshly read `memory.buffer`, and `rg_remote_commit` revalidates and publishes
 * the rows. No other export may be called between the two.
 *
 * Fragment ownership (`unreleased_frags`): every `emit` / `strip` poll record hands the host
 * one pooled buffer named by its `token`. The bytes stay readable until the host calls
 * `rg_release_frag(token)`, which must happen exactly once per record, including after upload
 * errors and for records of already superseded queries. An unreleased fragment stays pinned
 * (and counts against the arena) until the engine is freed. The `view` (manifest) buffer is
 * replaced by the next `view` record and needs no release.
 */
