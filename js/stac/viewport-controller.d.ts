// Type declarations for `viewport-controller.js`: the DOM-free viewport state machine behind
// `js/demo/stac-mosaic.html`, plus small UI helpers for STAC-driven mosaics.

import type {
  BuildVisibleMosaicOptions,
  BuiltMosaic,
  BuiltVisibleMosaic,
  CoverageQuery,
  EnsureCoverageOptions,
  MosaicAssetSpec,
  StacMosaicFilter,
} from "./mosaic.js";

/** EPSG:3857 `[minX, minY, maxX, maxY]`. */
export type Bounds3857 = [number, number, number, number];

/** A display stretch: other fields (e.g. `rampKind`, `resample`) pass through untouched. */
export interface StretchStyle {
  vmin: number;
  vmax: number;
  [key: string]: unknown;
}

/** True when `style.vmin`/`style.vmax` are finite and `vmin < vmax`. */
export declare function isValidStyle(style: Partial<StretchStyle> | null | undefined): style is StretchStyle;

export interface StyleResolution<S extends Partial<StretchStyle>> {
  /**
   * `raw` when valid; otherwise `raw` with the last valid `vmin`/`vmax` (other fields such as the
   * ramp stay live), or null if no valid style was ever seen.
   */
  style: (S & StretchStyle) | null;
  /** Whether `raw` itself was valid. */
  valid: boolean;
}

export interface StyleKeeper {
  /** Resolve the raw input style; a valid one becomes the new "last valid" style. */
  resolve<S extends Partial<StretchStyle>>(raw: S): StyleResolution<S>;
  /** The last valid style (a copy of what was resolved), or null. */
  readonly last: StretchStyle | null;
}

/**
 * Remembers the last valid style so transiently empty/invalid `vmin`/`vmax` inputs (mid-typing)
 * keep rendering with the previous stretch instead of failing. `initial` seeds it when valid.
 */
export declare function createStyleKeeper(initial?: Partial<StretchStyle> | null): StyleKeeper;

export interface FrameBatcher {
  /** Ask for one run of `fn` on the next frame; extra requests before it runs are no-ops. */
  request(): void;
  /** True while a run is scheduled. */
  readonly queued: boolean;
}

/**
 * Runs `fn` at most once per animation frame no matter how often `request()` is called
 * (pointer/wheel bursts). `schedule` defaults to `requestAnimationFrame` (or a 16 ms timer).
 */
export declare function createFrameBatcher(
  fn: () => void,
  schedule?: (callback: () => void) => unknown,
): FrameBatcher;

/** A label box in CSS pixels; `(x, y)` is its top-left corner. Extra fields pass through. */
export interface LabelBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface DeclutterOptions {
  /** View width in CSS px; boxes entirely outside the view are skipped (default: Infinity). */
  width?: number;
  /** View height in CSS px (default: Infinity). */
  height?: number;
  /** Extra spacing in px required between kept boxes (default: 2). */
  pad?: number;
  /** Maximum boxes kept (default: 64). */
  maxLabels?: number;
}

export interface DeclutterResult<B extends LabelBox> {
  /** Boxes to draw, in input (priority) order. */
  kept: B[];
  /** On-screen boxes left out because they overlapped a kept box or exceeded `maxLabels`. */
  hidden: number;
}

/**
 * Greedy label decluttering for map overlays. Keeps boxes in the given (priority) order,
 * skipping any entirely outside the `width`×`height` view or overlapping an already kept box
 * (grown by `pad` px), and keeps at most `maxLabels`.
 */
export declare function declutterLabels<B extends LabelBox>(
  boxes: readonly B[],
  options?: DeclutterOptions,
): DeclutterResult<B>;

/** The catalog surface the controller uses; `LazyStacCatalog` implements it. */
export interface ViewportCatalog<M extends BuiltMosaic = BuiltMosaic> {
  /** The catalog's own `datetime`. A filter's `dateRange` narrows it and never widens it. */
  readonly baseDatetime?: string;
  rerank?(): void;
  isCovered(bounds: Bounds3857, query?: CoverageQuery): boolean;
  /** Whether a search just made for `searched` also answers `live`, which differs only in `dateRange`. */
  rangeHolds?(bounds: Bounds3857, searched: CoverageQuery, live: CoverageQuery): boolean;
  ensureCoverage(bounds: Bounds3857, opts?: EnsureCoverageOptions): Promise<{ fetched: boolean; partial?: boolean }>;
  readHeaderPacks?(bounds: Bounds3857, opts: CoverageQuery, signal: AbortSignal): Promise<void>;
  buildVisibleMosaic(bounds: Bounds3857, opts?: BuildVisibleMosaicOptions): M;
}

export interface ViewportRenderInfo {
  /**
   * `"preview"`: cached scenes rendered while a STAC search for the viewport runs.
   * `"final"`: the viewport's settled mosaic (cache-only, or after the search).
   */
  phase: "preview" | "final";
  /** The refresh that produced this render (see `StacViewportController.seq`). */
  seq: number;
  /**
   * True for the render that follows a settled STAC search. A UI should update its status from
   * it even when the client deduplicates the render (the search found nothing new).
   */
  searched: boolean;
  /** Present (true) when a gap-fill follow-up failed after one or more successful pages. */
  partial?: boolean;
}

/** Search lifecycle of the latest refresh; superseded refreshes report nothing. */
export type DiscoveryEvent =
  | {
      state: "searching";
      seq: number;
      /** Cached scenes previewed for the viewport (0: nothing was rendered for it yet). */
      cached: number;
    }
  | {
      state: "settled";
      seq: number;
      /** True when the search wait was explicitly abandoned via `abort()`. */
      aborted?: boolean;
      /** Present when the search failed, timed out (`TimeoutError`) or was aborted. */
      error?: unknown;
      /** True when a gap-fill follow-up failed and the viewport is only partly covered. */
      partial?: boolean;
      /** False when the viewport or filter changed during the search and the live one is not covered. */
      covered?: boolean;
    };

export interface StacViewportControllerOptions<M extends BuiltMosaic = BuiltVisibleMosaic> {
  /** e.g. a `LazyStacCatalog`. */
  catalog: ViewportCatalog<M>;
  /** Current EPSG:3857 viewport (read again after every `await`). */
  getBounds: () => Bounds3857;
  /** Current mosaic filter (read at build time, so mid-search edits are honoured). */
  getFilter: () => StacMosaicFilter;
  /** Changing expression resets scene priority on the next build. */
  getFormula?: () => string;
  /** Preserve the relative priority of visible scenes on pan (default true). */
  sticky?: boolean | (() => boolean);
  /** A caller-defined ranking revision. A change clears sticky priority. */
  rankKey?: BuildVisibleMosaicOptions["rankKey"];
  getRankKey?: () => BuildVisibleMosaicOptions["rankKey"];
  /** Submit a built mosaic, e.g. through `RastergeistClient.requestRender`. */
  render: (mosaic: M, info: ViewportRenderInfo) => void;
  /** Whether uncovered viewports query STAC automatically (default: always). */
  autoFetch?: () => boolean;
  /** Disabled exactly while at least one search is in flight. */
  queryButton?: { disabled: boolean } | null;
  /** Human-readable progress and error text. */
  setStatus?: (text: string) => void;
  /** Search lifecycle of the latest refresh (e.g. to mark a scene list stale). */
  onDiscovery?: (event: DiscoveryEvent) => void;
  /** Asset keys or `{ asset, band?, name? }` specs bound as formula inputs (default: `["red", "nir"]`). */
  assets?: readonly MosaicAssetSpec[];
  /** Dynamic asset specs (read at build time, overriding `assets` when provided). */
  getAssets?: () => readonly MosaicAssetSpec[];
  /**
   * Minimum cloud cap pushed to STAC (default: 50). A loose floor lets fixed scene counts
   * use the cache across slider changes.
   */
  stacCloudFloor?: number;
  /** Override the first-page floor for fillViewport. Defaults to stacCloudFloor.
   * Set to zero to query only scenes within the current cloud cap. */
  fillCloudFloor?: number;
  /** Maximum targeted follow-ups per discovery when the filter enables fillViewport. */
  fillGapRequests?: number;
}

export interface ViewportBuildOptions {
  /** Override sticky ordering for both the preview and the settled build. */
  sticky?: boolean;
  rankKey?: BuildVisibleMosaicOptions["rankKey"];
}

export interface RefreshOptions extends ViewportBuildOptions {
  /** Query STAC even if the viewport is covered (e.g. a "Query" button). */
  forceStac?: boolean;
  /** Allow an automatic search for an uncovered viewport (default: true). */
  allowAutoFetch?: boolean;
}

export interface RefreshResult {
  /** Whether a STAC request was made (or joined) and settled successfully. */
  fetched: boolean;
  /** A newer refresh started before this one settled; it rendered nothing after its `await`. */
  superseded?: boolean;
  /** The viewport or filter changed during the search and the live one is not covered. */
  drifted?: boolean;
  /** A gap-fill follow-up failed. The result retains earlier successful pages. */
  partial?: boolean;
  /** Search failure (also reported through `setStatus` when this refresh was the latest). */
  error?: unknown;
}

/**
 * Viewport state machine for STAC-driven mosaics. DOM-free: the catalog, readers, render
 * callback, status sink and query button are injected.
 *
 * - Preview first: cached scenes render before any `/search` is awaited, then again once it
 *   settles (client dedup makes the second render free when nothing changed).
 * - Latest wins: only the newest refresh renders or reports after its `await`, and it re-reads
 *   the viewport and filter then.
 * - The query button is disabled exactly while a search is in flight (a counter).
 * - Coverage checks and searches use the same `stacQuery()` parameters.
 */
export declare class StacViewportController<M extends BuiltMosaic = BuiltVisibleMosaic> {
  constructor(deps: StacViewportControllerOptions<M>);
  readonly catalog: ViewportCatalog<M>;
  sticky: boolean | (() => boolean);
  rankKey?: BuildVisibleMosaicOptions["rankKey"];
  /** Reapply the current sort. Covered cells require no discovery. */
  rerank(): Promise<RefreshResult>;
  readonly stacCloudFloor: number;
  readonly fillCloudFloor: number;
  readonly fillGapRequests: number | undefined;
  /** Number of STAC searches this controller is waiting on. */
  readonly fetching: number;
  /** Failed accelerator reads across refreshes, excluding cancelled requests. */
  readonly packReadFailures: number;
  /** Sequence number of the latest refresh. */
  readonly seq: number;
  /** True while the latest refresh is waiting on a STAC search. */
  readonly searching: boolean;
  /** With fillViewport and a finite cloud cap, apply fillCloudFloor to the first page and
   * use the filter cap for follow-ups. Otherwise apply stacCloudFloor. The filter's `dateRange`
   * becomes `datetime`, widened to whole hours (minutes under a day) so a rolling range keeps its coverage. */
  stacQuery(): CoverageQuery;
  /** Mosaic of cached scenes for `bounds` (default: current viewport) with the current filter. */
  build(bounds?: Bounds3857, opts?: ViewportBuildOptions): M;
  /** @deprecated Pass { sticky } as the second argument. */
  build(bounds: Bounds3857 | undefined, sticky: boolean): M;
  /** Non-committing mosaic of cached scenes for `bounds` (default: current viewport) without advancing the sticky stack. */
  preview(bounds?: Bounds3857, opts?: ViewportBuildOptions): M;
  /**
   * Preview cached scenes now, query STAC if the viewport needs it, then render the final
   * mosaic if this is still the latest refresh. Resolves (never rejects).
   */
  refresh(opts?: RefreshOptions): Promise<RefreshResult>;
  /** Abandon the current refresh's search wait (the search itself follows catalog semantics). */
  abort(): void;
}
