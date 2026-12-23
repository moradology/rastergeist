// Viewport state machine for STAC-driven mosaics (used by `js/demo/stac-mosaic.html`).
// Zero dependencies and no DOM access: the catalog, bounds/filter readers, render callback,
// status sink and query button are injected, so the ordering rules below are unit-testable.
//
// Invariants:
// * Preview first: every refresh renders the scenes already cached for the viewport before
//   awaiting any STAC `/search`, then renders again once the search settles (the client's
//   request dedup makes that second submission free when nothing changed). A viewport with no
//   cached scenes that is about to be searched is not rendered empty while the search runs.
// * Latest wins: only the newest refresh may render or report after its `await`; it reads the
//   viewport and the filter controls after the `await`, so edits made while a search was in
//   flight are never reverted. A newer refresh abandons the previous refresh's wait (via its
//   `AbortSignal`) only after joining any shared in-flight search, so a search still needed by
//   the newer refresh survives (see `LazyStacCatalog` abort semantics).
// * Query button: disabled exactly while at least one search is in flight (a counter, not a
//   per-refresh flag), so no settle order can leave it stuck disabled.
// * Honest coverage: `isCovered`/`ensureCoverage` get the same search parameters
//   (`stacQuery()`), so a viewport searched with a stricter filter is never treated as covered.
// * Discovery is always reported: `onDiscovery` fires "searching" when the latest refresh starts
//   a search and "settled" (with `error` on failure, `aborted: true` on `abort()`) when it ends
//   or is replaced by a cache-only refresh, and the post-search render is flagged `searched: true`,
//   so a UI can update even when that render is deduplicated.

import { dateRangeDatetime } from "./mosaic.js";

/** True when `style.vmin`/`style.vmax` are finite and ordered. */
export function isValidStyle(style) {
  return Boolean(style) && Number.isFinite(style.vmin) && Number.isFinite(style.vmax) && style.vmin < style.vmax;
}

/**
 * Remembers the last valid style so transiently empty/invalid `vmin`/`vmax` inputs (mid-typing)
 * keep rendering with the previous stretch instead of failing.
 */
export function createStyleKeeper(initial = null) {
  let last = isValidStyle(initial) ? { ...initial } : null;
  return {
    /**
     * `{ style, valid }`: `style` is `raw` when valid; otherwise `raw` with the last valid
     * `vmin`/`vmax` (other fields such as the ramp stay live), or null if there never was one.
     */
    resolve(raw) {
      if (isValidStyle(raw)) {
        last = { ...raw };
        return { style: last, valid: true };
      }
      return { style: last ? { ...raw, vmin: last.vmin, vmax: last.vmax } : null, valid: false };
    },
    get last() { return last; },
  };
}

/**
 * Runs `fn` at most once per animation frame no matter how often `request()` is called
 * (pointer/wheel bursts). `schedule` defaults to `requestAnimationFrame` (or a 16 ms timer).
 */
export function createFrameBatcher(fn, schedule = defaultSchedule) {
  let queued = false;
  return {
    request() {
      if (queued) return;
      queued = true;
      schedule(() => {
        queued = false;
        fn();
      });
    },
    get queued() { return queued; },
  };
}

/**
 * Greedy label decluttering for map overlays. Keeps boxes in the given (priority) order,
 * skipping any entirely outside the `width`×`height` view or overlapping an already kept box
 * (grown by `pad` px), and keeps at most `maxLabels`. Boxes are `{ x, y, w, h }` (top-left
 * corner, CSS px); extra fields pass through. `hidden` counts on-screen boxes left out.
 */
export function declutterLabels(boxes, { width = Infinity, height = Infinity, pad = 2, maxLabels = 64 } = {}) {
  const kept = [];
  let onScreen = 0;
  for (const b of boxes) {
    if (!(b.x + b.w >= 0 && b.y + b.h >= 0 && b.x <= width && b.y <= height)) continue;
    onScreen++;
    if (kept.length >= maxLabels) continue;
    let free = true;
    for (const k of kept) {
      if (b.x < k.x + k.w + pad && k.x < b.x + b.w + pad && b.y < k.y + k.h + pad && k.y < b.y + b.h + pad) {
        free = false;
        break;
      }
    }
    if (free) kept.push(b);
  }
  return { kept, hidden: onScreen - kept.length };
}

function defaultSchedule(cb) {
  if (typeof globalThis.requestAnimationFrame === "function") globalThis.requestAnimationFrame(cb);
  else setTimeout(cb, 16);
}

/** A copy of `dateRange`, whose owner may edit it (and its `Date`s) in place during a search. */
function copyRange({ start, end }) {
  const copy = (time) => (time instanceof Date ? new Date(time) : time);
  return { start: copy(start), end: copy(end) };
}

const isAbort = (err) => err?.name === "AbortError";

export class StacViewportController {
  /**
   * @param {object} deps
   * @param {{ isCovered(b): boolean, ensureCoverage(b, o?): Promise<{ fetched: boolean }>,
   *   buildVisibleMosaic(b, o?): { scenes: unknown[] } }} deps.catalog  e.g. a `LazyStacCatalog`.
   * @param {() => [number, number, number, number]} deps.getBounds  current EPSG:3857 viewport.
   * @param {() => object} deps.getFilter  current `StacMosaicFilter` (read at build time).
   * @param {(mosaic: object, info: { phase: "preview" | "final", seq: number, searched: boolean }) => void} deps.render
   *   `searched` is true for the render that follows a settled STAC search.
   * @param {() => boolean} [deps.autoFetch]  whether uncovered viewports query STAC.
   * @param {{ disabled: boolean } | null} [deps.queryButton]
   * @param {(text: string) => void} [deps.setStatus]
   * @param {(event: { state: "searching", seq: number, cached: number }
   *   | { state: "settled", seq: number, error?: unknown, aborted?: boolean, covered?: boolean, partial?: boolean }) => void} [deps.onDiscovery]
   *   latest-refresh search lifecycle (superseded searches stay searching when replaced by another
   *   search, and settle when aborted or replaced by a cache-only refresh).
   * @param {string[]} [deps.assets]  default `["red", "nir"]`.
   * @param {number} [deps.stacCloudFloor]  minimum cloud cap pushed to STAC (default 50) so the
   *   local cloud slider filters the cache without re-querying.
   * @param {number} [deps.fillCloudFloor]  override the floor for fill mode only (default stacCloudFloor).
   * @param {number} [deps.fillGapRequests]  maximum targeted follow-ups per fill-mode discovery
   *   (default set by the catalog).
   */
  constructor(deps) {
    this.catalog = deps.catalog;
    this.getBounds = deps.getBounds;
    this.getFilter = deps.getFilter;
    this.renderMosaic = deps.render;
    this.getFormula = deps.getFormula;
    this.sticky = deps.sticky ?? true;
    this.getRankKey = deps.getRankKey;
    this.rankKey = deps.rankKey;
    this.autoFetch = deps.autoFetch ?? (() => true);
    this.queryButton = deps.queryButton ?? null;
    this.setStatus = deps.setStatus ?? (() => {});
    this.onDiscovery = deps.onDiscovery ?? (() => {});
    this.assets = deps.assets ?? ["red", "nir"];
    this.getAssets = deps.getAssets;
    this.stacCloudFloor = deps.stacCloudFloor ?? 50;
    this.fillCloudFloor = deps.fillCloudFloor ?? this.stacCloudFloor;
    this.fillGapRequests = deps.fillGapRequests;
    this._seq = 0;
    this._inflight = 0;
    this.packReadFailures = 0;
    this._wait = null;
    // rerank() was called and no refresh has rendered a final mosaic since. The single owner of
    // this viewport's re-rank intent: builds carry it as `{ sticky: false, rerank: true }`.
    this._rerankPending = false;
    // This viewport's own painter stack: only finalized renders (or explicit build()) advance it.
    this._stack = null;
  }

  /** Number of STAC searches this controller is waiting on. */
  get fetching() { return this._inflight; }
  /** Sequence number of the latest refresh. */
  get seq() { return this._seq; }
  /** True while the latest refresh is waiting on a STAC search. */
  get searching() { return this._wait !== null; }

  async _readHeaderPacks(bounds, query, signal) {
    try {
      await this.catalog.readHeaderPacks?.(bounds, query, signal);
    } catch (error) {
      if (!signal.aborted && !isAbort(error)) this.packReadFailures++;
    }
  }

  /**
   * Fill mode already keys discovery by the slider value. It can use a tighter
   * cloud floor to avoid spending the first page on ineligible scenes. A `dateRange` is
   * searched too, since a truncated page of the newest scenes need not reach it.
   */
  stacQuery() {
    const filter = this.getFilter();
    const dateRange = filter?.dateRange ? copyRange(filter.dateRange) : undefined;
    const datetime = dateRangeDatetime(dateRange, this.catalog.baseDatetime);
    // The search is widened to a stable interval; coverage is still judged by the exact range.
    const time = { ...(datetime ? { datetime } : {}), ...(dateRange ? { dateRange } : {}) };
    const cloud = Number(filter?.maxCloudCover);
    if (filter?.fillViewport && Number.isFinite(cloud)) {
      const assets = this.getAssets?.() ?? this.assets;
      const defaults = assets.length === 2 && assets[0] === "red" && assets[1] === "nir";
      return { maxCloudCover: Math.max(this.fillCloudFloor, cloud), gapCloudCover: cloud,
        ...(!defaults ? { gapAssets: assets } : {}),
        ...(this.fillGapRequests !== undefined ? { maxGapRequests: this.fillGapRequests } : {}), ...time };
    }
    return { maxCloudCover: Math.max(this.stacCloudFloor, Number.isFinite(cloud) ? cloud : 0), ...time };
  }

  /** Mosaic of cached scenes for `bounds` (default: current viewport) with the current filter. */
  build(bounds = this.getBounds(), opts = {}) {
    return this._commit(this._build(bounds, opts));
  }

  /**
   * Non-committing mosaic of cached scenes for `bounds` (default: current viewport) with the
   * current filter: reads this viewport's painter stack without advancing it.
   */
  preview(bounds = this.getBounds(), opts = {}) {
    return this._build(bounds, opts);
  }

  /** Builds against this viewport's painter stack without advancing it (see `_commit`). */
  _build(bounds, opts = {}) {
    // Earlier releases accepted a positional sticky flag.
    if (typeof opts === "boolean") opts = { sticky: opts };
    const sticky = opts.sticky ?? (typeof this.sticky === "function" ? this.sticky() : this.sticky);
    return this.catalog.buildVisibleMosaic(bounds, {
      assets: this.getAssets?.() ?? this.assets, filter: this.getFilter(), formula: this.getFormula?.(), sticky,
      rankKey: opts.rankKey ?? this.getRankKey?.() ?? this.rankKey,
      painterStack: this._stack,
      ...(opts.rerank === true ? { rerank: true } : {}),
    });
  }

  /** Adopt the stack of a finalized mosaic; provisional previews never call this. */
  _commit(built) {
    if (built?.painterStack) this._stack = built.painterStack;
    return built;
  }

  /**
   * Cache-search identity of the live viewport: a change means the answer no longer applies. The
   * exact `dateRange` is left out, since a range that follows the clock changes on every read:
   * the catalog judges whether the answer holds for it (`rangeHolds`).
   */
  _discoveryKey(bounds, { dateRange, ...query }) {
    return JSON.stringify([bounds, query]);
  }

  /** Apply the current sort to the whole viewport, including items found by a pending search. */
  rerank() {
    // Only this viewport's stack is discarded: the catalog-wide stack and other controllers'
    // stacks keep their priorities.
    this._stack = null;
    this._rerankPending = true;
    return this.refresh();
  }

  /**
   * Preview cached scenes now, query STAC if the viewport needs it, then render the final
   * mosaic if this is still the latest refresh. Resolves (never rejects) with
   * `{ fetched, superseded?, error? }`.
   */
  async refresh({ forceStac = false, allowAutoFetch = true, ...buildOpts } = {}) {
    const seq = ++this._seq;
    const previous = this._wait;
    this._wait = null;
    let abandoned = false;
    const abandonPrevious = () => {
      if (abandoned) return;
      abandoned = true;
      previous?.abort();
    };
    let wait = null;
    let registered = false;
    let reported = false;
    // One try/catch/finally covering preflight through settlement: a throwing preflight
    // callback (`getBounds`, `getFilter`, `isCovered`, preview build/render) or catalog call
    // always aborts the superseded wait, never strands `_wait`/`_inflight`/button state, and
    // honors the never-reject contract.
    try {
      const effectiveOpts = this._rerankPending ? { ...buildOpts, sticky: false, rerank: true } : buildOpts;
      const bounds = this.getBounds();
      const query = this.stacQuery();
      const covered = this.catalog.isCovered(bounds, query);
      const preview = this._build(bounds, effectiveOpts);
      const shouldFetch = forceStac || (allowAutoFetch && this.autoFetch() && !covered && preview.footprintCoverage !== 1);

      // Record the covered-cell delta before notifying a cache-only render.
      const hit = !shouldFetch && covered
        ? Promise.resolve(this.catalog.ensureCoverage(bounds, query)).catch(() => undefined)
        : null;
      if (!shouldFetch) {
        abandonPrevious();
        if (previous && seq === this._seq) {
          reported = true;
          this._notifySettled({ state: "settled", seq });
        }
        this._rerankPending = false;
        this._commit(preview);
        this.renderMosaic(preview, { phase: "final", seq, searched: false });
        await hit;
        return { fetched: false };
      }
      if (preview.scenes.length) {
        this.renderMosaic(preview, { phase: "preview", seq, searched: false });
      }

      const key = this._discoveryKey(bounds, query);
      wait = new AbortController();
      this._wait = wait;
      this._inflight++;
      registered = true;
      this._syncButton();

      this.onDiscovery({ state: "searching", seq, cached: preview.scenes.length });
      this.setStatus(preview.scenes.length
        ? `Showing ${preview.scenes.length} cached scene(s) · querying STAC for this viewport…`
        : "Querying STAC for this viewport…");
      // The accelerator shares the search deadline. A missing, slow or corrupt pack
      // leaves uncovered sources on the ordinary parser path.
      void this._readHeaderPacks(bounds, query, wait.signal);
      const onPage = () => {
        if (seq !== this._seq) return;
        const page1Built = this._build(this.getBounds(), effectiveOpts);
        if (page1Built.scenes.length) {
          this.renderMosaic(page1Built, { phase: "preview", seq, searched: false });
        }
      };
      const pending = this.catalog.ensureCoverage(bounds, { ...query, force: forceStac, signal: wait.signal, onPage });
      // Abandon the superseded wait only now, after this refresh had the chance to join its search.
      abandonPrevious();
      const result = await pending;
      wait.abort();
      if (seq !== this._seq) return { fetched: result.fetched, superseded: true };
      if (this._wait === wait) this._wait = null;
      // Re-read viewport and filter: they may have changed while the search was in flight.
      const liveBounds = this.getBounds();
      const liveQuery = this.stacQuery();
      const partial = result.partial === true;
      const drifted = this._discoveryKey(liveBounds, liveQuery) !== key ||
        this.catalog.rangeHolds?.(liveBounds, query, liveQuery) === false;
      const built = this._build(liveBounds, effectiveOpts);
      if (drifted && !this.catalog.isCovered(liveBounds, liveQuery)) {
        // The search answered another viewport/filter: show what is cached, but do not claim
        // this viewport was searched.
        this.renderMosaic(built, { phase: "preview", seq, searched: false });
        this.setStatus("Viewport changed during the STAC search — pan or press Query to search it.");
        reported = true;
        this.onDiscovery({ state: "settled", seq, covered: false });
        return { fetched: result.fetched, drifted: true };
      }
      this._rerankPending = false;
      this._commit(built);
      this.renderMosaic(built, { phase: "final", seq, searched: true, ...(partial ? { partial } : {}) });
      if (partial) this.setStatus("STAC follow-up incomplete — showing partial coverage; pan or press Query to retry.");
      reported = true;
      this.onDiscovery({ state: "settled", seq, ...(partial ? { partial } : {}) });
      return { fetched: result.fetched, ...(partial ? { partial } : {}) };
    } catch (error) {
      abandonPrevious();
      if (seq === this._seq) {
        if (wait && this._wait === wait) this._wait = null;
        if (!isAbort(error)) {
          try {
            this.setStatus(error?.name === "TimeoutError"
              ? "STAC search timed out — showing cached scenes; pan or press Query to retry."
              : "STAC error: " + (error?.message ?? String(error)));
          } catch { /* cleanup below must run */ }
        }
        if (!reported) {
          this._notifySettled({ state: "settled", seq, error });
        }
      }
      return { fetched: false, superseded: seq !== this._seq, error };
    } finally {
      wait?.abort();
      abandonPrevious();
      if (wait && this._wait === wait) this._wait = null;
      if (registered) this._inflight--;
      this._syncButton();
    }
  }

  /**
   * Abandon the current refresh's search wait (the search itself follows catalog semantics).
   * When a search was active, notifies discovery listeners that it settled as aborted.
   */
  abort() {
    const seq = ++this._seq;
    const previous = this._wait;
    this._wait = null;
    if (!previous) return;
    previous.abort();
    this._notifySettled({ state: "settled", seq, aborted: true, error: previous.signal.reason });
  }

  _notifySettled(event) {
    try {
      this.onDiscovery(event);
    } catch {
      // Discovery listener errors must never break abort() or refresh()'s never-reject contract.
    }
  }

  _syncButton() {
    if (this.queryButton) this.queryButton.disabled = this._inflight > 0;
  }
}
