// Worker host: drawable sizing and the quality governor. Fits the native
// drawing buffer to the GPU budget, steps shading quality and resolution with
// measured frame cost (GPU timer queries when available), and holds the
// mosaic coverage floor (draw-floor helpers) that neither may shrink below.

import { MOSAIC_NEEDS_DRAW_FLOOR, MOSAIC_COARSE_PREVIEW, MOSAIC_MIN_DRAW_FRACTION } from "../protocol.js";

// Quality ladder: shading cost (bilinear taps) drops before backing resolution,
// because every resolution change reallocates the WebGL drawing buffer.
export const tapLevels = [24, 12, 6, 1];
const scales = [1, 1, 0.7, 0.55];
// Backing sizes snap to this many CSS pixels; growth needs a 4% margin.
const SIZE_STEP = 8, GROW_MARGIN = 1.04;
// Until its manifest says otherwise, a plan is assumed to rely on padded
// proofs, and its coarse level is not trusted to preview it.
export function mosaicPlan(bounds, width, height) {
  return { bounds, width, height, needsDrawFloor: true, coarsePreview: false };
}
// Snap a backing dimension down to the size grid (never above `full`).
function snap(size, full) {
  return size >= full ? full : size < SIZE_STEP ? size : size - size % SIZE_STEP;
}

// Install sizing, quality and draw-floor state and helpers on the worker runtime `rt`.
export function createQuality(rt) {
  rt.byteCap = undefined;
  rt.bufferBytes = 0;
  rt.intervals = [];
  rt.queries = [];
  rt.qualityChanged = false;
  rt.timerExt = undefined;
  rt.vsync = 1000 / 60;
  rt.lastFrameStart = -Infinity;
  rt.lastFrameEnd = -Infinity;
  rt.level = 0;
  rt.frameMs = 16;
  rt.fastFrames = 0;
  rt.slowFrames = 0;
  rt.uploadMs = 0;
  rt.stripMs = 0;
  rt.frameUploads = 0;
  rt.idleTimer = 0;
  rt.fullWidth = 1;
  rt.fullHeight = 1;
  rt.dpr = 1;
  // Mosaic coverage proofs pad by one planned camera pixel. With the >= 4
  // subpixel bits OpenGL ES 3.0 guarantees, vertex snapping stays within half a
  // planned pixel only while each drawable pixel spans at most
  // MOSAIC_MIN_DRAW_FRACTION planned pixels. Neither budget nor quality governor
  // may shrink the drawable below that while a manifest that relies on such a
  // proof is displayed or about to be. Plans are { bounds, width, height,
  // needsDrawFloor, coarsePreview } as submitted to the engine; the flags come
  // from rg_mosaic_draw_flags once the manifest is published. Exact-only proofs
  // (identical registration, bit-identical meshes) need no floor.
  // displayedPlan is the plan of the drawable mosaic tiles (null when none are);
  // pendingPlan is the active run's plan until its manifest installs.
  // MOSAIC_MIN_DRAW_FRACTION (keep in sync with rg_geo::MOSAIC_MIN_DRAW_FRACTION) and the
  // rg_mosaic_draw_flags bits live in ./protocol.js.
  rt.displayedPlan = null;
  rt.pendingPlan = null;
  // The engine's flags for its last published mosaic manifest. An engine
  // without the export keeps the floor unconditionally.
  function mosaicDrawFlags() {
    return rt.wasm.rg_mosaic_draw_flags?.(rt.handle) ?? MOSAIC_NEEDS_DRAW_FLOOR;
  }
  // Apply the engine's flags for the run's published manifest to its plan.
  // Returns whether the plan's floor changed.
  function readDrawFlags(plan) {
    const flags = mosaicDrawFlags(), needs = Boolean(flags & MOSAIC_NEEDS_DRAW_FLOOR);
    plan.coarsePreview = Boolean(flags & MOSAIC_COARSE_PREVIEW);
    if (plan.needsDrawFloor === needs) return false;
    plan.needsDrawFloor = needs;
    return true;
  }
  function planFloor(plan) {
    if (!plan?.needsDrawFloor || !rt.curBounds) return [1, 1];
    // Each drawable pixel may span at most MOSAIC_MIN_DRAW_FRACTION planned
    // pixels: zooming out raises the floor, zooming in lowers it.
    return [0, 1].map(axis => {
      const span = (rt.curBounds[axis + 2] - rt.curBounds[axis]) / (plan.bounds[axis + 2] - plan.bounds[axis]);
      return Math.max(1, Math.ceil((axis ? plan.height : plan.width) * span / MOSAIC_MIN_DRAW_FRACTION));
    });
  }
  // The drawable to aim for: both plans' floors, within the viewport and the
  // hardware's maximum drawing-buffer size.
  function drawFloor() {
    const [a, b] = [planFloor(rt.displayedPlan), planFloor(rt.pendingPlan)];
    const max = Number(rt.capabilities?.maxTextureSize) || Infinity;
    return [Math.min(rt.fullWidth, max, Math.max(a[0], b[0])), Math.min(rt.fullHeight, max, Math.max(a[1], b[1]))];
  }
  // Whether the resident mosaic may be painted at the current drawable. Neither
  // the viewport nor the GPU budget can always reach a zoomed-out floor; below
  // it the frame never shows fine tiles whose proof may not hold (paintMode).
  function meetsFloor(plan = rt.displayedPlan) {
    const [w, h] = planFloor(plan);
    // The browser may allocate a smaller drawing buffer than requested.
    const buffer = (v) => (typeof v === "number" ? v : Infinity);
    const width = Math.min(rt.canvas.width, buffer(rt.gl?.drawingBufferWidth));
    const height = Math.min(rt.canvas.height, buffer(rt.gl?.drawingBufferHeight));
    return width >= w && height >= h;
  }
  // cameraIntersects (rg_plan's Camera3857::intersects) lives in ../geo/mercator.js.
  // The plan of each installed manifest, by the renderer's view serial
  // (NativeRenderer.viewSerial, each tile's `view`). The renderer keeps a
  // manifest's tiles resident after it settles or is replaced, and may paint
  // them again as fallback below a newer manifest (captureFallback), so each
  // view keeps its own floor and preview certificate for as long as any tile
  // of it stays resident, however often fallback is hidden in between.
  rt.viewPlans = new Map();
  // Record the plan of the manifest just installed (displayedPlan).
  function recordViewPlan() {
    if (rt.native && rt.displayedPlan) rt.viewPlans.set(rt.native.viewSerial, rt.displayedPlan);
  }
  // Fallback tiles were each certified at their own plan's floor. They are
  // only a preview, so they never raise the drawable or charge the budget:
  // below any of those floors (or without a known plan) they are released.
  function holdFallbackFloor() {
    if (!rt.native) return rt.viewPlans.clear();
    const live = rt.native.liveViews();
    for (const view of rt.viewPlans.keys()) {
      if (view !== rt.native.viewSerial && !live.has(view)) rt.viewPlans.delete(view);
    }
    if (rt.native.showsFallback && !rt.native.fallbackTiles.every(t => rt.viewPlans.has(t.view) && meetsFloor(rt.viewPlans.get(t.view)))) {
      rt.native.releaseFallback();
    }
  }
  // Whether the coarse level of `plan`'s manifest (renderer view `view`) may
  // preview it: the engine certified no coarse tile was omitted on fine evidence
  // or left a scene without one, and the renderer dropped none of its coarse tiles.
  function coarsePreviewable(plan, view) {
    return Boolean(plan?.coarsePreview) && !rt.native?.coarseDroppedViews.has(view);
  }
  // Fallback underlays may join a preview only if their own view could preview.
  function previewView(view) {
    return coarsePreviewable(rt.viewPlans.get(view), view);
  }
  // What the renderer may paint at the current drawable: everything (true) at
  // or above the floor; below it only the coarse tiles ("coarse"), a preview,
  // when coarsePreviewable() holds for the displayed manifest; otherwise only
  // background (false). While the engine certifies the preview, overlap proofs
  // cancel coarse tiles only on exact coarse witnesses, valid at any drawable
  // size, so no proof is at stake.
  function paintMode() {
    if (meetsFloor()) return true;
    return rt.native && coarsePreviewable(rt.displayedPlan, rt.native.viewSerial) ? "coarse" : false;
  }
  rt.resizes = 0;

  function fitScale(w, h, pixels) {
    const max = Number(rt.capabilities.maxTextureSize) || Infinity;
    return Math.min(1, Math.min(max, Math.max(1, pixels)) / Math.max(w, h), Math.sqrt(Math.max(1, pixels) / (w*h)));
  }

  function sizeNative(maxDrawable = Infinity) {
    // Keep room for a tile working set. Apply the quality multiplier *after*
    // fitting the base size, so it still saves work on a budget-limited display.
    const base = fitScale(rt.fullWidth, rt.fullHeight, rt.byteCap / 16);
    // Reserve the LUT a renderer about to be created allocates.
    const budget = drawableBudget();
    const free = Math.min(maxDrawable, budget);
    const scale = Math.min(base * scales[rt.level], fitScale(rt.fullWidth, rt.fullHeight, free / 8));
    let w = snap(Math.max(1, Math.floor(rt.fullWidth * scale)), rt.fullWidth);
    let h = snap(Math.max(1, Math.floor(rt.fullHeight * scale)), rt.fullHeight);
    // The coverage floor overrides quality and a manifest's request to shrink,
    // never the GPU budget: installing rejects a manifest whose floor does not
    // fit. A zoomed-out preview of a displayed manifest can exceed the viewport
    // or budget; paintMode() then paints at most its coarse tiles. A manifest
    // without padded proofs (needsDrawFloor false) has no floor at all.
    const [fw, fh] = drawFloor();
    if (w < fw || h < fh) {
      w = Math.max(w, fw);
      h = Math.max(h, fh);
      // Give back the axis the floor did not raise, down to what the caller
      // allows (`free`), unless the floor itself needs more.
      const limit = Math.max(free, fw * fh * 8);
      if (w * h * 8 > limit && w > fw) w = Math.max(fw, Math.floor(limit / 8 / h));
      if (w * h * 8 > limit && h > fh) h = Math.max(fh, Math.floor(limit / 8 / w));
      if (w * h * 8 > budget) {
        const cap = fitScale(rt.fullWidth, rt.fullHeight, budget / 8);
        w = Math.max(1, Math.min(w, Math.floor(rt.fullWidth * cap)));
        h = Math.max(1, Math.min(h, Math.floor(rt.fullHeight * cap)));
      }
    }
    // Hysteresis: streaming tiles move the free budget by a few bytes per strip.
    // Shrink as soon as the budget or quality level requires it; grow only for a
    // real gain, back to the exact full size, or up to the coverage floor, so a
    // load does not reallocate the drawing buffer on every frame.
    const shrink = w < rt.canvas.width || h < rt.canvas.height;
    const full = w === rt.fullWidth && h === rt.fullHeight;
    const belowFloor = rt.canvas.width < Math.min(w, fw) || rt.canvas.height < Math.min(h, fh);
    if (!shrink && !full && !belowFloor && w * h < rt.canvas.width * rt.canvas.height * GROW_MARGIN ** 2) return;
    resize(w, h);
  }
  function drawableBudget() {
    // The pan cache ring is optional and yields to the drawable and the tiles: leave it
    // out of the free budget (the renderer re-fits or drops it at the new size).
    return rt.byteCap - (rt.ledger.bytes - rt.bufferBytes - (rt.native?.panCacheBytes ?? 0)) - (rt.native ? 0 : 1024);
  }
  function floorBytes() {
    const [w, h] = drawFloor();
    return w * h * 8;
  }

  function quality() {
    const dprScale = rt.canvas.width / rt.fullWidth;
    return { maxTaps: tapLevels[rt.level], dprScale, effectiveDpr: rt.dpr * dprScale, frameMs: rt.frameMs };
  }
  function setLevel(next) {
    if (next === rt.level) return;
    rt.level = next;
    rt.slowFrames = rt.fastFrames = 0;
    rt.native.maxTaps = tapLevels[rt.level];
    rt.qualityChanged = true;
    rt.requestDraw();
  }
  // `cheap`: a pan-cache frame that shaded only edge strips. It can register a slow
  // frame, but never counts toward a quality upgrade: blits would raise quality that
  // the next full frame (zoom, settle) then has to shed again.
  function observeFrame(cost, period, cheap = false) {
    rt.frameMs = cost;
    rt.slowFrames = cost > (period > 25 ? period * 1.25 : Math.max(16.6, period + 1)) ? rt.slowFrames + 1 : 0;
    if (!cheap) rt.fastFrames = cost < 12 ? rt.fastFrames + 1 : 0;
    else if (cost >= 12) rt.fastFrames = 0;
    // Hysteresis: a step that shrinks the drawing buffer needs one more slow frame.
    const needed = rt.level + 1 < scales.length && scales[rt.level + 1] !== scales[rt.level] ? 3 : 2;
    if (rt.slowFrames >= needed && rt.level < 3) setLevel(rt.level + 1);
    else if (rt.fastFrames >= 90 && rt.level > 0) setLevel(rt.level - 1);
  }

  function discardQueries() {
    for (const sample of rt.queries) rt.gl.deleteQuery(sample.query);
    rt.queries.length = 0;
  }
  function pollGpuTime() {
    if (!rt.timerExt) return;
    if (rt.gl.getParameter(rt.timerExt.GPU_DISJOINT_EXT)) return discardQueries();
    while (rt.queries.length && rt.gl.getQueryParameter(rt.queries[0].query, rt.gl.QUERY_RESULT_AVAILABLE)) {
      const { query, qualityLevel, upload, cpu, cheap } = rt.queries.shift();
      const ms = rt.gl.getQueryParameter(query, rt.gl.QUERY_RESULT) / 1e6;
      rt.gl.deleteQuery(query);
      if (qualityLevel === rt.level && ms > 0) observeFrame(Math.max(ms, cpu) + upload, rt.vsync, cheap);
    }
  }
  function uploadBudgetSpent(paced) {
    if (rt.relay) return rt.relay.inflight > rt.relay.window;
    const budget = paced ? 0.25 : 4 / (rt.level + 1);
    // Only a probed renderer submits GPU work. Minimal host adapters can
    // synchronously consume a range without providing a display frame clock.
    return rt.capabilities.tested && rt.frameUploads > 0 && rt.uploadMs + rt.stripMs >= budget;
  }

  function resize(width, height) {
    if (rt.relay) return; // The host's drawable is not part of this worker's budget.
    if (rt.canvas.width === width && rt.canvas.height === height) return;
    // Reallocating the drawing buffer clears it.
    rt.lastPainted = false;
    rt.resizes++;
    // The pan cache ring matches the drawable size. Free it before the drawing buffer
    // grows, so the ledger peak never holds the old ring and the larger buffer at once.
    rt.native?.releasePan("resize");
    // Assign only changed axes (each assignment reallocates the drawing buffer).
    // Shrink first when rotating: the intermediate buffer counts against the budget.
    function set(axis, size) {
      if (rt.canvas[axis] === size) return;
      rt.canvas[axis] = size;
      const bytes = rt.gl ? (rt.canvas.width || 0) * (rt.canvas.height || 0) * 8 : 0;
      rt.ledger.account(bytes - rt.bufferBytes);
      rt.bufferBytes = bytes;
    }
    if (height < rt.canvas.height) set("height", height);
    set("width", width);
    set("height", height);
  }

  Object.assign(rt, { holdFallbackFloor, paintMode, previewView, discardQueries, pollGpuTime, sizeNative, quality, meetsFloor, observeFrame, setLevel, fitScale, resize, floorBytes, drawableBudget, recordViewPlan, uploadBudgetSpent, readDrawFlags });
}
