// Worker host: query submission. Validates and normalizes a query message,
// prepares the native renderer or the Screen Patches textures for it, selects
// one of the six rg_submit_* entry points and packs its arguments, then hands
// the query to the pump (./pump.js). Also the capability / budget fallbacks.

import { MAX_MOSAIC_SCENES, MAX_MOSAIC_INPUTS, MAX_INPUTS } from "../../limits.js";
import { cameraIntersects } from "../../geo/mercator.js";
import { DEFAULT_SLICE_MS, DEFAULT_HEADER_TIMEOUT_MS, DEFAULT_IDLE_TIMEOUT_MS } from "../scheduler.js";
import { MOSAIC_MIN_DRAW_FRACTION } from "../protocol.js";
import { writeU32, u32View } from "../wasm_abi.js";
import { defaultThrottleMbps } from "./slowmo.js";
import { mosaicPlan, tapLevels } from "./quality.js";

// MAX_INPUTS, MAX_MOSAIC_SCENES, MAX_MOSAIC_INPUTS: ../limits.js
// (rg_submit_native_mosaic_3857 accepts up to 256 painter scenes of up to 256 inputs each).
export const NATIVE_TYPES = ["nativeTiles3857", "nativeMosaic3857"];
// Normalize `scenes` (bottom first): each is { url, band?, revision?, bounds3857? } or
// { inputs: [{ url, band?, revision? }], bounds3857? }. Scalar expressions only.
function mosaicScenes(msg) {
  const scenes = msg.scenes;
  if (!Array.isArray(scenes) || !scenes.length || scenes.length > MAX_MOSAIC_SCENES) {
    throw Error(`nativeMosaic3857 needs 1..${MAX_MOSAIC_SCENES} scenes`);
  }
  if (msg.rgbIrBytes) throw Error("RGB mosaics are not supported; use a scalar expression");
  const inputs = [], counts = [], envelopes = [];
  for (const scene of scenes) {
    const group = scene?.inputs ?? [scene];
    if (!Array.isArray(group) || !group.length || group.some((i) => typeof i?.url !== "string")) {
      throw Error("Each mosaic scene needs a `url` or non-empty `inputs` of { url }");
    }
    const b = scene.bounds3857;
    if (b != null && !(Array.isArray(b) && b.length === 4 && b.every(Number.isFinite))) {
      throw Error("Mosaic scene bounds3857 must be [minX, minY, maxX, maxY]");
    }
    inputs.push(...group.map((i) => ({ url: i.url, band: i.band ?? 0, revision: i.revision ?? msg.sourceRevision })));
    counts.push(group.length);
    envelopes.push(...(b ?? [NaN, NaN, NaN, NaN]));
  }
  if (inputs.length > MAX_MOSAIC_INPUTS) throw Error(`Too many mosaic inputs (${inputs.length} > ${MAX_MOSAIC_INPUTS})`);
  return { inputs, counts, envelopes };
}

// Install submit / runQuery / fallback on the worker runtime `rt`.
export function createSubmit(rt) {
  rt.nativeMode = false;
  rt.lastQuery = null;
  // During a nearest -> bilinear repair, keep drawing the last seamless nearest
  // frame until the missing neighbouring texels have been validated and uploaded.
  rt.waitingForFilterDonors = false;

  function refreshMosaicFilter() {
    if (rt.lastQuery?.type !== "nativeMosaic3857" || !rt.native?.bilinear || !rt.wasm.rg_resident_filter_refresh(rt.handle)) {
      return false;
    }
    // Reuse the current render id, formula, textures, and engine cache. A style
    // edit must never replay a cold-load demonstration or discard a partial tile.
    // Like any replay it plans the submitted view, but must not rewind the
    // camera that camera messages have moved since.
    void submit({ ...rt.lastQuery, coldReload: false, forceReplay: false },
      { camera: rt.replayCamera(), filterUpgrade: true, replay: true });
    return true;
  }
  // `camera`: the display state a replay keeps (see replayCamera()).
  // `filterUpgrade`: sample nearest until the replacement's filter donors are ready.
  // `replay`: `msg` re-sends the host's last submit, so the camera moved since it survives.
  async function submit(msg, { camera = null, filterUpgrade = false, replay = false } = {}) {
    if (msg !== rt.lastQuery && !replay) rt.movedCamera = null;
    rt.lastQuery = msg;
    if (rt.contextState === "failed") {
      rt.restorePending = true;
      return rt.restoreContext();
    }
    if (rt.contextState !== "active" || rt.hidden) return;
    const epoch = rt.generation;
    try {
      if (!rt.wasm) await rt.ensureWasm();
      if (msg !== rt.lastQuery || epoch !== rt.generation || rt.hidden) return;
      if (NATIVE_TYPES.includes(msg.type) && rt.capabilities.reason) {
        fallback(msg, rt.capabilities.reason, camera);
      } else {
        runQuery(msg, { camera, filterUpgrade });
        // Screen Patches render the submitted view; show the replay's camera.
        if (camera && !rt.nativeMode) rt.applyCamera(camera);
      }
    } catch (err) {
      if (msg !== rt.lastQuery || epoch !== rt.generation || rt.hidden) return;
      rt.abortActive();
      self.postMessage({ type: "error", message: err.message });
    }
  }

  function fallback(msg, reason, camera = null) {
    if (rt.relay) {
      // Screen patches need a worker-owned canvas; a relayed host has none.
      self.postMessage({ type: "error", message: reason, fallback: true });
      return;
    }
    // Screen Patches composite one source set; a mosaic has no patch fallback.
    if (msg.type === "nativeMosaic3857") {
      // abortActive() retires the run, so its pendingPlan no longer floors the drawable.
      rt.abortActive();
      if (rt.capabilities) rt.byteCap = Math.min(msg.gpuBytes ?? rt.capabilities.gpuBudgetBytes, rt.capabilities.gpuBudgetBytes);
      // A planner budget miss on a transient pan or zoom leaves the displayed
      // manifest valid: keep painting it while it still fits this cap. Its floor
      // still gates every frame (paintMode()), and frames republish
      // its labels, so neither is retracted here.
      if (rt.native && rt.displayedPlan && !rt.capabilities?.reason && rt.ledger.bytes - rt.bufferBytes + 8 <= rt.byteCap) {
        rt.releasePatchTextures();
        if (rt.gl && rt.contextState === "active") {
          rt.sizeNative();
          rt.requestDraw();
        }
        self.postMessage({ type: "error", message: "Native mosaic unavailable: " + reason });
        return;
      }
      // Otherwise release what an earlier, larger budget kept resident, native
      // tiles or Screen Patches. Nothing replaces them, and this submit's cap may
      // be below them (a capability fallback never reaches runQuery's cap).
      rt.disposeNative(false);
      rt.releasePatchTextures();
      rt.retractLabels();
      if (rt.gl && rt.contextState === "active") {
        rt.sizeNative();
        rt.clearDrawable();
      }
      self.postMessage({ type: "error", message: "Native mosaic unavailable: " + reason });
      return;
    }
    self.postMessage({ type: "fallback", reason });
    runQuery({ ...msg, type: "viewport3857", slowMo: "off" });
    // A replay keeps the camera moved since its submit.
    if (camera) rt.applyCamera(camera);
  }
  // A replay (budget retry, filter refresh) plans the submitted view, but keeps
  // the display state (`camera`) that camera messages have moved since.
  function runQuery(msg, { camera = null, filterUpgrade = false } = {}) {
    rt.waitingForFilterDonors = filterUpgrade;
    const { slowMo, cold, shouldReplay, replaceEngine } = rt.planSlowMo(msg);
    if (replaceEngine) {
      rt.abortActive();
    } else {
      rt.retireRun();
      // Submit atomically so the engine can match even newly started shared GETs.
      if (rt.handle && rt.wasm.rg_arena_used(rt.handle) > msg.arenaBytes) rt.wasm.rg_supersede_active(rt.handle);
    }
    const runId = rt.activeRunId, epoch = rt.generation;
    rt.frameCleared = false;
    // Per-query scheduler knobs (all optional): frame-slice budget, pace-gate
    // watchdog and network deadlines. Defaults live in scheduler.js.
    rt.slice.budgetMs = msg.sliceMs > 0 ? msg.sliceMs : DEFAULT_SLICE_MS;
    rt.fetchTimeouts = {
      headerMs: msg.fetchTimeouts?.headerMs ?? DEFAULT_HEADER_TIMEOUT_MS,
      idleMs: msg.fetchTimeouts?.idleMs ?? DEFAULT_IDLE_TIMEOUT_MS,
    };

    const mosaic = msg.type === "nativeMosaic3857" ? mosaicScenes(msg) : null;
    const inputs = mosaic ? mosaic.inputs : msg.inputs;
    // A mosaic binds its scenes' inputs; any `sources` field is ignored.
    const sources = mosaic ? inputs.map((i) => i.url) : msg.sources ?? inputs?.map((i) => i.url);
    const {
      type,
      irBytes,
      rgbIrBytes = null,
      gamma = 1.0,
      ifd = 0,
      x0 = 0,
      y0 = 0,
      bounds = null,
      z = 0,
      tx = 0,
      ty = 0,
      tmsFlip = 0,
      resample = 1,
      arenaBytes,
      bandRows = 16,
      throttleMbps = defaultThrottleMbps(slowMo),
      vmin,
      vmax,
      rampKind,
    } = msg;

    if (!mosaic && sources.length > MAX_INPUTS) {
      throw Error(`Too many sources (${sources.length} > ${MAX_INPUTS})`);
    }

    const isRgb = Array.isArray(rgbIrBytes) && rgbIrBytes.length === 3;
    let { width, height } = msg;
    rt.byteCap = Math.min(msg.gpuBytes ?? rt.capabilities.gpuBudgetBytes, rt.capabilities.gpuBudgetBytes);
    rt.fullWidth = width;
    rt.fullHeight = height;
    rt.dpr = Math.max(1, msg.dpr ?? 1);
    const outH = type === "xyzTile" ? width : height;
    const isMap = type === "viewport3857";
    rt.nativeMode = NATIVE_TYPES.includes(type);
    if (shouldReplay && (cold || slowMo === "paced")) rt.countReplay();
    if (replaceEngine) {
      // Deliberately start the network demonstration cold, including displayed rows.
      const replacement = rt.wasm.rg_engine_new(arenaBytes, bandRows);
      if (!replacement) throw Error("Failed to recreate the streaming engine");
      rt.wasm.rg_engine_free(rt.handle);
      rt.handle = replacement;
      if (!cold) rt.countReplay();
    }
    rt.commitSlowMo(slowMo);
    rt.wasm.rg_set_draining_enabled(rt.handle, slowMo === "off");
    const srcIds = sources.map((url, i) => rt.getOrAssignSourceId(url, inputs?.[i].revision ?? msg.sourceRevision));
    const bindings = srcIds.flatMap((id, i) => [id, inputs?.[i].band ?? 0]);
    if (rt.nativeMode) {
      if (!rt.gl) throw Error("Native Mesh requires WebGL2");
      rt.releasePatchTextures();
      if (rt.byteCap < 1032) {
        // Release what the previous, larger cap allowed before rejecting.
        rt.disposeNative();
        rt.sizeNative();
        return fallback(msg, "GPU budget cannot fit the native LUT and tile", camera);
      }
      // A lowered cap applies now, not only once this run plans: a cancel,
      // probe or hide could otherwise retire it with the old tiles resident.
      // The pan cache ring yields first: it is optional, the tiles are not.
      if (rt.native?.panCacheBytes && rt.ledger.bytes - rt.bufferBytes + 8 > rt.byteCap) {
        rt.native.panStats.budgetEvictions++;
        rt.native.releasePan("budget");
      }
      if (rt.native && rt.ledger.bytes - rt.bufferBytes + 8 > rt.byteCap) rt.clearMosaic();
      // The engine plans mobile tiers in CSS pixels.
      const cssPlan = rt.capabilities.tier !== "desktop";
      const planW = cssPlan ? Math.max(1, Math.round(width / rt.dpr)) : width;
      const planH = cssPlan ? Math.max(1, Math.round(height / rt.dpr)) : height;
      if (camera?.width && camera.height) ({ width: rt.fullWidth, height: rt.fullHeight } = camera);
      if (camera?.dpr) rt.dpr = Math.max(1, camera.dpr);
      rt.pendingPlan = mosaic ? mosaicPlan(bounds, planW, planH) : null;
      // A single view replaces the mosaic painters at once.
      if (!mosaic) rt.displayedPlan = null;
      const maxSize = Number(rt.capabilities.maxTextureSize) || Infinity;
      // Before its manifest, a mosaic is assumed to need the floor.
      const [floorW, floorH] = [planW, planH].map(v => Math.ceil(v / MOSAIC_MIN_DRAW_FRACTION));
      if (mosaic && (floorW > maxSize || floorH > maxSize)) {
        // The coverage floor at the planned camera exceeds the largest drawing buffer.
        rt.disposeNative();
        rt.sizeNative();
        return fallback(msg, "The mosaic's minimum drawable exceeds the GPU's maximum size", camera);
      }
      if (mosaic && floorW * floorH * 8 > rt.byteCap - 1032) {
        // Release what the previous, larger cap allowed before rejecting.
        rt.disposeNative();
        rt.sizeNative();
        return fallback(msg, "GPU budget cannot fit the mosaic's minimum drawable", camera);
      }
      rt.curBounds = camera?.bounds ?? bounds;
      rt.sizeNative();
      try {
        // Relay hosts draw on their own context; only the standalone canvas caches pans.
        rt.native ??= rt.relay ? new rt.RelayRenderer(rt.gl, rt.createTex, rt.capabilities, rt.ledger, rt.relay)
          : new rt.NativeRenderer(rt.gl, rt.createTex, rt.capabilities, rt.ledger, { panCache: true });
      } catch (error) {
        rt.capabilities.reason = error.message;
        return fallback(msg, error.message, camera);
      }
      rt.native.byteCap = rt.byteCap;
      rt.native.retainedRows = 0;
      rt.native.maxTaps = tapLevels[rt.level];
      rt.meshOverlay = msg.mesh ?? true;
      width = planW;
      height = planH;
      const replay = rt.replayCount();
      const exprKey = isRgb
        ? `${replay}/rgb/${vmin}/${vmax}/${gamma}/${rgbIrBytes.map((b) => b.join(",")).join("|")}`
        : `${replay}/${irBytes.join(",")}`;
      if (mosaic) {
        // Mosaic tiles are keyed by their scene's bindings, so scene edits keep residency.
        rt.native.layer("mosaic", exprKey, false);
        let at = 0;
        // As the planner does, a repeated scene paints at its last occurrence whose
        // catalog bounds reach the planned camera (Camera3857::intersects).
        const eligible = mosaic.counts.map((_, i) => {
          const b = mosaic.envelopes.slice(4 * i, 4 * i + 4);
          return b.some(Number.isNaN) || cameraIntersects(bounds, b);
        });
        rt.native.setScenes(mosaic.counts.map((n) => bindings.slice(2 * at, 2 * (at += n)).join(",")), eligible);
      } else {
        rt.native.layer(bindings.join(","), exprKey, isRgb);
        rt.native.setScenes(null);
      }
      if (cold || shouldReplay) rt.requestDraw();
      rt.updateStyle({
        vmin,
        vmax,
        rampKind,
        resample,
        paletteBytes: msg.paletteBytes ?? null,
        discrete: msg.discrete ?? null,
        rgbIrBytes,
      });
      // The wire planner charges each tile a private uint16 index array. A
      // regular grid's indices cost at most half its vertices. Let the exact
      // resident-set check try that shared-grid saving before lowering the IFD.
      const tileBudget = rt.byteCap - 1024 - 8;
      rt.wasm.rg_set_native_gpu_budget(rt.handle, Math.max(1, msg.planBudget ?? Math.ceil(tileBudget * 1.5)));
    } else {
      rt.disposeNative();
      rt.resetFrames();
      rt.ensureTextures(width, outH, isMap, isMap || type === "xyzTile");
      width = rt.canvas.width;
      height = rt.canvas.height;
      if (cold) {
        rt.frontBounds = null;
        if (rt.frontTex) rt.clearTex(rt.frontTex);
      }
      rt.backBounds = isMap ? bounds : null;
      rt.curBounds = rt.backBounds;
      rt.presentFrame(!isMap);
    }

    rt.wasm.rg_set_budget(rt.handle, arenaBytes, bandRows);
    sources.forEach((url, i) => rt.configureTransport(url, srcIds[i]));

    if (!mosaic) writeU32(rt.memory, rt.srcIdsPtr, srcIds);

    const t0 = performance.now();
    rt.wasmCpuMs = 0;
    // The engine stamps its timeline (first emit, coarse coverage, completion) on this clock.
    rt.wasm.rg_set_clock_ms?.(rt.handle, t0);

    const qid = submitToEngine(msg, {
      type, irBytes, rgbIrBytes, gamma, ifd, x0, y0, bounds, z, tx, ty, tmsFlip, resample, vmin, vmax, rampKind,
      isRgb, isMap, mosaic, srcIds, bindings, width, height, filterUpgrade,
    });
    if (qid === 0) {
      throw Error(rt.lastErrorText());
    }
    rt.startRun({ msg, qid, runId, epoch, slowMo, cold, filterUpgrade, mosaic, isMap, throttleMbps, t0 });
  }
  // Select and call one of the six rg_submit_* entry points (RGB or scalar; native
  // mosaic, native tiles, viewport, XYZ tile or aligned IR), packing its arguments
  // into WASM memory for the duration of the call. Returns the query ID (0 on failure).
  function submitToEngine(msg, {
    type, irBytes, rgbIrBytes, gamma, ifd, x0, y0, bounds, z, tx, ty, tmsFlip, resample, vmin, vmax, rampKind,
    isRgb, isMap, mosaic, srcIds, bindings, width, height, filterUpgrade,
  }) {
    let qid = 0;
    if (isRgb) {
      const irPtrs = [0, 0, 0];
      try {
        for (let c = 0; c < 3; c++) {
          irPtrs[c] = rt.wasm.rg_alloc(rgbIrBytes[c].byteLength);
          if (!irPtrs[c]) {
            throw Error("WASM RGB IR allocation failed");
          }
          new Uint8Array(rt.memory.buffer, irPtrs[c], rgbIrBytes[c].byteLength).set(rgbIrBytes[c]);
        }
        writeU32(rt.memory, rt.srcIdsPtr, bindings);
        if (rt.nativeMode) {
          const have = rt.native.have();
          const size = have.length * 4;
          const ptr = rt.wasm.rg_alloc(size);
          try {
            if (size && !ptr) throw Error("Failed to allocate native resident list");
            if (size) writeU32(rt.memory, ptr, have);
            qid = rt.wasm.rg_submit_native_3857_rgb(
              rt.handle,
              rt.srcIdsPtr,
              srcIds.length,
              ...bounds,
              width,
              height,
              irPtrs[0],
              rgbIrBytes[0].byteLength,
              irPtrs[1],
              rgbIrBytes[1].byteLength,
              irPtrs[2],
              rgbIrBytes[2].byteLength,
              vmin,
              vmax,
              gamma,
              ptr,
              have.length / 3,
            );
          } finally {
            rt.wasm.rg_free(ptr, size);
          }
        } else {
          qid = rt.wasm.rg_submit_viewport_3857_rgb(
            rt.handle,
            rt.srcIdsPtr,
            srcIds.length,
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            width,
            height,
            resample,
            irPtrs[0],
            rgbIrBytes[0].byteLength,
            irPtrs[1],
            rgbIrBytes[1].byteLength,
            irPtrs[2],
            rgbIrBytes[2].byteLength,
            vmin,
            vmax,
            gamma,
          );
        }
      } finally {
        for (let c = 0; c < 3; c++) {
          if (irPtrs[c]) rt.wasm.rg_free(irPtrs[c], rgbIrBytes[c].byteLength);
        }
      }
    } else {
      const irPtr = rt.wasm.rg_alloc(irBytes.byteLength);
      if (!irPtr) {
        throw Error("WASM IR allocation failed");
      }
      new Uint8Array(rt.memory.buffer, irPtr, irBytes.byteLength).set(irBytes);

      let effectiveRampKind = rampKind;
      if (!rt.nativeMode && msg.paletteBytes !== null && msg.paletteBytes !== undefined) {
        if (!(msg.paletteBytes instanceof Uint8Array) || msg.paletteBytes.byteLength !== 1024) {
          throw Error("Custom paletteBytes must be a 1024-byte Uint8Array");
        }
        const pPtr = rt.wasm.rg_alloc(1024);
        if (!pPtr) throw Error("Failed to allocate custom palette buffer");
        try {
          new Uint8Array(rt.memory.buffer, pPtr, 1024).set(msg.paletteBytes);
          if (rt.wasm.rg_set_custom_palette(rt.handle, pPtr, 1024) !== 1024) {
            throw Error("Failed to upload custom palette");
          }
        } finally {
          rt.wasm.rg_free(pPtr, 1024);
        }
        effectiveRampKind = 6;
      }
      const effectiveResample = (msg.discrete || effectiveRampKind === 4 || effectiveRampKind === 5 || effectiveRampKind === 6)
        ? 0 : resample;

      try {
        if (mosaic) {
          const have = rt.native.have(true);
          // have() encoded the requested filter for planning. Keep sampling with
          // nearest until every donor in the replacement manifest is ready.
          if (filterUpgrade) rt.native.bilinear = false;
          rt.wasm.rg_set_native_histogram(rt.handle, vmin, vmax, 32);
          qid = rt.withWasmArray(Uint32Array, bindings, (bindingPtr) =>
            rt.withWasmArray(Uint32Array, mosaic.counts, (countPtr) =>
              rt.withWasmArray(Float64Array, mosaic.envelopes, (envelopePtr) =>
                rt.withWasmArray(Uint32Array, have, (havePtr) => rt.wasm.rg_submit_native_mosaic_3857(
                  rt.handle, bindingPtr, srcIds.length, countPtr, mosaic.counts.length, envelopePtr,
                  ...bounds, width, height, irPtr, irBytes.byteLength, havePtr, have.length / 4)))));
        } else if (rt.nativeMode) {
          writeU32(rt.memory, rt.srcIdsPtr, bindings);
          const have = rt.native.have();
          const size = have.length * 4;
          const ptr = rt.wasm.rg_alloc(size);
          try {
            if (size && !ptr) throw Error("Failed to allocate native resident list");
            if (size) writeU32(rt.memory, ptr, have);
            rt.wasm.rg_set_native_histogram(rt.handle, vmin, vmax, 32);
            qid = rt.wasm.rg_submit_native_3857(rt.handle, rt.srcIdsPtr, srcIds.length, ...bounds, width, height,
              irPtr, irBytes.byteLength, ptr, have.length / 3);
          } finally {
            rt.wasm.rg_free(ptr, size);
          }
        } else if (isMap) {
          const bandsPtr = msg.inputs ? rt.srcIdsPtr + 4 * srcIds.length : 0;
          if (bandsPtr) u32View(rt.memory, bandsPtr, srcIds.length).set(msg.inputs.map(i => i.band ?? 0));
          qid = rt.wasm.rg_submit_viewport_3857_with_bands(
            rt.handle,
            rt.srcIdsPtr,
            srcIds.length,
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            width,
            height,
            effectiveResample,
            vmin,
            vmax,
            effectiveRampKind,
            irPtr,
            irBytes.byteLength,
            bandsPtr,
          );
        } else if (type === "xyzTile") {
          qid = rt.wasm.rg_submit_xyz_tile(
            rt.handle,
            rt.srcIdsPtr,
            srcIds.length,
            z,
            tx,
            ty,
            tmsFlip,
            width,
            effectiveResample,
            vmin,
            vmax,
            effectiveRampKind,
            irPtr,
            irBytes.byteLength,
          );
        } else {
          qid = rt.wasm.rg_submit_ir(
            rt.handle,
            rt.srcIdsPtr,
            srcIds.length,
            ifd,
            x0,
            y0,
            x0 + width,
            y0 + height,
            vmin,
            vmax,
            rampKind,
            irPtr,
            irBytes.byteLength,
          );
        }
      } finally {
        rt.wasm.rg_free(irPtr, irBytes.byteLength);
      }
    }
    return qid;
  }

  Object.assign(rt, { submit, refreshMosaicFilter, fallback, runQuery });
}
