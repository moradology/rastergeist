// Worker host: the run pump. Drives a submitted engine query (startRun) or a
// header probe (probe) through rg_poll: range fetches and cancellations,
// fragment and native strip uploads under the frame-slice and upload budgets,
// incremental manifest installation, progress, completion and failure. Also
// retiring and aborting the active run.

import { MAX_INPUTS } from "../../limits.js";
import { FrameSlice, DEFAULT_SLICE_MS, PaceGate, DEFAULT_WATCHDOG_MS } from "../scheduler.js";
import {
  u32View, writeU32, readFetchInfo, readFetchId, readEmitRect, residentAnalyticsRequest, nativeStripDescriptor,
  readRunStats, readEarlyStop, readTimeline, readU32,
} from "../wasm_abi.js";
import { POLL } from "../protocol.js";
import { NativeBudgetError } from "../gl_native.js";
import { INGEST_SLAB_BYTES } from "./engine.js";
import { ingestSlice } from "./slowmo.js";

// Install the pump on the worker runtime `rt`.
export function createPump(rt) {
  rt.activeRunId = 0;
  rt.currentRun = null;
  rt.activeControllers = new Map();
  rt.sketchReady = false;
  rt.totals = { httpGets: 0, stripUploads: 0, rows: 0 };
  // One frame-slice budget for all engine and GL work on this thread (scheduler.js).
  rt.slice = new FrameSlice({ budgetMs: DEFAULT_SLICE_MS });
  // Incremental NativeRenderer manifest installation of the current run, if unfinished.
  let manifestJob = null;
  // Finish an interrupted manifest installation so the renderer's tile set and
  // draw list stay consistent for the next query (rare: a retire mid-install).
  function finishManifestJob() {
    const job = manifestJob;
    manifestJob = null;
    if (!job) return;
    try {
      for (const _ of job);
      // The finished tiles are drawable: they bring their plan's floor, or are
      // dropped if it no longer fits (as a completed install would be).
      if (rt.pendingPlan && rt.floorBytes() > rt.drawableBudget()) rt.clearMosaic();
      else if (rt.pendingPlan) {
        rt.displayedPlan = rt.pendingPlan;
        rt.recordViewPlan();
      }
    } catch {
      rt.clearMosaic();
    }
  }

  function retireRun() {
    finishManifestJob();
    if (rt.native?.streaming && rt.native.visible.length) {
      const capacity = rt.native.visible.length;
      const ptr = rt.wasm.rg_alloc(4 * capacity);
      if (ptr) {
        try {
          const count = rt.wasm.rg_native_completed_tiles(rt.handle, ptr, capacity);
          for (const id of u32View(rt.memory, ptr, count)) {
            const t = rt.native.visible[id];
            if (t && t.genRows === t.h) t.complete = true;
          }
        } finally {
          rt.wasm.rg_free(ptr, 4 * capacity);
        }
      }
      rt.native.streaming = false;
    }
    rt.currentRun?.releaseGate?.();
    rt.currentRun = null;
    // A retired run installs no manifest; its plan no longer floors the drawable.
    rt.pendingPlan = null;
    rt.sketchReady = false;
    rt.activeRunId++;
    rt.resetSteps();
  }

  function abortActive() {
    retireRun();
    rt.native?.abandonPartialRows();
    for (const ctrl of rt.activeControllers.values()) ctrl.abort();
    rt.activeControllers.clear();
    if (rt.wasm && rt.handle) {
      rt.wasm.rg_cancel_active(rt.handle);
    }
  }
  // Header-only probe: parse each source's TIFF header (no pixel blocks) and report its
  // EPSG:3857 footprint. Like any submission this supersedes the active render.
  async function probe(msg) {
    const fail = (message) => self.postMessage({ type: "probeError", seq: msg.seq, message });
    try {
      if (!rt.wasm) await rt.ensureWasm();
      if (rt.contextState !== "active") throw Error("WebGL context lost");
      const sources = msg.sources;
      if (!Array.isArray(sources) || !sources.length || sources.length > MAX_INPUTS) {
        throw Error(`probe needs 1..${MAX_INPUTS} source URLs`);
      }
      retireRun();
      const runId = rt.activeRunId;
      const srcIds = sources.map((url) => rt.getOrAssignSourceId(url, msg.sourceRevision));
      sources.forEach((url, i) => rt.configureTransport(url, srcIds[i]));
      writeU32(rt.memory, rt.srcIdsPtr, srcIds);
      const qid = rt.wasm.rg_submit_probe(rt.handle, rt.srcIdsPtr, srcIds.length);
      if (!qid) throw Error(rt.lastErrorText() || "probe submission failed");
      let httpGets = 0, bytesMeta = 0, done = false;
      const finish = (post) => {
        done = true;
        if (rt.currentRun === run) rt.currentRun = null;
        post();
      };
      const pump = () => {
        if (runId !== rt.activeRunId || done) return;
        try {
          while (true) {
            const code = rt.wasm.rg_poll(rt.handle, 1_000_000n);
            if (code === POLL.IDLE) break;
            if (code === POLL.FETCH) {
              rt.wasm.rg_last_fetch_info(rt.handle, rt.fetchInfoPtr);
              const { fetchId, sourceId, offset, len } = readFetchInfo(rt.memory, rt.fetchInfoPtr);
              httpGets++;
              rt.totals.httpGets++;
              void rt.startFetch(fetchId, sourceId, offset, len, false, true);
            } else if (code === POLL.DONE) {
              // [min_x, min_y, max_x, max_y, width, height] per source, or null without usable georeferencing.
              const bounds = srcIds.map((id) => (rt.wasm.rg_source_bounds_3857(rt.handle, id, rt.f64Ptr) ? rt.readF64(6) : null));
              finish(() => self.postMessage({ type: "probed", seq: msg.seq, sources, bounds, bytesMeta, httpGets }));
              break;
            } else if (code === POLL.YIELD) {
              setTimeout(pump, 0);
              break;
            } else if (code === POLL.CANCEL) {
              rt.wasm.rg_last_fetch_info(rt.handle, rt.fetchInfoPtr);
              const fid = readFetchId(rt.memory, rt.fetchInfoPtr);
              rt.activeControllers.get(fid)?.abort();
              rt.activeControllers.delete(fid);
            } else {
              const message = code < 0 ? rt.lastErrorText() || "Engine returned failure state"
                : `unexpected probe poll code ${code}`;
              finish(() => {
                abortActive();
                fail(message);
              });
              break;
            }
          }
        } catch (err) {
          finish(() => {
            abortActive();
            fail(err.message);
          });
        }
      };
      const run = {
        pump,
        async waitForSlice() {},
        measureNetwork: true,
        onBytes(n) { bytesMeta += n; },
        bytesPerMs: 0,
        maxSlice: INGEST_SLAB_BYTES,
      };
      rt.currentRun = run;
      pump();
    } catch (err) {
      fail(err.message);
    }
  }
  // Pump a submitted query `qid` to completion: poll the engine, issue and cancel
  // range fetches, upload strips and fragments under the frame-slice and upload
  // budgets, install native manifests and report progress, completion or failure.
  function startRun({ msg, qid, runId, epoch, slowMo, cold, filterUpgrade, mosaic, isMap, throttleMbps, t0 }) {
    let firstEmitMs = null;
    let totalBytesIn = 0;
    let httpGets = 0;
    let fragsEmitted = 0;
    const fetchedUrls = new Set();
    let lastProgressPost = 0;
    let done = false;

    let viewSeen = false, stripBytes = 0, pumpQueued = false;
    // This run's mosaic plan: its manifest's draw flags land here (readDrawFlags).
    const runPlan = rt.pendingPlan;
    // Upload backpressure: closed when a frame's upload budget is spent, opened
    // by the next display frame or, if frames stall, by the watchdog.
    const gate = new PaceGate({
      watchdogMs: msg.paceWatchdogMs ?? DEFAULT_WATCHDOG_MS,
      onWatchdog() {
        if (runId !== rt.activeRunId) return;
        // A throttled frame clock must not hold this frame's upload budget forever.
        rt.uploadMs = rt.frameUploads = 0;
        if (rt.testHooks) self.postMessage({ type: "paceWatchdog" });
        pump();
      },
    });
    function releaseGate() {
      gate.open("retire");
    }
    function gateUploads() {
      gate.close();
      rt.requestDraw();
    }
    // Resume pumping on the next macrotask (deduplicated).
    function queuePump() {
      if (pumpQueued) return;
      pumpQueued = true;
      rt.slice.turn().then(() => {
        pumpQueued = false;
        if (rt.testHooks) self.postMessage({ type: "sliceYield", maxTurnMs: rt.slice.maxTurnMs });
        pump();
      });
    }
    const waitForSlice = async () => {
      // Re-check both after every wake: a sibling reader resumed first may have
      // closed the gate or spent the slice again.
      while (runId === rt.activeRunId) {
        if (gate.closed) await gate.wait();
        else if (rt.slice.exhausted) await rt.slice.turn();
        else break;
      }
      if (slowMo === "step" && viewSeen && runId === rt.activeRunId) {
        // Null when a banked step credit was spent; otherwise wait for `netStep`.
        const step = rt.takeStep();
        if (step) await step;
      }
    };

    // Advance the incremental manifest installation within the slice. Manifest
    // geometry is GL buffer work: charged to the slice and to this frame's
    // upload budget, like strips. Returns true once installed.
    // The renderer skipped these coarse tiles of the mosaic manifest it is
    // installing (MAX_TEXTURE_SIZE or GPU budget). It reports them before its
    // first yield, so the engine hears of them before it is polled again and
    // before the manifest's overlap DAG can let an undrawn tile witness
    // coverage: lower coarse tiles waiting on one are fetched, not cancelled.
    // An empty report is the acknowledgment that enables coarse witnesses at
    // all (ptr 0, count 0); an engine without the export never gets one.
    function reportDroppedTiles(ids) {
      if (!rt.wasm.rg_mosaic_drop_coarse_tiles) return;
      const accepted = rt.withWasmArray(Uint32Array, ids,
        ptr => rt.wasm.rg_mosaic_drop_coarse_tiles?.(rt.handle, qid, ptr, ids.length));
      if (!accepted) throw Error("The engine rejected the manifest's dropped coarse tiles");
    }

    function installManifest() {
      while (manifestJob) {
        const start = performance.now();
        let step;
        try {
          step = manifestJob.next();
        } catch (error) {
          manifestJob = null; // a failed generator is closed; the pump reports the error
          throw error;
        } finally {
          const ms = performance.now() - start;
          rt.uploadMs += ms;
          rt.slice.charge(ms);
        }
        if (step.done) {
          manifestJob = null;
          const frontiers = [];
          for (let id = 0; id < rt.native.visible.length; id++) {
            const t = rt.native.visible[id];
            if (!t?.genRows || (t.complete && !t.values)) continue;
            frontiers.push(id, t.genRows);
            // The final row of an unvalidated block retains its decoder dependency.
            if (!t.complete) rt.native.retainedRows += Math.min(t.genRows, t.h - 1);
          }
          if (frontiers.length && !rt.withWasmArray(Uint32Array, frontiers,
            ptr => rt.wasm.rg_native_row_frontiers(rt.handle, qid, ptr, frontiers.length / 2))) {
            throw Error("Invalid native manifest row frontiers");
          }
          // A manifest that leaves no room for its coverage floor replans smaller.
          if (rt.pendingPlan && rt.floorBytes() > rt.drawableBudget()) {
            throw new NativeBudgetError("Mosaic tiles leave no room for the minimum drawable");
          }
          rt.displayedPlan = rt.pendingPlan;
          rt.recordViewPlan();
          rt.sizeNative();
          // The browser may allocate a smaller drawing buffer than requested;
          // then no resize can reach the floor these tiles need right now.
          const short = (v, n) => typeof v === "number" && v < n;
          if (rt.displayedPlan && !rt.meetsFloor() &&
              (short(rt.gl.drawingBufferWidth, rt.canvas.width) || short(rt.gl.drawingBufferHeight, rt.canvas.height))) {
            throw Error("The drawing buffer is smaller than the mosaic's minimum drawable");
          }
          // A restyle may have arrived before this nearest plan published its
          // footprint. Only now can the planner tell us whether it omitted a donor.
          // The installed tiles hold their floor (displayedPlan) before the
          // refresh replaces this run.
          if (mosaic && rt.refreshMosaicFilter()) return false;
          rt.labelsDue = 0;
          rt.requestDraw();
          self.postMessage({ type: "nativeView", viewportId: msg.viewportId, rowStreaming: rt.native.rowStreaming, proof: rt.liveCounters() });
          return true;
        }
        if (rt.slice.exhausted) {
          queuePump();
          return false;
        }
      }
      return true;
    }

    const pumpOnce = () => {
      if (gate.closed) return;
      if (epoch !== rt.generation || runId !== rt.activeRunId || done) return;
      // No poll may run (and no strip may upload) until the manifest is installed.
      if (manifestJob && !installManifest()) {
        dispatchOnly();
        return;
      }
      if (rt.nativeMode && rt.uploadBudgetSpent(slowMo === "paced")) {
        gateUploads();
        return;
      }
      let dirty = false;
      while (true) {
        // Frame-slice scheduler: engine decoding plus GL uploads in this turn
        // are charged to `slice`. Once it is spent, poll with a zero CPU budget:
        // the engine still hands out queued Fetch/Cancel actions (so requests
        // are never delayed) but defers decoding, which resumes on the next
        // macrotask. Camera messages and rAF run in between.
        const spent = rt.slice.exhausted;
        const pollStart = performance.now();
        rt.wasm.rg_set_clock_ms?.(rt.handle, performance.now());
        const code = rt.wasm.rg_poll(rt.handle, spent ? 0n : 1_000_000n);
        const pollMs = performance.now() - pollStart;
        rt.wasmCpuMs += pollMs;
        rt.slice.charge(pollMs);
        // A finished overlap DAG with only exact edges releases the floor the
        // published manifest conservatively held while it was being built.
        if (viewSeen && runPlan?.needsDrawFloor && rt.readDrawFlags(runPlan)) rt.requestDraw();
        if (code === POLL.IDLE) {
          // A zero-budget Idle may hide ready work or completion.
          if (spent) {
            if (dirty) rt.presentFrame(!isMap);
            dirty = false;
            queuePump();
          }
          break;
        } else if (code === POLL.FETCH) {
          issueFetch();
        } else if (code === POLL.EMIT_RECT) {
          const token = rt.wasm.rg_last_emit_rect(rt.handle, rt.rectPtr);
          const [x, y, w, h] = readEmitRect(rt.memory, rt.rectPtr);
          const ptr = rt.wasm.rg_last_emit_ptr(rt.handle);
          const len = rt.wasm.rg_last_emit_len(rt.handle);
          try { rt.slice.measure(() => rt.uploadFragment(x, y, w, h, ptr, len)); }
          finally { rt.wasm.rg_release_frag(rt.handle, token); }
          dirty = true;

          fragsEmitted++;
          const now = performance.now();
          if (firstEmitMs === null) {
            firstEmitMs = now - t0;
          }
          if (now - lastProgressPost > 30) {
            lastProgressPost = now;
            rt.presentFrame(!isMap);
            dirty = false;
            self.postMessage({
              proof:rt.liveCounters(),
              type: "progress",
              viewportId: msg.viewportId,
              elapsedMs: now - t0,
              firstEmitMs,
              bytesIn: totalBytesIn,
              httpGets,
              fragsEmitted,
              arenaUsed: rt.wasm.rg_arena_used(rt.handle),
              arenaPeak: rt.wasm.rg_arena_peak(rt.handle),
            });
          }
        } else if (code === POLL.NATIVE_VIEW) {
          viewSeen = true;
          const ptr = rt.wasm.rg_native_view_ptr(rt.handle), len = rt.wasm.rg_native_view_len(rt.handle);
          // Own the bytes: installation may span turns while readers ingest
          // (which can grow and detach WASM memory).
          const bytes = new Uint8Array(rt.memory.buffer, ptr, len).slice();
          // The published manifest says whether it relies on padded proofs.
          // Read it before charging the replacement's floor below.
          if (runPlan) rt.readDrawFlags(runPlan);
          // The replacement takes over from the outgoing tiles here: only its
          // own floor is charged. If installing fails, the pump clears the
          // outgoing tiles too, so they are never drawn without their floor.
          // The outgoing tiles may stay on screen as fallback until the
          // replacement settles; they keep their own floor (viewPlans).
          if (rt.pendingPlan) rt.displayedPlan = null;
          // Charge the growth to the coverage floor, so the manifest evicts
          // offscreen tiles for it rather than shrinking the drawable below it.
          const reserve = rt.pendingPlan ? Math.max(0, rt.floorBytes() - rt.bufferBytes) : 0;
          manifestJob = rt.native.manifestSteps(bytes, deficit => {
            const before = rt.bufferBytes;
            rt.sizeNative(before - deficit);
            return before - rt.bufferBytes;
          }, reserve, reportDroppedTiles);
          if (!installManifest()) {
            dispatchOnly();
            break;
          }
        } else if (code === POLL.RESIDENT_ANALYTICS) {
          rt.slice.measure(() => {
            if (!rt.wasm.rg_resident_analytics_request(rt.handle, rt.rectPtr)) throw Error("Missing resident analytics request");
            const [id, y, rows, w] = residentAnalyticsRequest(rt.memory, rt.rectPtr);
            const tile = rt.native.visible[id];
            if (!tile?.complete || !tile.values || tile.w !== w || y + rows > tile.h) {
              throw Error("Resident analytics differ from committed texture");
            }
            const words = tile.values.subarray(y * w, (y + rows) * w);
            const supply = ptr => rt.wasm.rg_supply_resident_analytics(rt.handle, qid, id, y, ptr, words.length);
            // Network ingest and polling run synchronously between event loop turns.
            // Use the existing slab, with a temporary buffer only for a very wide row.
            let accepted;
            if (words.byteLength <= INGEST_SLAB_BYTES) {
              writeU32(rt.memory, rt.ingestPtr, words);
              accepted = supply(rt.ingestPtr);
            } else {
              accepted = rt.withWasmArray(Uint32Array, words, supply);
            }
            if (!accepted) throw Error("Stale resident analytics strip");
          });
        } else if (code === POLL.NATIVE_STRIP) {
          const token = rt.wasm.rg_last_native_strip(rt.handle, rt.rectPtr);
          try {
            const desc = nativeStripDescriptor(rt.memory, rt.rectPtr);
            if (desc[0] !== qid) throw Error("Strip belongs to a different query");
            const len = rt.wasm.rg_last_emit_len(rt.handle);
            const format = desc[9];
            const ptr = rt.wasm.rg_last_emit_ptr(rt.handle);
            const pixels = format === 0
              ? new Uint8Array(rt.memory.buffer, ptr, len)
              : new Uint32Array(rt.memory.buffer, ptr, len / 4);
            const start = performance.now();
            const frontier = rt.native.visible[desc[1]]?.genRows ?? 0;
            const uploaded = rt.native.upload(desc, pixels);
            const work = performance.now() - start;
            rt.slice.charge(work);
            if (!uploaded) continue;
            rt.stripMs += 0.25 * (work - rt.stripMs);
            rt.uploadMs += work;
            rt.frameUploads++;
            if (rt.testHooks) {
              const error = rt.gl.getError();
              if (error !== rt.gl.NO_ERROR) throw Error(`Native strip upload GL error 0x${error.toString(16)}`);
            }
            rt.totals.stripUploads++;
            const rows = rt.native.visible[desc[1]].genRows - frontier;
            rt.totals.rows += rows;
            stripBytes += rows * desc[7] * 4;
          } finally {
            rt.wasm.rg_release_frag(rt.handle, token);
          }
          fragsEmitted++;
          const now = performance.now();
          firstEmitMs ??= now - t0;
          rt.requestDraw();
          if (now - lastProgressPost > 50 || fragsEmitted === 1) {
            lastProgressPost = now;
            self.postMessage({
              type: "progress",
              viewportId: msg.viewportId,
              firstEmitMs,
              elapsedMs: now - t0,
              bytesIn: totalBytesIn,
              fragsEmitted,
              httpGets,
              arenaPeak: rt.wasm.rg_arena_peak(rt.handle),
              proof: rt.liveCounters(),
              stripBytes,
            });
          }
          if (rt.uploadBudgetSpent(slowMo === "paced")) {
            gateUploads();
            break;
          }
        } else if (code === POLL.DONE) {
          done = true;
          rt.currentRun = null;
          rt.wakeSteps();
          if (rt.nativeMode) {
            // Settled: commit and reserve the pan cache ring once at the actual drawable size.
            rt.native.commit(rt.canvas.width, rt.canvas.height);
            if (rt.waitingForFilterDonors) {
              rt.waitingForFilterDonors = false;
              rt.updateStyle(rt.lastQuery);
            }
            rt.requestDraw();
          } else if (isMap && rt.gl && rt.backBounds) {
            // Swap first, clear mask, then present with active curBounds so nothing ever snaps back!
            const tmp = rt.frontTex;
            rt.frontTex = rt.backTex;
            rt.backTex = tmp;
            rt.frontBounds = rt.backBounds;
            rt.backBounds = null;
            rt.clearTex(rt.backMaskTex);
            rt.presentFrame(false);
          } else {
            rt.presentFrame(true);
          }
          const elapsedMs = performance.now() - t0;
          rt.wasm.rg_last_stats(rt.handle, rt.statsPtr);
          const stats = {
            ...readRunStats(rt.memory, rt.statsPtr),
            resolvedIfd: rt.wasm.rg_last_resolved_ifd(rt.handle),
            residentCoveredTilesSkipped: rt.wasm.rg_resident_tiles_skipped(rt.handle),
            residentHiddenTiles: rt.wasm.rg_resident_hidden_tiles(rt.handle),
          };
          // Row-horizon early stop: blocks settled short of their height, rows never
          // inflated, and HTTP ranges cancelled once every block they carried was done.
          if (rt.wasm.rg_last_early_stop?.(rt.handle, rt.statsPtr)) {
            Object.assign(stats, readEarlyStop(rt.memory, rt.statsPtr));
          }
          if (rt.wasm.rg_last_timeline?.(rt.handle, rt.statsPtr)) {
            const [first, coarse, complete] = readTimeline(rt.memory, rt.statsPtr);
            const ms = (v) => (Number.isNaN(v) ? null : v);
            stats.timeline = { firstEmitMs: ms(first), coarseCoverageMs: ms(coarse), completeMs: ms(complete) };
          }
          const nbins = rt.wasm.rg_last_histogram(rt.handle, rt.histPtr, 64);
          const histogram = readU32(rt.memory, rt.histPtr, nbins);
          const sketch = rt.nativeMode ? rt.readSketch(msg) : null;
          rt.sketchReady = !!sketch;
          self.postMessage({
            type: "done", sketch, rampColors: rt.rampColors, viewportId: msg.viewportId, proof:rt.liveCounters(),stripBytes,
            elapsedMs,
            firstEmitMs,
            totalBytesIn,
            httpGets,
            fetchedUrls: [...fetchedUrls],
            fragsEmitted,
            stats,
            histogram,
          });
          break;
        } else if (code === POLL.YIELD) {
          // More CPU work (a planning step or decoding) is ready. Keep going
          // while this turn's slice has room; otherwise resume next turn.
          if (!rt.slice.exhausted) continue;
          if (dirty) rt.presentFrame(!isMap);
          dirty = false;
          queuePump();
          break;
        } else if (code === POLL.CANCEL) {
          cancelFetch();
        } else {
          failRun(code);
          break;
        }
      }
      if (dirty && !done) {
        rt.presentFrame(!isMap);
      }
    };

    function issueFetch() {
      rt.wasm.rg_last_fetch_info(rt.handle, rt.fetchInfoPtr);
      const { fetchId, sourceId, offset, len } = readFetchInfo(rt.memory, rt.fetchInfoPtr);
      httpGets++;
      rt.totals.httpGets++;
      fetchedUrls.add(rt.sourceIdToUrl.get(sourceId));
      void rt.startFetch(fetchId, sourceId, offset, len, cold, slowMo === "off" && !(throttleMbps > 0));
    }

    function cancelFetch() {
      rt.wasm.rg_last_fetch_info(rt.handle, rt.fetchInfoPtr);
      const fid = readFetchId(rt.memory, rt.fetchInfoPtr);
      const ctrl = rt.activeControllers.get(fid);
      if (ctrl) {
        ctrl.abort();
        rt.activeControllers.delete(fid);
      }
    }

    function failRun(code) {
      done = true;
      abortActive();
      const message = rt.lastErrorText() || "Engine returned failure state";
      if (rt.nativeMode && (code === POLL.GRID_MISMATCH || message.includes("no common IFD fits the native GPU budget"))) {
        rt.fallback(msg, message, rt.liveCamera());
        return;
      }
      if (viewSeen) { rt.clearMosaic(); rt.requestDraw(); }
      self.postMessage({ type: "error", message });
    }

    // While a manifest installs across turns, keep the network busy: zero-budget
    // polls only hand out Fetch/Cancel (and failures), never strips or decoding.
    function dispatchOnly() {
      while (runId === rt.activeRunId && !done) {
        const start = performance.now();
        const code = rt.wasm.rg_poll(rt.handle, 0n);
        rt.slice.charge(performance.now() - start);
        if (code === POLL.FETCH) issueFetch();
        else if (code === POLL.CANCEL) cancelFetch();
        else if (code < 0) failRun(code);
        else break;
      }
    }

    const pump = () => {
      try {
        pumpOnce();
      } catch (err) {
        done = true;
        const plan = rt.pendingPlan;
        abortActive();
        if (err instanceof NativeBudgetError) {
          // Whatever the failed install left resident is not drawn below the
          // floor: neither the outgoing manifest nor a partial replacement.
          if (viewSeen && plan) rt.clearMosaic();
          if (!msg.planBudget) {
            // A mosaic retry is charged only its own floor: installing shrinks
            // the drawable to it (displayedPlan is null by then), and never the
            // outgoing manifest's floor. The retry's manifest may rely on padded
            // proofs even if this one did not: reserve the floor regardless.
            rt.pendingPlan = plan && { ...plan, needsDrawFloor: true };
            const drawable = plan ? rt.floorBytes() : rt.bufferBytes;
            rt.pendingPlan = null;
            return rt.runQuery({ ...msg, planBudget: Math.max(1, rt.byteCap - 1024 - drawable) },
              { camera: rt.liveCamera(), filterUpgrade });
          }
          return rt.fallback(msg, err.message, rt.liveCamera());
        }
        if (viewSeen) {
          rt.clearMosaic();
          rt.requestDraw();
        }
        self.postMessage({ type: "error", message: err.message });
      }
    };


    const bytesPerMs = throttleMbps > 0 ? throttleMbps * 125 : 0;
    rt.currentRun = {
      pump,
      measureNetwork: slowMo === "off" && !(throttleMbps > 0),
      waitForSlice, releaseGate, gate,
      onFrame() {
        if (gate.open("frame")) pump();
      },
      onBytes(n) { totalBytesIn += n; },
      get bytesPerMs() { return viewSeen ? bytesPerMs : 0; },
      get maxSlice() {
        return ingestSlice(slowMo, viewSeen, this.bytesPerMs, throttleMbps);
      },
    };
    pump();
  }

  Object.assign(rt, { abortActive, probe, retireRun, startRun });
}
