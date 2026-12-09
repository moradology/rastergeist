// Worker host: demo-only slow-mo network replay ("paced", "net1", "net02",
// "step"): replay bookkeeping, simulated link throttling and step credits.

import { INGEST_SLAB_BYTES } from "./engine.js";

// Simulated link speed of the throttled slow-mo modes (0 = unthrottled).
export function defaultThrottleMbps(slowMo) {
  return slowMo === "net02" ? 0.2 : slowMo === "net1" ? 1 : 0;
}
// Largest ingest slice of a run: one KiB per `netStep` in step mode, and ~16 ms
// of simulated link time while throttled.
export function ingestSlice(slowMo, viewSeen, bytesPerMs, throttleMbps) {
  if (slowMo === "step" && viewSeen) return 1024;
  if (!bytesPerMs) return INGEST_SLAB_BYTES;
  const minSlice = throttleMbps <= 0.25 ? 1024 : 4096;
  return Math.min(INGEST_SLAB_BYTES, Math.max(minSlice, Math.floor(bytesPerMs * 16)));
}
// Hold a throttled reader for `ms`, or until its fetch is aborted.
export function throttleDelay(ms, signal) {
  return new Promise(resolve => {
    const wake = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", wake);
      resolve();
    };
    const timer = setTimeout(wake, ms);
    signal.addEventListener("abort", wake, { once: true });
  });
}

// Install the slow-mo state and helpers on the worker runtime `rt`.
export function createSlowMo(rt) {
  let stepWaiters = [];
  let stepCredit = 0;
  let lastSlow = "off";
  let replay = 0;
  // Demo-only slow-mo network replay: `slowMo` is "off" | "paced" | "net1" | "net02" | "step".
  // A changed mode (or a cold reload / forced replay) replays the load; the
  // throttled and stepped modes replace the engine so the demonstration starts cold.
  function planSlowMo(msg) {
    const slowMo = msg.slowMo ?? "off";
    const cold = Boolean(msg.coldReload);
    const shouldReplay = cold || msg.forceReplay || slowMo !== lastSlow;
    const replaceEngine = cold || (shouldReplay && ["net1", "net02", "step"].includes(slowMo));
    return { slowMo, cold, shouldReplay, replaceEngine };
  }
  function commitSlowMo(slowMo) {
    lastSlow = slowMo;
  }
  // Each replay keys native tiles afresh, so the demonstration re-uploads them.
  function countReplay() {
    replay++;
  }
  function replayCount() {
    return replay;
  }
  // Step mode: spend a banked `netStep` credit (null), or a promise the next one resolves.
  function takeStep() {
    if (stepCredit) {
      stepCredit--;
      return null;
    }
    return new Promise((resolve) => stepWaiters.push(resolve));
  }
  function netStep() {
    if (stepWaiters.length) stepWaiters.shift()();
    else stepCredit++;
  }
  function wakeSteps() {
    for (const wake of stepWaiters.splice(0)) wake();
  }
  function resetSteps() {
    stepCredit = 0;
    wakeSteps();
  }

  Object.assign(rt, { resetSteps, netStep, planSlowMo, countReplay, commitSlowMo, replayCount, takeStep, wakeSteps });
}
