// Seeded stateful FSM property tests (zero dependencies) for the explicit state machines of
// Sweeps #4-#5: the RastergeistClient render record, the RastergeistLayer plan/series/context
// lifecycle and the L2 byte cache init/publish machine.
//
// Each fuzzer drives the real implementation against a scripted double with a deterministic PRNG
// and virtual time (mocked setTimeout, performance.now and Date.now), and checks invariants after
// every step. A failure reports the lowest failing seed, the shortest failing step prefix and the
// trace of operations that led to it.
//
// Run:     node --test js/tests/fsm_fuzz.test.mjs
// Replay:  FSM_FUZZ_SEED=<seed> [FSM_FUZZ_STEPS=<n>] node --test js/tests/fsm_fuzz.test.mjs
//          (FSM_FUZZ_TRACE=<lines> lengthens the trace; FSM_FUZZ_DEBUG=1 adds storage activity)
// Soak:    FSM_FUZZ_SCALE=25 node --test js/tests/fsm_fuzz.test.mjs
import test from "node:test";
import assert from "node:assert/strict";

import { RastergeistClient } from "../rastergeist.js";
import { RastergeistLayer } from "../maplibre/rastergeist-layer.js";
import { createByteCache } from "../host/byte_cache.js";
import { FakeMap, FakeWorker, MockWebGL2, maplibreMatrix } from "./maplibre_harness.mjs";

// ------------------------------------------------------------------------------------------
// Deterministic PRNG, failure context and the seed runner
// ------------------------------------------------------------------------------------------

function prng(seed) {
  let a = (Math.imul(seed, 0x9e3779b1) ^ 0x85ebca6b) >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const int = (n) => Math.floor(next() * n);
  return {
    next, int,
    range: (lo, hi) => lo + int(hi - lo + 1),
    chance: (p) => next() < p,
    pick: (list) => list[int(list.length)],
    /** `table` is [[weight, value], ...]. */
    weighted(table) {
      let total = 0;
      for (const [w] of table) total += w;
      let at = next() * total;
      for (const [w, value] of table) if ((at -= w) < 0) return value;
      return table.at(-1)[1];
    },
  };
}

class FuzzFailure extends Error {}

function makeCtx(seed, stats) {
  const c = {
    seed, step: 0, trace: [], deferred: [], stats,
    log(line) { c.trace.push(`  ${String(c.step).padStart(3)}  ${line}`); },
    op(name) { if (stats) stats.ops[name] = (stats.ops[name] ?? 0) + 1; },
    fail(message) {
      const e = new FuzzFailure(message);
      e.step = c.step;
      e.trace = c.trace.slice(-TRACE_TAIL).join("\n");
      throw e;
    },
    check(ok, message) { if (!ok) c.fail(typeof message === "function" ? message() : message); },
    /** Record a violation from a callback that must not throw into the code under test. */
    defer(message) { c.deferred.push(message); },
    flushDeferred() { if (c.deferred.length) c.fail(c.deferred[0]); },
  };
  return c;
}

const ENV_SEED = process.env.FSM_FUZZ_SEED ? Number(process.env.FSM_FUZZ_SEED) : null;
const ENV_STEPS = process.env.FSM_FUZZ_STEPS ? Number(process.env.FSM_FUZZ_STEPS) : null;
const SCALE = process.env.FSM_FUZZ_SCALE ? Number(process.env.FSM_FUZZ_SCALE) : 1;
const TRACE_TAIL = process.env.FSM_FUZZ_TRACE ? Number(process.env.FSM_FUZZ_TRACE) : 40;
const DEBUG = Boolean(process.env.FSM_FUZZ_DEBUG); // also trace what the storage double does

async function attempt(runOne, seed, steps, h, stats) {
  const ctx = makeCtx(seed, stats);
  try {
    await runOne(seed, steps, { ...h, ctx });
    return { ctx, error: null };
  } catch (error) {
    if (!(error instanceof FuzzFailure)) {
      error.step = ctx.step;
      error.trace = ctx.trace.slice(-TRACE_TAIL).join("\n");
      error.message = `unexpected ${error.constructor.name}: ${error.stack ?? error.message}`;
    }
    return { ctx, error };
  }
}

/** Run `runOne(seed, steps, h)` for seeds 1..n; on a failure, shrink to the shortest step prefix. */
async function fuzz(t, name, runOne, { seeds, steps }, h = {}) {
  const list = ENV_SEED !== null ? [ENV_SEED] : Array.from({ length: Math.ceil(seeds * SCALE) }, (_, i) => i + 1);
  const maxSteps = ENV_STEPS ?? steps;
  const stats = { seeds: 0, steps: 0, ops: {}, notes: {} };
  const started = process.hrtime.bigint();
  for (const seed of list) {
    const { ctx, error } = await attempt(runOne, seed, maxSteps, { ...h, t }, stats);
    stats.seeds++;
    stats.steps += ctx.step;
    if (!error) continue;
    let failing = error, shortest = Math.min(error.step || maxSteps, maxSteps);
    for (let k = 0; k < shortest; k++) {
      const shorter = (await attempt(runOne, seed, k, { ...h, t }, null)).error;
      if (shorter) { failing = shorter; shortest = k; break; }
    }
    assert.fail(`${name}: invariant violated at seed=${seed} steps=${shortest}\n  ${failing.message}\n` +
      `  replay: FSM_FUZZ_SEED=${seed} FSM_FUZZ_STEPS=${shortest} node --test js/tests/fsm_fuzz.test.mjs\n` +
      `  trace (step: operation):\n${failing.trace}`);
  }
  const ms = Number(process.hrtime.bigint() - started) / 1e6;
  const ops = Object.entries(stats.ops).sort().map(([k, v]) => `${k}=${v}`).join(" ");
  const notes = Object.entries(stats.notes).sort().map(([k, v]) => `${k}=${v}`).join(" ");
  t.diagnostic(`${name}: ${stats.seeds} seeds, ${stats.steps} steps, ${ms.toFixed(0)} ms`);
  t.diagnostic(`${name} ops: ${ops}`);
  if (notes) t.diagnostic(`${name} coverage: ${notes}`);
  return stats;
}

const note = (ctx, key, n = 1) => { if (ctx.stats) ctx.stats.notes[key] = (ctx.stats.notes[key] ?? 0) + n; };

/** Fresh virtual timers per seed, so a replayed seed sees exactly what it saw in the full run. */
function virtualTimers(t) {
  t.mock.timers.reset();
  t.mock.timers.enable({ apis: ["setTimeout"] });
  return t.mock.timers;
}

const microtasks = async (n = 4) => { for (let i = 0; i < n; i++) await null; };

// ==========================================================================================
// 1. RastergeistClient: render record FSM, cancel fence, fallback scope, pending style
// ==========================================================================================

const CLIENT_RENDER_TYPES = new Set(["nativeTiles3857", "nativeMosaic3857", "viewport3857", "xyzTile", "run"]);
const CLIENT_EVENTS = ["ready", "progress", "firstPaint", "done", "fallback", "error", "styled", "view", "cancelled",
  "sketch", "provisionalStretch"];
// Reports a cancelled (or never posted) render must not surface.
const FENCED_EVENTS = ["progress", "firstPaint", "done", "sketch", "provisionalStretch"];
const RENDER_SCOPED_TYPES = new Set(["nativeView", "error", "done", "progress", "firstPaint", "nativeStyled", "mode",
  "fallback", "provisionalStretch"]);
// `_render.phase`: phase -> phases the same render may be seen in one action later.
const RENDER_PHASES = {
  queued: ["queued", "live", "cancelled", "cleared"],
  live: ["live", "done", "failed", "cancelled", "cleared"],
  done: ["done", "live", "failed", "cancelled", "cleared"],
  failed: ["failed", "live", "done", "cancelled", "cleared"],
  cancelled: ["cancelled", "cleared"],
  cleared: ["cleared", "cancelled"],
};
const RAMPS = { grayscale: 0, ndvi: 1, viridis: 2, magma: 3 }; // the continuous ramps
const SCALAR = { sources: ["https://example.com/a.tif"], formula: "elev", env: { elev: 0 }, width: 16, height: 16 };
const TRUE_COLOR = {
  sources: ["https://example.com/r.tif", "https://example.com/g.tif", "https://example.com/b.tif"],
  rgb: ["r", "g", "b"], env: { r: 0, g: 1, b: 2 }, width: 16, height: 16,
};
const CLIENT_BOUNDS = [[0, 0, 100, 100], [50, 0, 150, 100], [0, 50, 100, 150]];

/** The style fields a render message must carry for a partial style object (`ramp` normalized). */
function styleFields(style) {
  const out = {};
  if (style.ramp !== undefined) { out.rampKind = RAMPS[style.ramp]; out.discrete = false; }
  for (const k of ["vmin", "vmax", "resample", "gamma"]) if (style[k] !== undefined) out[k] = style[k];
  return out;
}

/** Scripted worker: answers each post with the reports a real worker could send, in a bag the
 *  fuzzer delivers in any order (and may strip the render stamp from). */
class ClientWorkerSim {
  constructor(rng, cfg) {
    this.rng = rng;
    this.cfg = cfg;
    this.posted = [];
    this.wire = [];
    this.renders = new Map(); // viewportId -> render message
    this.latest = 0;
    this.fellBack = new Set();
    this.terminated = false;
    this.onmessage = null;
    this.onerror = null;
  }
  terminate() { this.terminated = true; }
  emit(data) { this.onmessage?.({ data }); }
  postMessage(msg) {
    this.posted.push(msg);
    const r = this.rng, out = this.wire;
    if (CLIENT_RENDER_TYPES.has(msg.type)) return this.onRender(msg);
    if (msg.type === "nativeStyle") {
      const applied = !this.fellBack.has(this.latest) && !r.chance(0.05);
      out.push({ type: "nativeStyled", seq: msg.seq, applied, bins: [4, 3, 2, 1],
        ...(this.latest && !r.chance(0.1) ? { viewportId: this.latest } : {}) });
    } else if (msg.type === "probe") {
      const fate = r.next();
      if (fate < 0.7) out.push({ type: "probed", seq: msg.seq, sources: msg.sources, bounds: [[0, 0, 10, 10, 64, 64]], bytesMeta: 1, httpGets: 1 });
      else if (fate < 0.85) out.push({ type: "probeError", seq: msg.seq, message: "HTTP 404", ...(r.chance(0.5) ? { superseded: true } : {}) });
    } else if (msg.type === "cancel") {
      out.push({ type: "cancelled", cleared: Boolean(msg.clear) });
    }
  }
  onRender(msg) {
    const v = msg.viewportId, r = this.rng, out = this.wire, cfg = this.cfg;
    this.renders.set(v, msg);
    this.latest = v;
    const native = msg.type !== "viewport3857";
    const progress = () => out.push({ type: "progress", viewportId: v, bytesIn: r.int(1000) });
    const paint = (n) => { for (let i = 0; i < n; i++) out.push({ type: "firstPaint", viewportId: v, ms: i }); };
    const done = () => out.push({ type: "done", viewportId: v,
      ...(native && !this.fellBack.has(v) ? { sketch: { valid: true, p2: 1, p98: 9, bins: [1, 2, 3, 4] }, rampColors: [] } : {}) });
    if (native) out.push({ type: "nativeView", viewportId: v });
    progress();
    if (native && r.chance(0.2)) out.push({ type: "provisionalStretch", viewportId: v, p02: 1, p98: 9 });
    const fate = r.next();
    if (native && fate < cfg.fallbackRate) {
      const scope = cfg.queryOnly ? "query" : r.pick(["query", "device", undefined]);
      this.fellBack.add(v);
      out.push({ type: "fallback", viewportId: v, reason: "GPU budget", ...(scope ? { scope } : {}) });
      progress(); paint(1); done();
    } else if (fate < cfg.fallbackRate + 0.1) {
      paint(r.int(2));
      out.push({ type: "error", viewportId: v, message: "decode failed" });
      if (r.chance(0.4)) { progress(); paint(1); done(); } // the worker replays it (tab shown, context restored)
    } else if (fate < cfg.fallbackRate + 0.16) {
      paint(r.int(2)); // stalls: no terminal report
    } else {
      paint(1 + r.int(2)); // a duplicate first paint must not surface twice
      progress(); done();
      if (r.chance(0.25)) { progress(); paint(1); done(); } // replay of the completed render
    }
  }
}

async function runClient(seed, steps, { t, ctx }) {
  const rng = prng(seed);
  const timers = virtualTimers(t);
  const cfg = { queryOnly: rng.chance(0.5), fallbackRate: rng.pick([0.1, 0.25, 0.5]) };
  const worker = new ClientWorkerSim(rng, cfg);
  const client = new RastergeistClient({ workerFactory: () => worker, debounceMs: 20 });
  const { check } = ctx;

  // ---- the model: only what the test itself did or saw
  const model = {
    cancelled: new Set(), // render ids closed by cancel()
    paints: new Map(), // render id -> firstPaint events surfaced
    doneIds: new Set(), errorIds: new Set(), sketchIds: new Set(),
    events: 0,
    pend: null, // { rec, explicit, patch } of the scheduled render that is waiting
    scheduled: [], probes: [],
    deviceFallback: false,
  };
  for (const ev of CLIENT_EVENTS) {
    client.on(ev, (m) => {
      model.events++;
      const id = client.renderId;
      if (ev === "error" && m?.viewportId === id) model.errorIds.add(id);
      if (!FENCED_EVENTS.includes(ev)) return;
      if (model.cancelled.has(id)) ctx.defer(`"${ev}" surfaced for render ${id} after cancel()`);
      if (id !== 0 && !worker.renders.has(id)) ctx.defer(`"${ev}" surfaced for render ${id}, which was never posted`);
      if (m?.viewportId !== undefined && m.viewportId !== id) ctx.defer(`"${ev}" of render ${m.viewportId} surfaced while render ${id} is the latest`);
      if (ev === "sketch" && m?.viewportId !== id) ctx.defer(`"sketch" is not stamped with the latest render ${id}`);
      if (ev === "firstPaint") {
        const n = (model.paints.get(id) ?? 0) + 1;
        model.paints.set(id, n);
        if (n > 1) ctx.defer(`render ${id} surfaced ${n} firstPaint events`);
      }
      if (ev === "done") model.doneIds.add(id);
      if (ev === "sketch") model.sketchIds.add(id);
    });
  }

  const initPromise = client.init({});
  initPromise.catch(() => {});
  if (!rng.chance(0.4)) worker.emit({ type: "ready", renderer: "webgl2" });
  else note(ctx, "preReadyRuns");

  const snap = () => ({ id: client._render.id, phase: client._render.phase, painted: client._render.painted });
  let prev = snap();

  /** Invariants that hold after every action. */
  const audit = async () => {
    await microtasks();
    ctx.flushDeferred();
    const r = client._render, cur = snap();
    check(r.phase in RENDER_PHASES, `unknown render phase "${r.phase}"`);
    check(client.renderId === r.id, "renderId is not the latest render's id");
    if (cur.id !== prev.id) {
      check(cur.id === prev.id + 1, `render id jumped ${prev.id} -> ${cur.id}`);
      check(cur.phase === (client.ready ? "live" : "queued"), `new render ${cur.id} began in phase "${cur.phase}" (ready=${client.ready})`);
    } else {
      check(RENDER_PHASES[prev.phase].includes(cur.phase), `illegal phase move ${prev.phase} -> ${cur.phase} for render ${cur.id}`);
      check(!prev.painted || cur.painted, `render ${cur.id} forgot its first paint`);
    }
    const closed = cur.phase === "cancelled" || cur.phase === "cleared";
    check(closed === model.cancelled.has(cur.id), `render ${cur.id} is "${cur.phase}" but cancel() ${model.cancelled.has(cur.id) ? "closed" : "never closed"} it`);
    check(cur.painted === ((model.paints.get(cur.id) ?? 0) === 1), `render ${cur.id} painted=${cur.painted} with ${model.paints.get(cur.id) ?? 0} firstPaint events`);
    if (cur.phase === "done") check(model.doneIds.has(cur.id), `render ${cur.id} is "done" without a done event`);
    if (cur.phase === "failed") check(model.errorIds.has(cur.id), `render ${cur.id} is "failed" without an error for it`);
    if (cur.phase === "cleared") check(client.sketch === null, "a cleared render kept its sketch");
    if (client.sketch !== null) check(model.sketchIds.has(cur.id), `sketch held without a sketch event for render ${cur.id}`);
    if (client.ready) {
      check(client._queued === null && cur.phase !== "queued", "a render is still queued after ready");
      if (cur.id > 0 && !closed) check(worker.renders.has(cur.id), `render ${cur.id} was never posted`);
    } else if (cur.id > 0 && !closed) {
      check(cur.phase === "queued" && client._queued?.viewportId === cur.id, `pre-ready render ${cur.id} is "${cur.phase}", not queued`);
    }
    check(client.renderPending === (client._pending !== null), "renderPending disagrees with the pending render");
    // A query-scoped fallback (the only kind this run's worker reports) never latches the mode.
    if (!model.deviceFallback) {
      check(client._mode === "native", `client mode latched "${client._mode}" without a device-wide fallback`);
      const bad = [...worker.renders.values()].find((m) => m.type === "viewport3857");
      check(!bad, () => `render ${bad.viewportId} was posted in patches mode without a device-wide fallback`);
    }
    // Scheduled renders: at most one waits; every other promise has settled cleanly.
    for (const rec of model.scheduled) {
      if (model.pend?.rec === rec && client._pending) continue;
      check(rec.settled, "a flushed scheduleRender() promise never settled");
      check(!rec.rejected, "a scheduleRender() promise rejected");
      check(["submitted", "deduped", "queued", "skipped", "cancelled"].includes(rec.value?.status) && Number.isInteger(rec.value.renderId),
        () => `scheduleRender() settled with ${JSON.stringify(rec.value)}`);
      if (rec.value.status === "submitted") check(worker.renders.has(rec.value.renderId), "a \"submitted\" result names a render that was never posted");
    }
    if (!client._pending) model.pend = null;
    prev = cur;
  };

  /** The render message produced since the marks taken before an action (posted, or queued pre-ready). */
  const produced = (postedBefore, queuedBefore) => {
    const posted = worker.posted.slice(postedBefore).find((m) => CLIENT_RENDER_TYPES.has(m.type));
    return posted ?? (client._queued && client._queued !== queuedBefore ? client._queued : null);
  };

  /** A scheduled render's own style keys survive every native setStyle() that did not touch them. */
  const checkPendingStyle = (msg, pend, how, report = (message) => ctx.fail(message)) => {
    const scalar = !msg.rgbIrBytes;
    note(ctx, "pendingStyleChecks");
    for (const [k, v] of Object.entries(pend.explicit)) {
      if (k in pend.patch || (k === "gamma" && scalar)) continue;
      if (!Object.is(msg[k], v)) return report(`${how}: the scheduled render's own ${k}=${v} was overwritten (render ${msg.viewportId} carries ${k}=${msg[k]})`);
    }
    for (const [k, v] of Object.entries(pend.patch)) {
      if (k === "gamma" && scalar) continue;
      if (!Object.is(msg[k], v)) return report(`${how}: native setStyle() ${k}=${v} was lost (render ${msg.viewportId} carries ${k}=${msg[k]})`);
    }
  };

  /** Run an action that may fire the waiting scheduled render through its timer or a flush. */
  const firing = (how, action) => {
    const pendObj = client._pending, pend = model.pend, postedBefore = worker.posted.length, queuedBefore = client._queued;
    action();
    if (!pendObj || client._pending === pendObj || !pend) return;
    const msg = produced(postedBefore, queuedBefore);
    if (msg) checkPendingStyle(msg, pend, how);
  };

  const randomStyle = (rgb) => {
    const style = {};
    const keys = rgb ? ["vmin", "vmax", "resample", "gamma", "ramp"] : ["vmin", "vmax", "resample", "ramp"];
    for (const k of keys) {
      if (!rng.chance(0.3)) continue;
      style[k] = k === "ramp" ? rng.pick(Object.keys(RAMPS)) : k === "resample" ? rng.int(2) : k === "gamma" ? rng.pick([0.8, 1, 1.4]) : rng.int(8);
    }
    return style;
  };
  const randomOpts = () => {
    const rgb = rng.chance(0.2);
    return { ...(rgb ? TRUE_COLOR : SCALAR), bounds: rng.pick(CLIENT_BOUNDS), ...(rng.chance(0.5) ? randomStyle(rgb) : {}) };
  };
  const describe = (o) => JSON.stringify(o, (k, v) => (k === "sources" || k === "env" || k === "formula" || k === "width" || k === "height" ? undefined : v));

  const deliver = (m, how = "deliver") => {
    ctx.log(`${how} ${describe(m)}`);
    const before = { id: client.renderId, phase: client._render.phase, painted: client._render.painted, latch: client._mode,
      mode: client.mode, saved: client.lastRenderOpts?.mode, events: model.events };
    const stamped = m.viewportId !== undefined;
    const stale = stamped && m.viewportId !== before.id;
    if (m.type === "fallback" && m.scope !== "query") model.deviceFallback = true;
    firing(how, () => worker.emit(m));
    if (RENDER_SCOPED_TYPES.has(m.type) && stale) {
      check(model.events === before.events, `a ${m.type} of superseded render ${m.viewportId} surfaced an event`);
      check(client.renderId === before.id && client._render.phase === before.phase && client._render.painted === before.painted &&
        client._mode === before.latch && client.mode === before.mode, `a ${m.type} of superseded render ${m.viewportId} changed the latest render`);
      return;
    }
    if (m.type !== "fallback") return;
    if (m.scope === "query") {
      note(ctx, "queryFallbacks");
      check(client._mode === before.latch, `a query-scoped fallback latched client mode "${client._mode}" (was "${before.latch}")`);
      check(client.lastRenderOpts?.mode === before.saved, `a query-scoped fallback rewrote lastRenderOpts.mode to "${client.lastRenderOpts?.mode}"`);
    } else {
      note(ctx, "deviceFallbacks");
      check(client._mode === "patches", "a device-wide fallback did not latch patches mode");
    }
    if (client.renderId === before.id) check(client.mode === "patches", "the fallen-back render does not report patches mode");
  };

  const OPS = [
    [9, "render"], [9, "schedule"], [9, "setStyle"], [5, "cancel"], [3, "probe"], [2, "clearCache"], [3, "flush"],
    [1, "cancelPending"], [1, "invalidate"], [30, "deliver"], [10, "tick"], [4, "chaos"], [5, "ready"],
  ];

  for (ctx.step = 1; ctx.step <= steps; ctx.step++) {
    let op = rng.weighted(OPS);
    if (op === "ready" && client.ready) op = "deliver";
    if (op === "deliver" && !worker.wire.length) op = "tick";
    ctx.op(op);
    const pendObj = client._pending, pendRec = model.pend?.rec;
    switch (op) {
      case "render": {
        const opts = randomOpts(), dedup = rng.chance(0.4), force = rng.chance(0.3);
        ctx.log(`${dedup ? "requestRender" : "render"}(${describe(opts)}${dedup && force ? ", force" : ""})`);
        const result = dedup ? client.requestRender({ ...opts, ...(force ? { force: true } : {}) }) : client.render(opts);
        if (!dedup) check(result === client.ready, `render() returned ${result} with ready=${client.ready}`);
        break;
      }
      case "schedule": {
        const opts = randomOpts();
        const how = rng.weighted([[5, { delayMs: rng.range(0, 40) }], [2, { frame: true }], [2, { delayMs: rng.range(0, 40), force: true }], [2, undefined]]);
        const arg = rng.weighted([[6, "opts"], [2, "factory"], [1, "skip"]]);
        ctx.log(`scheduleRender(${arg === "skip" ? "() => null" : describe(opts)}, ${JSON.stringify(how)})`);
        const promise = client.scheduleRender(arg === "opts" ? opts : arg === "factory" ? () => opts : () => null, how);
        if (pendObj && pendRec) {
          check(promise === pendRec.promise, "a coalesced scheduleRender() returned a different promise");
          model.pend = { rec: pendRec, explicit: arg === "skip" ? {} : styleFields(opts), patch: {} };
        } else {
          const rec = { promise, settled: false, rejected: false, value: null };
          promise.then((v) => { rec.settled = true; rec.value = v; }, () => { rec.settled = rec.rejected = true; });
          model.scheduled.push(rec);
          model.pend = { rec, explicit: arg === "skip" ? {} : styleFields(opts), patch: {} };
        }
        break;
      }
      case "setStyle": {
        const style = randomStyle(client.rgb);
        if (!Object.keys(style).length) style.vmin = rng.int(8);
        const fields = styleFields(style);
        const native = client.mode === "native";
        const restretch = client.rgb && ["vmin", "vmax", "gamma"].some((k) => k in fields && fields[k] !== client.lastStyle[k]);
        const postedBefore = worker.posted.length, queuedBefore = client._queued, pend = model.pend;
        ctx.log(`setStyle(${JSON.stringify(style)}) [${native ? "native" : "patches"}${client.rgb ? " rgb" : ""}${restretch ? " restretch" : ""}${client.ready ? "" : " pre-ready"}]`);
        client.setStyle(style);
        if (pendObj && pend && native && !restretch) {
          // A GPU restyle: the waiting render keeps its own keys and takes only the ones restyled.
          Object.assign(pend.patch, fields);
          note(ctx, "nativeRestylesWhilePending");
          if (client._pending !== pendObj) {
            const msg = produced(postedBefore, queuedBefore);
            // Only reachable before `ready` (the queued render is rebuilt with the new style).
            check(!client.ready, "a native setStyle() ran the pending render after ready");
            if (msg) checkPendingStyle(msg, pend, `native setStyle(${JSON.stringify(style)}) before ready ran the pending render`);
          }
        }
        break;
      }
      case "cancel": {
        const clear = rng.chance(0.4);
        ctx.log(`cancel(${clear ? "{ clear: true }" : ""})`);
        model.cancelled.add(client.renderId);
        client.cancel(clear ? { clear: true } : {});
        check(client._lastKey === null && client._queued === null && client._pending === null, "cancel() left a dedup key, queued or pending render behind");
        if (clear) check(client.sketch === null, "cancel({ clear: true }) kept the sketch");
        await microtasks();
        if (pendRec && pendObj) check(pendRec.value?.status === "cancelled", () => `cancel() settled the pending render as ${JSON.stringify(pendRec.value)}`);
        break;
      }
      case "probe": {
        const timeoutMs = rng.pick([10, 40, 20000]);
        ctx.log(`probe({ timeoutMs: ${timeoutMs} })`);
        const rec = { settled: false };
        client.probe(["https://example.com/a.tif"], { timeoutMs }).then(() => { rec.settled = true; }, () => { rec.settled = true; });
        model.probes.push(rec);
        if (client.ready) {
          await microtasks();
          if (pendRec && pendObj) check(pendRec.value?.status === "cancelled", "probe() did not cancel the pending render");
        }
        break;
      }
      case "clearCache":
        ctx.log("clearCache()");
        client.clearCache();
        break;
      case "flush":
        ctx.log("flushPendingRender()");
        firing("flushPendingRender()", () => {
          check(client.flushPendingRender() === Boolean(pendObj), "flushPendingRender() misreported whether a render was pending");
        });
        break;
      case "cancelPending":
        ctx.log("cancelPendingRender()");
        client.cancelPendingRender();
        await microtasks();
        if (pendRec && pendObj) check(pendRec.value?.status === "cancelled", "cancelPendingRender() did not resolve \"cancelled\"");
        break;
      case "invalidate":
        ctx.log("invalidateRender()");
        client.invalidateRender();
        break;
      case "ready":
        deliver({ type: "ready", renderer: "webgl2" });
        break;
      case "deliver": {
        // Any order: the head half of the time, anything in flight otherwise.
        const i = rng.chance(0.5) ? 0 : rng.int(worker.wire.length);
        const [m] = worker.wire.splice(i, 1);
        // Some hosts drive the worker directly and report unstamped: taken as the latest render's.
        if (m.viewportId !== undefined && m.type !== "error" && m.type !== "nativeView" && rng.chance(0.06)) delete m.viewportId;
        deliver(m);
        break;
      }
      case "tick": {
        const ms = rng.range(1, 40);
        ctx.log(`tick(${ms})`);
        for (let i = 0; i < ms; i++) firing("the debounce timer", () => timers.tick(1));
        break;
      }
      case "chaos": {
        // A report for the latest, a superseded or a future render that no render asked for.
        const type = rng.pick(["progress", "firstPaint", "done", "provisionalStretch"]);
        const viewportId = rng.pick([undefined, client.renderId, client.renderId - 1, client.renderId + 1]);
        deliver({ type, ...(viewportId === undefined ? {} : { viewportId }) }, "chaos");
        break;
      }
    }
    await audit();
  }

  // ---- wind down: everything still in flight arrives, in any order, and every promise settles
  ctx.step = steps + 1;
  while (worker.wire.length) {
    deliver(worker.wire.splice(rng.int(worker.wire.length), 1)[0], "drain");
    await audit();
  }
  ctx.log("final cancel()");
  model.cancelled.add(client.renderId);
  client.cancel();
  for (const type of FENCED_EVENTS.filter((e) => e !== "sketch")) {
    deliver({ type, viewportId: client.renderId }, "after-cancel");
    deliver({ type }, "after-cancel");
  }
  await audit();
  firing("the debounce timer", () => timers.tick(30000));
  await audit();
  ctx.log("dispose()");
  client.dispose();
  const events = model.events;
  worker.onmessage?.({ data: { type: "done", viewportId: client.renderId } });
  await microtasks();
  check(model.events === events, "an event surfaced after dispose()");
  check(worker.terminated, "dispose() left the worker running");
  check(model.scheduled.every((r) => r.settled && !r.rejected), "a scheduleRender() promise was left unsettled by dispose()");
  check(model.probes.every((r) => r.settled), "a probe() promise was left unsettled by dispose()");
}

// ==========================================================================================
// 2. RastergeistLayer: lifecycle transitions, plan status, series tombstones, in-flight
// ==========================================================================================

// A copy of the layer's lifecycle table: a change to the table must be made here as well.
const LAYER_TRANSITIONS = {
  detached: ["starting"],
  starting: ["ready", "starting-lost", "failed", "removed"],
  ready: ["ready-lost", "failed", "removed"],
  failed: ["failed-lost"],
  removed: ["removed-lost", "failed"],
  "starting-lost": ["starting", "ready-lost", "failed-lost", "removed-lost"],
  "ready-lost": ["ready", "failed-lost", "removed-lost"],
  "failed-lost": ["failed"],
  "removed-lost": ["failed-lost"],
};
const PLAN_STATUS = ["posted", "viewed", "done", "failed"];
const LAYER_VIEW = { lng: 10.5, lat: 45.25, zoom: 14 };
const LAYER_URLS = ["https://example.test/dem.tif", "https://example.test/slope.tif", "https://example.test/aspect.tif"];
const PLAN_DELAY = 20, PLAN_MAX_WAIT = 60;
const isPlan = (m) => m.type === "nativeTiles3857" || m.type === "nativeMosaic3857";

/**
 * The relay worker as the layer sees it: one inbox handled in order, one ordered outbox, one
 * active run. A new render replaces the run; so does a fetching series, which ends without the
 * render resuming (the layer must plan again). A suspended relay records the query only.
 */
class LayerWorkerSim {
  constructor(worker, rng, cfg) {
    this.worker = worker;
    this.rng = rng;
    this.cfg = cfg;
    this.cursor = 0;
    this.outbox = [];
    this.active = null;
    this.replay = null;
    this.suspended = false;
    this.lastTerminal = 0; // viewportId of the last render that reported done or error
    this.lost = 0; // viewportId of a render retired for a series the engine then refused
  }
  hasWork() { return this.cursor < this.worker.posted.length || this.active !== null; }
  step() {
    if (!this.hasWork()) return false;
    if (this.cursor < this.worker.posted.length && (!this.active || this.rng.chance(0.6))) this.process(this.worker.posted[this.cursor++]);
    else this.advance();
    return true;
  }
  end() {
    if (this.active?.kind === "series") this.outbox.push({ type: "seriesError", seq: this.active.seq, message: "Series superseded" });
    this.active = null;
  }
  process(m) {
    const r = this.rng, out = this.outbox;
    if (isPlan(m)) {
      this.replay = m;
      if (this.suspended) return;
      this.end();
      this.lost = 0;
      this.active = { kind: "render", id: m.viewportId, stage: 0 };
    } else if (m.type === "inspectSeries") {
      if (this.suspended) return void out.push({ type: "seriesError", seq: m.seq, message: "WebGL context lost" });
      if (!m.fetch || r.chance(0.2)) {
        // Answered from the warm cache: the render keeps running.
        if (r.chance(0.5)) out.push({ type: "seriesSample", seq: m.seq, sample: { scene: 0 } });
        return void out.push({ type: "inspectedSeries", seq: m.seq, result: { samples: [] } });
      }
      const retired = this.active?.kind === "render" ? this.active.id : 0;
      this.end();
      if (r.chance(this.cfg.refusalRate)) {
        // worker.js probe(): replaceRun() retires the render, then the engine refuses the series.
        // Only `seriesError` is reported (no `seriesStarted`), and nothing restarts the render.
        if (retired) this.lost = retired;
        return void out.push({ type: "seriesError", seq: m.seq, message: "injected submit failure" });
      }
      this.active = { kind: "series", seq: m.seq };
      out.push({ type: "seriesStarted", seq: m.seq });
    } else if (m.type === "cancelSeries") {
      if (this.active?.kind === "series" && this.active.seq === m.seq) {
        this.active = null;
        out.push({ type: "seriesError", seq: m.seq, message: "Series cancelled" });
      }
    } else if (m.type === "relaySuspend") {
      this.suspended = true;
      this.end();
    } else if (m.type === "relayResync") {
      this.end();
      this.suspended = false;
      if (m.resubmit !== false && this.replay) {
        this.lost = 0;
        this.active = { kind: "render", id: this.replay.viewportId, stage: 0 };
      }
    } else if (m.type === "nativeStyle") {
      out.push({ type: "nativeStyled", applied: true, ...(this.replay ? { viewportId: this.replay.viewportId } : {}) });
    }
  }
  advance() {
    const a = this.active, r = this.rng, out = this.outbox;
    if (a.kind === "render") {
      const stage = a.stage++;
      if (stage === 0) out.push({ type: "nativeView", viewportId: a.id, rowStreaming: true });
      else if (stage === 1) out.push({ type: "progress", viewportId: a.id, bytesIn: 10, httpGets: 1 });
      else {
        this.active = null;
        this.lastTerminal = a.id;
        if (r.chance(this.cfg.errorRate)) out.push({ type: "error", viewportId: a.id, message: "Native mosaic unavailable: budget" });
        else out.push({ type: "done", viewportId: a.id, totalBytesIn: 10, httpGets: 1, elapsedMs: 5 });
      }
    } else if (r.chance(0.4)) {
      out.push({ type: "seriesSample", seq: a.seq, sample: { scene: 0 } });
    } else {
      this.active = null;
      if (r.chance(0.8)) out.push({ type: "inspectedSeries", seq: a.seq, result: { samples: [] } });
      else out.push({ type: "seriesError", seq: a.seq, message: "HTTP 503" });
    }
  }
}

async function runLayer(seed, steps, { t, ctx, clock }) {
  const rng = prng(seed);
  const timers = virtualTimers(t);
  const { check } = ctx;
  clock.now = 1000;
  const tick = (ms) => { clock.now += ms; timers.tick(ms); };

  const gl = new MockWebGL2({});
  const map = new FakeMap({ zoom: LAYER_VIEW.zoom });
  map.gl = gl;
  map.layers.push("cog");
  const workers = [];
  const layer = new RastergeistLayer({
    id: "cog", url: LAYER_URLS[0], range: [0, 4000], planDelayMs: PLAN_DELAY, planMaxWaitMs: PLAN_MAX_WAIT,
    workerFactory: (url) => { const w = new FakeWorker(url); workers.push(w); return w; },
  });
  layer.on("error", () => {});

  // Every write of the lifecycle state, hop by hop (`onAdd` starts over from "detached").
  let state = layer._state;
  Object.defineProperty(layer, "_state", {
    configurable: true,
    get: () => state,
    set(next) {
      if (next !== state && next !== "detached" && !LAYER_TRANSITIONS[state]?.includes(next)) {
        ctx.defer(`layer transition ${state} -> ${next} is outside LAYER_TRANSITIONS`);
      }
      if (next !== state) note(ctx, `hop:${state}>${next}`);
      state = next;
    },
  });

  layer.onAdd(map, gl);
  let worker = workers[0];
  const cfg = { errorRate: rng.pick([0.15, 0.4]), refusalRate: rng.pick([0, 0, 0.25]) };
  let sim = new LayerWorkerSim(worker, rng, cfg);
  sim.outbox.push({ type: "ready", renderer: "relay" });

  const model = { sourceRev: 0, lastPlanId: 0, planSource: new Map(), seen: 0, series: [], plans: 0 };
  let view = { ...LAYER_VIEW, pitch: 0, bearing: 0 };
  const width = gl.drawingBufferWidth, height = gl.drawingBufferHeight;
  const matrixOf = (v) => maplibreMatrix({ ...v, width, height });
  const pxToLng = (px) => px * 360 / matrixOf(view).worldSize;
  const isCurrent = (id) => id === model.lastPlanId && model.planSource.get(id) === model.sourceRev;

  /** Note the plans posted since the last look; returns how many. */
  const observePlans = () => {
    let posted = 0;
    for (; model.seen < worker.posted.length; model.seen++) {
      const m = worker.posted[model.seen];
      if (!isPlan(m)) continue;
      check(m.viewportId === model.lastPlanId + 1, `plan ids are not consecutive: ${model.lastPlanId} then ${m.viewportId}`);
      model.lastPlanId = m.viewportId;
      model.planSource.set(m.viewportId, model.sourceRev);
      model.plans++;
      posted++;
    }
    return posted;
  };

  const audit = async () => {
    await microtasks(8);
    ctx.flushDeferred();
    const posted = observePlans();
    const plan = layer._lastPlan;
    check(plan === null || PLAN_STATUS.includes(plan.status), () => `unknown plan status "${plan.status}"`);
    check(layer._viewportId === model.lastPlanId, `layer viewportId ${layer._viewportId} but the last posted plan is ${model.lastPlanId}`);
    if (posted) check(plan?.status === "posted" && layer._t.inFlight === true, () => `a newly posted plan is "${plan?.status}" inFlight=${layer._t.inFlight}`);
    const fetching = model.series.filter((s) => s.fetch && !s.settled).length;
    check(layer._pendingFetchingSeries === fetching, `_pendingFetchingSeries=${layer._pendingFetchingSeries} with ${fetching} fetching series outstanding`);
    if (state === "failed" || state === "failed-lost") {
      check(layer._t.inFlight === false, "a failed layer is still in flight");
      check(layer._waiters.size === 0, "a failed layer kept waiters");
    }
    return posted;
  };

  const deliver = (m) => {
    ctx.log(`deliver ${JSON.stringify(m)}`);
    observePlans();
    const before = { status: layer._lastPlan?.status, inFlight: layer._t.inFlight, pending: layer._pendingFetchingSeries, seen: worker.posted.length };
    const current = m.viewportId !== undefined && isCurrent(m.viewportId);
    const waiter = m.seq !== undefined ? layer._waiters.get(m.seq) : null;
    const tomb = waiter?.tombstone ? { ...waiter } : null;
    const live = tomb !== null && tomb.viewportId === layer._viewportId && tomb.sourceRev === layer._sourceRev;
    worker.emit(m);
    const after = { status: layer._lastPlan?.status, inFlight: layer._t.inFlight };
    const planned = worker.posted.slice(before.seen).some(isPlan);
    const unchanged = () => check(after.status === before.status && after.inFlight === before.inFlight,
      `a ${m.type} of superseded plan ${m.viewportId} moved the latest plan (${before.status}/${before.inFlight} -> ${after.status}/${after.inFlight})`);
    if (m.type === "done" || (m.type === "error" && m.viewportId !== undefined)) {
      if (!current) return unchanged();
      check(after.inFlight === false, `_t.inFlight is stuck after the terminal ${m.type} of plan ${m.viewportId}`);
      // (No plan record: a series recovery dropped it while the context was lost; the restore re-plans.)
      check(after.status === (before.status === undefined ? undefined : m.type === "done" ? "done" : "failed"), `plan ${m.viewportId} is "${after.status}" after its ${m.type}`);
      note(ctx, m.type === "done" ? "plansDone" : "plansFailed");
    } else if (m.type === "nativeView") {
      if (!current) return unchanged();
      check(after.status === (before.status === undefined ? undefined : "viewed") && after.inFlight === true, `plan ${m.viewportId} is "${after.status}"/${after.inFlight} after nativeView`);
    } else if (tomb && m.type !== "seriesSample") {
      // A late reply to a fetching series that timed out before it was seen to start.
      note(ctx, "tombstoneReplies");
      check(!layer._waiters.has(m.seq), "a tombstone outlived the reply it was waiting for");
      if (before.pending > 0) {
        note(ctx, "tombstoneDeferred");
        check(!planned, `a tombstone's ${m.type} re-planned over ${before.pending} active fetching series`);
      } else if (live && state === "ready" && layer._matrix) {
        note(ctx, "tombstoneRecovered");
        check(planned, `a tombstone's ${m.type} did not restart the superseded plan`);
      }
      if (!live) check(!planned, "a tombstone of a replaced plan re-planned");
    }
  };

  const moveCamera = (kind) => {
    if (kind === "jitter") view = { ...view, lng: view.lng + pxToLng(rng.pick([-1, 1]) * (0.05 + rng.next() * 0.35)) };
    else if (kind === "pan") view = { ...view, lng: view.lng + pxToLng(rng.range(-40, 40) || 3), lat: view.lat + pxToLng(rng.range(-20, 20)) };
    else view = { ...view, lng: LAYER_VIEW.lng + rng.range(-5, 5) * 0.01, lat: LAYER_VIEW.lat + rng.range(-5, 5) * 0.01, pitch: rng.pick([0, 0, 30]), bearing: rng.pick([0, 0, 45]) };
  };

  const OPS = [
    [14, "camera"], [6, "frames"], [12, "tick"], [5, "setSource"], [9, "series"], [4, "contextLost"], [5, "contextRestored"],
    [22, "worker"], [26, "deliver"], [1, "workerError"],
  ];

  let nudge = false; // follow a failed plan with a sub-pixel camera move
  for (ctx.step = 1; ctx.step <= steps; ctx.step++) {
    let op = rng.weighted(OPS);
    if (nudge) op = "camera";
    if (op === "deliver" && !sim.outbox.length) op = "worker";
    if (op === "worker" && !sim.hasWork()) op = "tick";
    if (op === "contextLost" && gl.lost && !rng.chance(0.2)) op = "contextRestored";
    if (op === "contextRestored" && !gl.lost && !rng.chance(0.2)) op = "camera";
    ctx.op(op);
    switch (op) {
      case "camera": {
        const kind = nudge ? "jitter" : rng.weighted([[4, "jitter"], [4, "pan"], [1, "jump"]]);
        nudge = false;
        const failed = layer._lastPlan?.status === "failed" && state === "ready" && layer._matrix !== null;
        const plans = model.plans;
        moveCamera(kind);
        ctx.log(`camera ${kind} -> render(lng=${view.lng.toFixed(7)} lat=${view.lat.toFixed(5)} pitch=${view.pitch} bearing=${view.bearing})${failed ? " [plan failed]" : ""}`);
        layer.render(gl, matrixOf(view).matrix);
        if (failed) {
          // A failed plan covers nothing: any camera change plans again, however small.
          tick(PLAN_MAX_WAIT + PLAN_DELAY + 1);
          await audit();
          check(model.plans > plans, `a failed plan still covered the camera after a ${kind}: no new plan was posted`);
          note(ctx, "failedPlanRetries");
        }
        break;
      }
      case "frames": {
        const n = rng.range(1, 3);
        ctx.log(`render x${n} (same camera)`);
        for (let i = 0; i < n; i++) layer.render(gl, matrixOf(view).matrix);
        break;
      }
      case "tick": {
        const ms = rng.range(1, 80);
        ctx.log(`tick(${ms})`);
        tick(ms);
        break;
      }
      case "setSource": {
        const url = rng.pick(LAYER_URLS);
        ctx.log(`setSource(${url})`);
        model.sourceRev++;
        layer.setSource(rng.chance(0.5) ? { url } : { url, range: [0, rng.range(1, 9) * 1000] });
        break;
      }
      case "series": {
        const fetch = rng.chance(0.8), timeoutMs = rng.pick([3, 10, 25, 5000]);
        ctx.log(`inspectSeries({ fetch: ${fetch}, timeoutMs: ${timeoutMs} })`);
        const rec = { fetch, settled: false };
        layer.inspectSeries([view.lng, view.lat], ["https://t/one"], { fetch, timeoutMs })
          .then(() => { rec.settled = true; }, () => { rec.settled = true; });
        model.series.push(rec);
        break;
      }
      case "contextLost": {
        const again = state.endsWith("-lost"); // a repeated event is ignored
        ctx.log(`webglcontextlost${again ? " (again)" : ""}`);
        gl.loseContext();
        map.fire("webglcontextlost");
        if (!again) check(layer._t.inFlight === false, "a lost context left the plan in flight");
        break;
      }
      case "contextRestored":
        ctx.log("webglcontextrestored");
        gl.restoreContext();
        map.fire("webglcontextrestored");
        break;
      case "worker": {
        const n = rng.range(1, 3);
        ctx.log(`worker x${n}`);
        for (let i = 0; i < n; i++) sim.step();
        break;
      }
      case "deliver":
        deliver(sim.outbox.shift());
        nudge = layer._lastPlan?.status === "failed" && state === "ready" && rng.chance(0.5);
        break;
      case "workerError":
        // A worker-wide error names no plan: it fails none.
        sim.outbox.push({ type: "error", message: "restyle threw" });
        ctx.log("worker reports an unstamped error");
        break;
    }
    await audit();
  }

  // ---- endings
  ctx.step = steps + 1;
  const ending = rng.weighted([[7, "quiesce"], [2, "remove"], [1, "fatal"]]);
  ctx.op(`end:${ending}`);
  const afterTeardown = async (what) => {
    check(layer._waiters.size === 0, `${what} left waiters (or tombstones) behind`);
    check(worker.terminated, `${what} left the worker running`);
    await microtasks(8);
    check(model.series.every((s) => s.settled), `${what} left an inspectSeries() promise unsettled`);
    check(layer._pendingFetchingSeries === 0, `${what} left _pendingFetchingSeries=${layer._pendingFetchingSeries}`);
    tick(6000); // no timer of the dead layer may post to its terminated worker
    await microtasks(8);
    ctx.flushDeferred();
  };
  if (ending === "fatal") {
    ctx.log("worker reports a fatal error");
    worker.emit({ type: "error", message: "WASM trap", fatal: true });
    check(state === "failed" || state === "failed-lost", `a fatal error left the layer "${state}"`);
    check(layer._t.inFlight === false, "a fatal error left the plan in flight");
    await afterTeardown("a fatal error");
    return;
  }
  if (ending === "remove") {
    ctx.log("onRemove, then add again");
    layer.onRemove(map, gl);
    check(state === "removed" || state === "removed-lost", `onRemove left the layer "${state}"`);
    await afterTeardown("onRemove");
    if (gl.lost) {
      gl.restoreContext();
      map.fire("webglcontextrestored"); // MapLibre v5 path: the layer re-adds itself
    }
    if (!layer.map) layer.onAdd(map, gl);
    check(state === "starting", `a re-added layer is "${state}"`);
    worker = workers.at(-1);
    sim = new LayerWorkerSim(worker, rng, cfg);
    sim.outbox.push({ type: "ready", renderer: "relay" });
    Object.assign(model, { lastPlanId: 0, planSource: new Map(), seen: 0, series: [] });
  }

  // Quiescence: the context is back, the worker answers everything it was sent and time passes.
  ctx.log("quiesce");
  if (gl.lost) {
    gl.restoreContext();
    map.fire("webglcontextrestored");
  }
  layer.render(gl, matrixOf(view).matrix);
  for (let round = 0, quiet = 0; quiet < 2; round++) {
    check(round < 200, "the layer and its worker never came to rest");
    const posts = worker.posted.length;
    let moved = false;
    while (sim.step()) moved = true;
    while (sim.outbox.length) { deliver(sim.outbox.shift()); moved = true; await audit(); }
    tick(100);
    await audit();
    quiet = moved || worker.posted.length !== posts ? 0 : quiet + 1;
  }
  check(state === "ready", `the layer came to rest "${state}"`);
  check(model.series.every((s) => s.settled), "an inspectSeries() promise never settled");
  check(layer._pendingFetchingSeries === 0, `_pendingFetchingSeries=${layer._pendingFetchingSeries} at rest`);
  check(layer._waiters.size === 0, () => `waiters left at rest: ${JSON.stringify([...layer._waiters.values()].map((w) => (w.tombstone ? "tombstone" : "waiter")))}`);
  check(layer._interruptedBySeries === null, "a series interruption was never resolved");
  const atRest = layer._t.inFlight === false && layer._lastPlan !== null && ["done", "failed"].includes(layer._lastPlan.status) &&
    sim.lastTerminal === layer._viewportId && layer.getTelemetry().state === "idle";
  if (!atRest) {
    ctx.fail(`the latest plan ${layer._viewportId} came to rest "${layer._lastPlan?.status}" with inFlight=${layer._t.inFlight} and telemetry ` +
      `"${layer.getTelemetry().state}" (the worker last completed plan ${sim.lastTerminal}): a superseded render was never restarted`);
  }
  layer.onRemove(map, gl);
}

// ==========================================================================================
// 3. L2 byte cache: init FSM and backoff, publish/cancel outcomes, OPFS file ownership
// ==========================================================================================

const OP_TIMEOUT = 20, RETRY_MS = 8, RETRY_MAX_MS = 64, RESERVATION_TTL = 60000;
const INIT_NEXT = { uninit: ["opening"], opening: ["ready", "failed"], ready: ["uninit", "opening"], failed: ["opening"] };
const CACHE_URLS = ["https://example.org/a.tif", "https://example.org/b.tif", "https://example.org/c.tif"];
const cacheTag = (version) => `"v${version}"`;
/** The bytes of `url` at `version`: any hit must return exactly these. */
function cacheContent(u, version, start, length) {
  return Uint8Array.from({ length }, (_, i) => (Math.imul(start + i + 1, 31 + u * 7) + version * 101) & 255);
}

function compareKeys(a, b) {
  if (!Array.isArray(a)) return a < b ? -1 : a > b ? 1 : 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    const c = compareKeys(a[i], b[i]);
    if (c) return c;
  }
  return a.length - b.length;
}
const keyOf = (row, key) => (Array.isArray(key) ? key.map((k) => row[k]) : row[key]);

/**
 * In-memory IndexedDB + OPFS with injectable faults. Transactions run FIFO over a staged copy
 * and commit once their requests drain. `faults` (one-shot unless noted):
 *   open      [{ kind: "stall" | "late" | "error" | "blocked", ms }]  per open request, in order
 *   publish   { kind: "late" | "abort", ms }  the next transaction that publishes a segment:
 *             "late" commits and reports completion after `ms`; "abort" stalls `ms`, then aborts
 *   write     the same, for the next all-store write transaction of any kind
 *   read      { ms }  the next read-only transaction reports completion late
 *   opfsWrite { kind: "delay" | "fail", ms, at: "handle" | "close" }  the next segment file write
 *   opfsProbe the same for the next OPFS self-test file
 *   removeFail  number of segment file removals to fail
 * Nothing here uses wall-clock time: delays are virtual timers, commits are setImmediate turns.
 */
function fakeStorage({ ctx, sleep, now }) {
  let stores = {}, created = false, queue = Promise.resolve(), uuid = 0;
  const faults = { open: [], publish: null, write: null, read: null, opfsWrite: null, opfsProbe: null, removeFail: 0 };
  const files = new Map(), locks = new Map(), conns = [];
  const env = { faults, files, conns, busy: 0, sleeping: 0, opens: 0, removed: [], lateWrites: new Set(), ownerCancelled: new Set(), removeFailed: new Set(), sample: null,
    rows: (name) => [...(stores[name]?.rows.values() ?? [])] };
  const immediate = (fn) => { env.busy++; setImmediate(() => { env.busy--; fn(); }); };
  const pause = (ms) => { env.sleeping++; return sleep(ms).then(() => { env.sleeping--; }); };
  const take = (name) => { const f = faults[name]; faults[name] = null; return f; };
  const missing = () => { throw new DOMException("missing", "NotFoundError"); };
  const debug = (line) => { if (DEBUG) ctx.log(`      . ${line()}`); };
  const segmentStates = (from) => [...(from.segments?.rows.values() ?? [])].map((x) => `${x.segmentId}:${x.state}`).join(" ");

  function connection() {
    const conn = {
      closed: false, onversionchange: null, onclose: null,
      close() { conn.closed = true; },
      createObjectStore(name, { keyPath }) {
        const store = stores[name] = { keyPath, indexes: {}, rows: new Map() };
        return { createIndex(index, key) { store.indexes[index] = key; } };
      },
      transaction(names, mode = "readonly") {
        if (conn.closed) throw new DOMException("The database connection is closing", "InvalidStateError");
        env.sample?.();
        let copy, active = true, count = 0, publishes = false;
        // A transaction that only retires segments is a cancelReservation (a reserve adds a row, a
        // sweep reads the expiry index, a clear empties stores): note the ones answered in time.
        const createdAt = now(), retires = [];
        let other = false;
        const previous = queue;
        let release;
        queue = new Promise((resolve) => { release = resolve; });
        const start = previous.then(() => { copy = structuredClone(stores); });
        const settle = () => {
          if (!active || count) return;
          active = false;
          const fault = publishes && faults.publish ? take("publish")
            : mode === "readwrite" && names.length === 5 && faults.write ? take("write")
            : mode === "readonly" && faults.read ? { kind: "late", ...take("read") } : null;
          if (fault?.kind === "abort") {
            debug(() => `tx stalls ${fault.ms} ms, then aborts`);
            pause(fault.ms).then(() => { tx.error = new Error("injected transaction abort"); tx.onabort?.(); release(); });
            return;
          }
          if (mode === "readwrite" && segmentStates(copy) !== segmentStates(stores)) {
            debug(() => `commit${fault ? ` (reported ${fault.ms} ms late)` : ""}: segments ${segmentStates(copy) || "none"}`);
          }
          stores = copy;
          release();
          if (retires.length && !other && now() + (fault?.ms ?? 0) - createdAt <= OP_TIMEOUT - 2) {
            for (const id of retires) env.ownerCancelled.add(id);
          }
          if (fault?.kind === "late") pause(fault.ms).then(() => tx.oncomplete?.());
          else tx.oncomplete?.();
          env.sample?.();
        };
        function request(fn) {
          const req = {};
          count++;
          start.then(() => {
            if (!active) return;
            try {
              req.result = structuredClone(fn());
              req.onsuccess?.();
            } catch (e) {
              req.error = tx.error = e;
              req.onerror?.();
              tx.abort();
            }
            if (!--count) immediate(settle);
          });
          return req;
        }
        const tx = {
          error: null, oncomplete: null, onabort: null,
          abort() { if (active) { active = false; tx.onabort?.(); release(); } },
          objectStore(name) {
            assert.ok(names.includes(name));
            const store = () => copy[name];
            function query(index, arg) {
              const key = index ? store().indexes[index] : store().keyPath;
              return [...store().rows.values()].map((row) => ({ row, k: keyOf(row, key) }))
                .filter(({ k }) => arg === undefined || (arg?.lower !== undefined
                  ? compareKeys(k, arg.lower) >= (arg.lowerOpen ? 1 : 0) && compareKeys(k, arg.upper) <= 0 : compareKeys(k, arg) === 0))
                .sort((a, b) => compareKeys(a.k, b.k)).map((e) => e.row);
            }
            const reader = (index) => {
              if (index === "byExpiry") other = true;
              return {
                get: (key) => request(() => query(index, key)[0]),
                getAll: (key, n) => request(() => query(index, key).slice(0, n)),
                getAllKeys: (key) => request(() => query(index, key).map((r) => keyOf(r, store().keyPath))),
              };
            };
            const put = (row, unique) => request(() => {
              const key = JSON.stringify(keyOf(row, store().keyPath));
              if (unique && store().rows.has(key)) throw new Error("duplicate");
              if (name === "segments" && row.state === "published") publishes = true;
              if (name === "segments" && row.state === "retiring") retires.push(row.segmentId);
              if (name === "segments" && unique) other = true;
              store().rows.set(key, structuredClone(row));
            });
            function openCursor(key, direction) {
              const cursor = {};
              let rows;
              const next = () => {
                const req = request(() => {
                  if (!rows) {
                    rows = query(undefined, key);
                    if (direction === "prev") rows.reverse();
                  }
                  return rows.shift();
                });
                req.onsuccess = () => {
                  cursor.result = req.result && { value: req.result, continue: next };
                  cursor.onsuccess();
                };
              };
              next();
              return cursor;
            }
            return { ...reader(), openCursor, index: reader, add: (row) => put(row, true), put: (row) => put(row, false),
              clear: () => { other = true; return request(() => { store().rows.clear(); }); },
              delete: (key) => request(() => store().rows.delete(JSON.stringify(key))) };
          },
        };
        return tx;
      },
    };
    conns.push(conn);
    return conn;
  }

  env.IDBKeyRange = { bound: (lower, upper, lowerOpen) => ({ lower, upper, lowerOpen }) };
  env.indexedDB = {
    open(name, version) {
      assert.equal(name, "rastergeist-byte-cache");
      assert.equal(version, 1);
      env.opens++;
      env.sample?.();
      queueMicrotask(() => env.sample?.());
      const req = {}, fault = faults.open.shift();
      const succeed = () => {
        req.result = connection();
        if (!created) req.onupgradeneeded?.();
        created = true;
        req.onsuccess?.();
      };
      if (!fault) queueMicrotask(succeed);
      else if (fault.kind === "late") pause(fault.ms).then(succeed);
      else if (fault.kind === "error") queueMicrotask(() => { req.error = new Error("injected open error"); req.onerror?.(); });
      else if (fault.kind === "blocked") queueMicrotask(() => req.onblocked?.());
      return req; // "stall": the request never answers
    },
  };
  env.crypto = {
    randomUUID: () => `id-${String(++uuid).padStart(5, "0")}`,
    // The object key only has to be a stable function of the URL and revision.
    subtle: { digest: async (_, bytes) => {
      const out = new Uint8Array(32);
      bytes.forEach((b, i) => { out[i % 32] = (Math.imul(out[i % 32], 31) + b + i) & 255; });
      return out.buffer;
    } },
  };

  const dir = {
    async getFileHandle(id, { create } = {}) {
      env.sample?.();
      const probe = id.startsWith("probe-");
      let fault = null;
      if (create) {
        fault = take(probe ? "opfsProbe" : "opfsWrite");
        if (fault?.kind === "fail") throw new DOMException("full", "QuotaExceededError");
        if (fault?.kind === "delay" && fault.at !== "close") await pause(fault.ms);
        if (!files.has(id)) files.set(id, new Uint8Array());
      } else if (!files.has(id)) missing();
      return {
        async createWritable() {
          // An open writable stream holds the file's lock: removeEntry() is refused until it closes.
          let bytes = new Uint8Array();
          locks.set(id, (locks.get(id) ?? 0) + 1);
          const unlock = () => { if (locks.get(id) > 1) locks.set(id, locks.get(id) - 1); else locks.delete(id); };
          return {
            async write(data) { bytes = data.slice(); },
            async close() {
              if (fault?.kind === "delay" && fault.at === "close") await pause(fault.ms);
              debug(() => `opfs wrote ${id} (${bytes.length} bytes)`);
              files.set(id, bytes);
              // A segment file written after its segment row was removed: its writer must delete it.
              if (!id.startsWith("probe-") && !stores.segments?.rows.has(JSON.stringify(id))) env.lateWrites.add(id);
              unlock();
            },
            async abort() { unlock(); },
          };
        },
        async getFile() {
          const bytes = files.get(id);
          if (!bytes) missing();
          return { slice: (from, to) => ({ arrayBuffer: async () => bytes.slice(from, to).buffer }) };
        },
      };
    },
    async removeEntry(id) {
      env.sample?.();
      if (!id.startsWith("probe-")) {
        if (faults.removeFail > 0) {
          faults.removeFail--;
          env.removeFailed.add(id);
          throw new Error("injected remove failure");
        }
        // The ownership rule: a file is deleted only after its segment left "published".
        const segment = stores.segments?.rows.get(JSON.stringify(id));
        if (segment?.state === "published") ctx.defer(`OPFS file of published segment ${id} was deleted`);
      }
      debug(() => `opfs remove ${id}${locks.has(id) ? " (locked)" : files.has(id) ? "" : " (missing)"}`);
      if (locks.has(id)) throw new DOMException("the file is being written", "NoModificationAllowedError");
      if (!files.delete(id)) missing();
      env.removed.push(id);
    },
  };
  env.navigator = { connection: {}, storage: { async getDirectory() {
    return { async getDirectoryHandle(name) {
      assert.equal(name, "rastergeist-byte-cache-v1");
      return dir;
    } };
  } } };
  return env;
}

async function runCache(seed, steps, { t, ctx, clock }) {
  const rng = prng(seed);
  const timers = virtualTimers(t);
  const { check } = ctx;
  clock.now = 1_000_000;
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const env = fakeStorage({ ctx, sleep, now: () => clock.now });
  const mode = rng.pick(["auto", "auto", "auto", "idb"]);
  const cache = createByteCache({ mode, opTimeoutMs: OP_TIMEOUT, initRetryMs: RETRY_MS, initRetryMaxMs: RETRY_MAX_MS,
    maxBytes: 48, maxSegmentBytes: 16, maxSegmentRecords: 3, now: () => clock.now }, env);

  // ---- init FSM, sampled at every storage call and after every step
  let prev = cache.initState();
  check(prev.state === "uninit" && prev.failures === 0 && prev.retryAt === 0, "the cache does not start uninit");
  env.sample = () => {
    const s = cache.initState(), backend = cache.stats().backend;
    if (s.state !== prev.state || s.failures !== prev.failures || s.retryAt !== prev.retryAt) {
      const hop = `${prev.state}->${s.state}`;
      if (!(prev.state in INIT_NEXT) || !INIT_NEXT[prev.state].includes(s.state)) ctx.defer(`illegal init transition ${hop}`);
      if (prev.state === "failed" && clock.now < prev.retryAt) ctx.defer(`init retried at ${clock.now}, before retryAt ${prev.retryAt}`);
      if (s.state === "opening" && (s.failures !== (prev.state === "failed" ? prev.failures : 0) || s.retryAt !== 0)) {
        ctx.defer(`opening carries failures=${s.failures} retryAt=${s.retryAt} after ${JSON.stringify(prev)}`);
      }
      if (s.state === "failed") {
        const delay = Math.min(RETRY_MAX_MS, RETRY_MS * 2 ** (s.failures - 1));
        if (s.failures !== prev.failures + 1 || s.retryAt !== clock.now + delay) {
          ctx.defer(`init failed with ${JSON.stringify(s)} at ${clock.now} after ${JSON.stringify(prev)} (expected failures=${prev.failures + 1}, retryAt=${clock.now + delay})`);
        }
      }
      if ((s.state === "ready" || s.state === "uninit") && (s.failures !== 0 || s.retryAt !== 0)) ctx.defer(`${s.state} carries ${JSON.stringify(s)}`);
      note(ctx, `init:${hop}`);
    }
    if ((s.state === "uninit" || s.state === "failed") && backend !== "off") ctx.defer(`init is ${s.state} but the backend reads "${backend}"`);
    if (s.state === "ready" && backend === "off") ctx.defer("init is ready with the backend off");
    prev = s;
  };

  /** Committed-state invariants that hold at every instant. */
  const ownership = () => {
    for (const s of env.rows("segments")) {
      if (s.state !== "published") continue;
      if (s.backend === "opfs") {
        const file = env.files.get(s.segmentId);
        check(file !== undefined, `published OPFS segment ${s.segmentId} has no file`);
        check(file.length === s.bytes, `published OPFS segment ${s.segmentId} holds ${file.length} of ${s.bytes} bytes`);
      } else {
        check(env.rows("blobs").some((b) => b.segmentId === s.segmentId), `published IDB segment ${s.segmentId} has no blob`);
      }
    }
  };

  /** Everything queued in real event-loop turns has run; only virtual timers are left. */
  const drain = async () => {
    do { await new Promise((resolve) => setImmediate(resolve)); } while (env.busy > 0);
    env.sample();
    ctx.flushDeferred();
    ownership();
  };
  const tick = async (ms) => {
    for (let i = 0; i < ms; i++) {
      clock.now += 1;
      timers.tick(1);
      await drain();
    }
  };

  const tasks = [];
  const spawn = (name, promise) => {
    const task = { name, done: false, step: ctx.step };
    tasks.push(task);
    promise.then(() => { task.done = true; }, (error) => {
      task.done = true;
      ctx.defer(`${name} rejected: ${error?.stack ?? error}`);
    });
    return promise;
  };
  const span = (u, start, length, version) => ({ url: CACHE_URLS[u] ?? u, start: BigInt(start), end: BigInt(start + length), validator: cacheTag(version) });
  async function put(u, start, length, version, split) {
    const q = span(u, start, length, version);
    const writer = await cache.begin({ ...q, headers: { validator: q.validator, completeLength: 1000n } });
    if (!writer) return false;
    const bytes = cacheContent(u, version, start, length);
    writer.append(bytes.subarray(0, split));
    writer.append(bytes.subarray(split));
    await writer.commit();
    return true;
  }
  async function lookup(u, start, length, version) {
    const hit = await cache.lookup(span(u, start, length, version));
    if (!hit) return null;
    note(ctx, `hit:${hit.hitKind}`);
    const want = cacheContent(u, version, start, length);
    if (hit.bytes.length !== length || want.some((b, i) => hit.bytes[i] !== b)) {
      ctx.defer(`lookup of ${CACHE_URLS[u] ?? u} [${start}, ${start + length}) v${version} served wrong bytes (${hit.hitKind}, ${hit.backend})`);
    }
    if (hit.headers.validator !== cacheTag(version)) ctx.defer("a hit reports another validator");
    return hit;
  }
  /** Advance virtual time until `done()`; false if it takes longer than `maxMs`. */
  const pump = async (done, maxMs) => {
    for (let ms = 0; ; ms++) {
      await drain();
      if (done()) return true;
      if (ms >= maxMs) return false;
      await tick(1);
    }
  };
  const settled = () => tasks.every((task) => task.done) && env.sleeping === 0 && env.busy === 0;

  const versions = [1, 1, 1], written = [];
  const OPS = [
    [16, "put"], [16, "lookup"], [8, "flush"], [3, "clear"], [22, "tick"], [5, "versionchange"], [5, "openFault"],
    [7, "publishFault"], [3, "writeFault"], [2, "readFault"], [6, "opfsFault"], [1, "removeFault"], [2, "newVersion"], [1, "clockJump"],
  ];

  for (ctx.step = 1; ctx.step <= steps; ctx.step++) {
    const op = rng.weighted(OPS);
    ctx.op(op);
    switch (op) {
      case "put": {
        const u = rng.int(3), start = rng.int(6) * 4, length = rng.pick([4, 4, 8]), split = rng.int(length + 1);
        ctx.log(`put(${"abc"[u]} [${start}, ${start + length}) v${versions[u]})`);
        spawn("put", put(u, start, length, versions[u], split));
        written.push([u, start, length]);
        break;
      }
      case "lookup": {
        // Mostly spans that were written (exactly, or the tail of one joined to the next).
        let u = rng.int(3), start = rng.int(6) * 4, length = rng.pick([4, 4, 8, 12]);
        if (written.length && rng.chance(0.7)) {
          [u, start, length] = rng.pick(written);
          if (rng.chance(0.25)) { start += 4; length = rng.pick([4, 8]); }
        }
        ctx.log(`lookup(${"abc"[u]} [${start}, ${start + length}) v${versions[u]})`);
        spawn("lookup", lookup(u, start, length, versions[u]));
        break;
      }
      case "flush":
        ctx.log("flush()");
        spawn("flush", cache.flush());
        break;
      case "clear":
        ctx.log("clear()");
        spawn("clear", cache.clear().catch(() => {})); // may time out: the clear still runs
        break;
      case "tick": {
        const ms = rng.range(1, 25);
        ctx.log(`tick(${ms})`);
        await tick(ms);
        break;
      }
      case "versionchange": {
        const live = env.conns.filter((c) => !c.closed);
        if (!live.length) { ctx.log("versionchange (no connection)"); break; }
        const conn = rng.pick(live), how = rng.chance(0.7) ? "onversionchange" : "onclose";
        ctx.log(`${how} on connection ${env.conns.indexOf(conn)}`);
        if (how === "onversionchange") conn.onversionchange?.();
        else { conn.closed = true; conn.onclose?.(); }
        break;
      }
      case "openFault": {
        const n = rng.range(1, 3);
        for (let i = 0; i < n; i++) {
          env.faults.open.push(rng.weighted([[4, { kind: "stall" }], [3, { kind: "late", ms: rng.range(OP_TIMEOUT + 2, 60) }],
            [2, { kind: "late", ms: rng.range(1, OP_TIMEOUT - 2) }], [2, { kind: "error" }], [1, { kind: "blocked" }]]));
        }
        ctx.log(`next opens: ${JSON.stringify(env.faults.open)}`);
        break;
      }
      case "publishFault":
        env.faults.publish = { kind: rng.pick(["late", "late", "abort"]), ms: rng.range(5, 70) };
        ctx.log(`next publish: ${JSON.stringify(env.faults.publish)}`);
        break;
      case "writeFault":
        env.faults.write = { kind: rng.pick(["late", "abort"]), ms: rng.range(5, 70) };
        ctx.log(`next write transaction: ${JSON.stringify(env.faults.write)}`);
        break;
      case "readFault":
        env.faults.read = { ms: rng.range(5, 50) };
        ctx.log(`next read transaction: late ${env.faults.read.ms}`);
        break;
      case "opfsFault": {
        const fault = rng.weighted([[5, { kind: "delay", ms: rng.range(OP_TIMEOUT + 2, 80), at: rng.pick(["handle", "close"]) }],
          [2, { kind: "delay", ms: rng.range(1, OP_TIMEOUT - 2), at: "close" }], [2, { kind: "fail" }]]);
        const target = rng.chance(0.75) ? "opfsWrite" : "opfsProbe";
        env.faults[target] = fault;
        ctx.log(`next ${target}: ${JSON.stringify(fault)}`);
        break;
      }
      case "removeFault":
        env.faults.removeFail = 1;
        ctx.log("next segment file removal fails");
        break;
      case "newVersion": {
        const u = rng.int(3);
        versions[u]++;
        ctx.log(`${"abc"[u]} is now v${versions[u]}`);
        break;
      }
      case "clockJump":
        // The wall clock passes every reservation's expiry while timers do not fire (a suspended tab).
        clock.now += RESERVATION_TTL + 1000;
        ctx.log("wall clock +61 s");
        break;
    }
    await drain();
  }

  // ---- wind down: faults stop, every operation settles in bounded time
  ctx.step = steps + 1;
  ctx.log("faults stop; settle");
  Object.assign(env.faults, { open: [], publish: null, write: null, read: null, opfsWrite: null, opfsProbe: null, removeFail: 0 });
  check(await pump(settled, 4000), () => `never settled: ${tasks.filter((x) => !x.done).map((x) => `${x.name}@${x.step}`).join(", ")} (sleeping=${env.sleeping})`);

  // Always recovers after the backoff: one access at retryAt reopens and reaches ready.
  const s = cache.initState();
  check(s.state !== "opening", "an open is still in flight after every operation settled");
  if (s.state === "failed") {
    note(ctx, "recoveredFromFailed");
    check(s.retryAt - clock.now <= RETRY_MAX_MS, `backoff ${s.retryAt - clock.now} ms exceeds initRetryMaxMs`);
    if (clock.now < s.retryAt - 1) {
      await tick(s.retryAt - 1 - clock.now);
      const opens = env.opens;
      spawn("lookup", lookup(0, 0, 4, versions[0]));
      check(await pump(settled, 200), "a lookup inside the backoff window never settled");
      check(env.opens === opens && cache.initState().state === "failed", "the cache reopened inside its backoff window");
    }
    if (clock.now < s.retryAt) await tick(s.retryAt - clock.now);
  }
  spawn("lookup", lookup(0, 0, 4, versions[0]));
  check(await pump(settled, 400), "the recovery lookup never settled");
  check(cache.initState().state === "ready", () => `the cache did not recover: ${JSON.stringify(cache.initState())}`);
  // Failed and timed-out opens (and clear()'s temporary connection) left no handle behind.
  check(env.conns.filter((c) => !c.closed).length === 1, `${env.conns.filter((c) => !c.closed).length} connections are open after recovery (expected the cache's own)`);

  // Reopen after every reservation expired: the startup sweep must leave exactly the published
  // segments, each with its file, and no file without a segment.
  ctx.log("close, +61 s, reopen (startup sweep)");
  for (const conn of env.conns) if (!conn.closed) conn.onversionchange?.();
  check(cache.initState().state === "uninit", "onversionchange did not reset the init FSM");
  clock.now += RESERVATION_TTL + 1000;
  const consistent = async (when) => {
    check(await pump(settled, 400), `${when}: never settled`);
    const segments = env.rows("segments");
    check(segments.every((x) => x.state === "published"), () => `${when}: segments left behind: ${JSON.stringify(segments.filter((x) => x.state !== "published"))}`);
    const ids = (backend) => segments.filter((x) => x.backend === backend).map((x) => x.segmentId).sort();
    const filesNow = [...env.files.keys()].sort(), owned = ids("opfs");
    check(owned.every((id) => env.files.has(id)), () => `${when}: published OPFS segments ${JSON.stringify(owned)} but files ${JSON.stringify(filesNow)}`);
    for (const id of filesNow.filter((x) => !owned.includes(x))) {
      ctx.fail(`${when}: OPFS file ${id} is orphaned: no segment row refers to it`);
    }
    check(JSON.stringify(env.rows("blobs").map((b) => b.segmentId).sort()) === JSON.stringify(ids("idb")), `${when}: blobs do not match the published IDB segments`);
    const meta = env.rows("meta")[0] ?? { committedBytes: 0, reservedBytes: 0 };
    const bytes = segments.reduce((sum, x) => sum + x.bytes, 0);
    check(meta.committedBytes === bytes && meta.reservedBytes === 0, `${when}: budget ${meta.committedBytes}+${meta.reservedBytes} reserved, segments hold ${bytes}`);
    check(bytes <= 48, `${when}: ${bytes} bytes published over maxBytes`);
    const known = new Set(segments.map((x) => x.segmentId));
    check(env.rows("spans").every((x) => known.has(x.segmentId)), `${when}: a span refers to a segment that is gone`);
    check(env.conns.filter((c) => !c.closed).length <= 1, `${when}: ${env.conns.filter((c) => !c.closed).length} connections left open`);
    check(cache.initState().state === "ready", `${when}: init is ${cache.initState().state}`);
  };
  spawn("lookup", lookup(0, 0, 4, versions[0]));
  await consistent("after the startup sweep");
  note(ctx, "segmentsPublishedAtEnd", env.rows("segments").length);

  // And the cache still works: a fresh span round-trips.
  const fresh = "https://example.org/fresh.tif";
  // (Writes that raced a clear() may still be waiting to be sealed; they are dropped with their batch.)
  spawn("flush", cache.flush());
  check(await pump(settled, 400), "the flush of leftover writes never settled");
  let wrote = false, hit = null;
  spawn("put", put(fresh, 0, 4, 1, 2).then((ok) => { wrote = ok; }));
  check(await pump(settled, 400), "the final write never settled");
  check(wrote, "the recovered cache refused a write");
  spawn("flush", cache.flush());
  check(await pump(settled, 400), "the final flush never settled");
  spawn("lookup", lookup(fresh, 0, 4, 1).then((h) => { hit = h; }));
  check(await pump(settled, 400), "the final lookup never settled");
  check(hit?.hitKind === "exact", "the recovered cache lost a span it had just published");
  await consistent("after the final round trip");
}

// ==========================================================================================
// Tests
// ==========================================================================================

const BUDGET = {
  client: { seeds: 300, steps: 80 },
  layer: { seeds: 240, steps: 80 },
  cache: { seeds: 90, steps: 60 },
};

test("fsm fuzz: RastergeistClient render FSM, cancel fence, fallback scope and pending style", async (t) => {
  await fuzz(t, "client", runClient, BUDGET.client);
});

test("fsm fuzz: RastergeistLayer transitions, plan status, series tombstones and in-flight", async (t) => {
  const clock = { now: 1000 };
  t.mock.method(performance, "now", () => clock.now);
  await fuzz(t, "layer", runLayer, BUDGET.layer, { clock });
});

test("fsm fuzz: byte cache init FSM, publish timeouts and OPFS file ownership", async (t) => {
  const clock = { now: 1_000_000 };
  t.mock.method(Date, "now", () => clock.now);
  await fuzz(t, "cache", runCache, BUDGET.cache, { clock });
});

test("fsm fuzz: a seed replays to the identical trace", async (t) => {
  const clock = { now: 0 };
  t.mock.method(performance, "now", () => clock.now);
  t.mock.method(Date, "now", () => clock.now);
  for (const [name, runOne, steps] of [["client", runClient, 60], ["layer", runLayer, 60], ["cache", runCache, 40]]) {
    for (const seed of [1, 2, 3]) {
      const a = await attempt(runOne, seed, steps, { t, clock }, null);
      const b = await attempt(runOne, seed, steps, { t, clock }, null);
      assert.equal(a.error?.message ?? null, b.error?.message ?? null, `${name} seed ${seed}: same outcome`);
      assert.ok(a.ctx.trace.length > steps / 2, `${name} seed ${seed} ran`);
      assert.deepEqual(a.ctx.trace, b.ctx.trace, `${name} seed ${seed}: same trace`);
    }
  }
});

// ------------------------------------------------------------------------------------------
// Regression tests for bugs caught by the FSM fuzzers (minimal repro + seed replay).
// ------------------------------------------------------------------------------------------

test("regression client-preready-setstyle: native setStyle() before ready preserves a scheduled render's own style keys (client seed 194, 18 steps)",
  async (t) => {
    virtualTimers(t);
    const worker = new ClientWorkerSim(prng(1), { queryOnly: true, fallbackRate: 0 });
    const client = new RastergeistClient({ workerFactory: () => worker });
    client.init({}).catch(() => {});
    const view = { ...SCALAR, bounds: CLIENT_BOUNDS[0] };
    client.render({ ...view, vmax: 3 }); // queued until `ready`
    client.scheduleRender({ ...view, vmax: 5 }, 1000); // the next render asks for vmax 5
    client.setStyle({ ramp: "magma" }); // a restyle that touches the ramp only
    worker.emit({ type: "ready", renderer: "webgl2" });
    client.flushPendingRender();
    const posted = worker.posted.filter((m) => CLIENT_RENDER_TYPES.has(m.type)).at(-1);
    client.dispose();
    assert.equal(posted.rampKind, RAMPS.magma, "the restyle is applied");
    assert.equal(posted.vmax, 5, "the scheduled render keeps the vmax it was scheduled with");
    const replay = await attempt(runClient, 194, 18, { t }, null);
    assert.equal(replay.error?.message ?? null, null);
  });

test("regression cache-orphan-after-unknown-cancel: a slow OPFS write whose cancel went unanswered is cleaned up after clear() (cache seed 84, 34 steps)",
  async (t) => {
    const clock = { now: 1_000_000 };
    t.mock.method(Date, "now", () => clock.now);
    const timers = virtualTimers(t);
    const ctx = makeCtx(0, null);
    const env = fakeStorage({ ctx, sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)), now: () => clock.now });
    const cache = createByteCache({ opTimeoutMs: OP_TIMEOUT, now: () => clock.now }, env);
    const turn = async () => { do { await new Promise((resolve) => setImmediate(resolve)); } while (env.busy > 0); };
    const advance = async (ms) => { for (let i = 0; i < ms; i++) { clock.now++; timers.tick(1); await turn(); } };

    // 1. A span is written; sealing it reserves a segment whose OPFS write takes 3x the op timeout.
    const writer = await cache.begin({ url: CACHE_URLS[0], start: 0n, end: 4n, validator: cacheTag(1), headers: { validator: cacheTag(1), completeLength: 1000n } });
    writer.append(cacheContent(0, 1, 0, 4));
    await writer.commit();
    env.faults.opfsWrite = { kind: "delay", ms: 3 * OP_TIMEOUT, at: "handle" };
    const flushed = cache.flush();
    await turn();
    assert.deepEqual(env.rows("segments").map((x) => x.state), ["reserved"]);
    // 2. The connection closes under it (another tab upgrades the database). The write times out and
    //    cancelReservation cannot be answered, but publish was never called so late cleanup still runs.
    env.conns.at(-1).onversionchange();
    await advance(OP_TIMEOUT + 1);
    await flushed;
    assert.equal(cache.stats().l2WriteDrops, 1);
    // 3. The disk cache is cleared before the slow write lands: the reservation is retired and removed.
    const cleared = cache.clear();
    await turn();
    await cleared;
    assert.deepEqual(env.rows("segments"), []);
    assert.equal(env.files.size, 0);
    // 4. The write lands and its late cleanup deletes the file.
    await advance(3 * OP_TIMEOUT);
    await turn();
    assert.deepEqual([...env.files.keys()], [], "the late write left a file no segment row refers to");
    const replay = await attempt(runCache, 84, 34, { t, clock }, null);
    assert.equal(replay.error?.message ?? null, null);
  });

test("regression layer-series-refused-after-retire: a refused fetching series restarts its superseded plan (layer seed 226, 80 steps)",
  async (t) => {
    const clock = { now: 1000 };
    t.mock.method(performance, "now", () => clock.now);
    const timers = virtualTimers(t);
    const gl = new MockWebGL2({}), map = new FakeMap({ zoom: LAYER_VIEW.zoom });
    map.gl = gl;
    let worker;
    const layer = new RastergeistLayer({ id: "cog", url: LAYER_URLS[0], range: [0, 4000], planDelayMs: PLAN_DELAY, planMaxWaitMs: PLAN_MAX_WAIT,
      workerFactory: (url) => (worker = new FakeWorker(url)) });
    layer.onAdd(map, gl);
    worker.emit({ type: "ready", renderer: "relay" });
    layer.render(gl, maplibreMatrix({ ...LAYER_VIEW, width: gl.drawingBufferWidth, height: gl.drawingBufferHeight }).matrix);
    clock.now += PLAN_DELAY;
    timers.tick(PLAN_DELAY);
    const plans = () => worker.posted.filter(isPlan);
    assert.equal(plans().length, 1);
    worker.emit({ type: "nativeView", viewportId: plans()[0].viewportId, rowStreaming: true });
    assert.equal(layer.getTelemetry().state, "streaming");
    // The worker retires the render for the series (worker.js replaceRun), then the engine refuses
    // the series: it answers `seriesError` alone, well inside the timeout, and the render is gone.
    const series = layer.inspectSeries([LAYER_VIEW.lng, LAYER_VIEW.lat], ["https://t/one"], { fetch: true, timeoutMs: 5000 });
    worker.emit({ type: "seriesError", seq: worker.last("inspectSeries").seq, message: "injected submit failure" });
    await assert.rejects(series, /injected submit failure/);
    try {
      assert.equal(plans().length, 2, "the layer re-plans the render the refused series took");
      assert.equal(layer._t.inFlight, true);
      worker.emit({ type: "done", viewportId: plans()[1].viewportId, totalBytesIn: 1, httpGets: 1 });
      assert.equal(layer.getTelemetry().state, "idle");
    } finally {
      layer.onRemove(map, gl);
    }
    const replay = await attempt(runLayer, 226, 80, { t, clock }, null);
    assert.equal(replay.error?.message ?? null, null);
  });
