// Runs the camera-flight and timing state machines of js/demo/map.html in Node: the page's own
// source for those blocks, sliced out of the inline module script and evaluated over small fakes.
// Run: node --test js/tests/map_demo_glue.test.mjs

import { test, describe } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const HTML = readFileSync(new URL("../demo/map.html", import.meta.url), "utf8");
const SCRIPT = /<script type="module">([\s\S]*?)<\/script>/.exec(HTML)[1];
const slice = (re, what) => {
  const m = re.exec(SCRIPT);
  assert.ok(m, `map.html still has ${what}`);
  return m[0];
};

const FLIGHT = slice(/\/\/ Camera flight \(flyTo\)[\s\S]*?function cancelFlight\(\) \{[\s\S]*?\n    \}\n/, "the flight state");
const FLY_TO = slice(/function flyTo\(target, done\) \{[\s\S]*?\n    \}\n/, "flyTo()");
const TIMING = slice(/const timing = [^\n]*\n    const showTiming = [\s\S]*?\n    \};\n/, "showTiming()");
const ON_FIRST_PAINT = slice(/client\.on\("firstPaint", [^\n]*\n/, "the firstPaint listener");
const ON_DONE = slice(/client\.on\("done", \(m\) => \{[\s\S]*?\n    \}\);\n/, "the done listener");
const ON_FALLBACK = slice(/client\.on\("fallback", \(m\) => \{[\s\S]*?\n    \}\);\n/, "the fallback listener");
const ON_VIEW = slice(/client\.on\("view", \(m\) => \{[\s\S]*?\n    \}\);\n/, "the view listener");
const handlerBody = (event) => slice(new RegExp(`wrap\\.addEventListener\\("${event}", \\(e\\) => \\{[\\s\\S]*?\\n    \\}`), `the ${event} handler`);

/** flyTo() and its flight state over a manual animation-frame queue and clock. */
function flightRig() {
  const frames = [];
  const env = {
    cam: { cx: 0, cy: 0, res: 100 },
    now: 0,
    cameras: [],
    submits: [],
  };
  const run = new Function("env", "requestAnimationFrame", "performance", "matchMedia", `
    const { cam } = env;
    const ORIGIN_SHIFT = 20037508.342789244, WORLD_SPAN = 2 * ORIGIN_SHIFT;
    const getViewSize = () => [800, 600];
    const getBounds = () => [cam.cx - 1, cam.cy - 1, cam.cx + 1, cam.cy + 1];
    const viewportBounds = (cx, cy) => [cx - 1, cy - 1, cx + 1, cy + 1];
    const drawTileGrid = () => {};
    const client = { setCamera: (bounds) => env.cameras.push(bounds) };
    ${FLIGHT}
    ${FLY_TO}
    return { flyTo, cancelFlight, abandonFlight, flying: () => landing !== null, flight: () => flight };
  `);
  const api = run(env, (cb) => frames.push(cb), { now: () => env.now }, () => ({ matches: false }));
  return {
    ...api, env,
    /** Advance the clock and run the animation frames queued so far. */
    frame(ms) {
      env.now += ms;
      for (const cb of frames.splice(0)) cb(env.now);
    },
    queued: () => frames.length,
  };
}

describe("map.html camera flight", () => {
  test("a flight that lands runs done exactly once", () => {
    const r = flightRig();
    let done = 0;
    r.flyTo({ cx: 5000, cy: 0, res: 50 }, () => done++);
    assert.equal(r.flying(), true);
    r.frame(0);
    r.frame(600);
    assert.equal(done, 0, "still in the air");
    r.frame(600);
    assert.equal(done, 1);
    assert.equal(r.flying(), false);
    assert.ok(Math.abs(r.env.cam.cx - 5000) < 1e-6, String(r.env.cam.cx)); // world-wrap arithmetic
    assert.equal(r.env.cam.res, 50);
    // Nothing left to cancel: a later pan does not run done again.
    r.cancelFlight();
    r.frame(16);
    assert.equal(done, 1);
  });

  test("cancelling a flight (pointerdown / wheel) runs done at once, where the camera is", () => {
    const r = flightRig();
    const submits = [];
    // What probed() passes: the render of the newly loaded COG.
    r.flyTo({ cx: 5000, cy: 0, res: 50 }, () => submits.push({ ...r.env.cam }));
    r.frame(0);
    r.frame(400);
    const mid = { ...r.env.cam };
    assert.ok(mid.cx > 0 && mid.cx < 5000);
    r.cancelFlight();
    assert.equal(submits.length, 1, "the COG render is submitted instead of stranding on the probe status");
    assert.deepEqual(submits[0], mid, "at the camera the user took over");
    assert.equal(r.flying(), false);
    // The cancelled flight's remaining frames neither move the camera nor run done again.
    const cameras = r.env.cameras.length;
    r.frame(400);
    r.frame(400);
    assert.deepEqual({ ...r.env.cam }, mid);
    assert.equal(r.env.cameras.length, cameras);
    assert.equal(submits.length, 1);
    assert.equal(r.queued(), 0);
    r.cancelFlight();
    assert.equal(submits.length, 1, "idempotent");
  });

  test("an abandoned flight (new scene, new probe, new flight) drops its done", () => {
    const r = flightRig();
    const done = [];
    r.flyTo({ cx: 5000, cy: 0, res: 50 }, () => done.push("first"));
    r.frame(0);
    r.abandonFlight(); // selectScene()/loadCustom(): they submit for themselves
    r.frame(2000);
    assert.deepEqual(done, []);
    // A new flight replaces a flying one: only the new one lands.
    r.flyTo({ cx: 100, cy: 0, res: 50 }, () => done.push("second"));
    r.flyTo({ cx: 200, cy: 0, res: 50 }, () => done.push("third"));
    r.frame(0);
    r.frame(2000);
    assert.deepEqual(done, ["third"]);
  });

  test("every user camera input cancels the flight; scene and probe changes abandon it", () => {
    assert.match(handlerBody("pointerdown"), /\bcancelFlight\(\);/);
    assert.match(handlerBody("wheel"), /\bcancelFlight\(\);/);
    // The wheel cancels before its no-op early return (a wheel at the zoom limit still lands the flight).
    const wheel = handlerBody("wheel");
    assert.ok(wheel.indexOf("cancelFlight();") < wheel.indexOf("if (nextRes === cam.res) return;"));
    for (const id of ["zoomIn", "zoomOut"]) {
      assert.match(SCRIPT, new RegExp(`\\$\\("${id}"\\)\\.onclick = \\(\\) => \\{ cancelFlight\\(\\);`));
    }
    assert.match(slice(/function selectScene\([\s\S]*?\n    \}\n/, "selectScene()"), /\babandonFlight\(\);/);
    assert.match(slice(/function loadCustom\([\s\S]*?\n    \}\n/, "loadCustom()"), /\babandonFlight\(\);/);
    assert.ok(!/\bflight\+\+/.test(SCRIPT.replace(FLIGHT, "")), "no bare flight++ outside the flight state");
    // probed() hands the COG's render to the flight.
    assert.match(SCRIPT, /flyTo\(target, \(\) => submitViewport\(/);
  });
});

/** showTiming() with the page's own firstPaint/done listeners over fake metric elements. */
function timingRig(initialMode = "native") {
  const els = new Map();
  const $ = (id) => {
    if (!els.has(id)) els.set(id, { textContent: "" });
    return els.get(id);
  };
  const handlers = {};
  const env = { mode: initialMode, priorMetrics: { native: {}, patches: {} } };
  new Function("env", "$", "handlers", `
    const metricIds = ["mZoom", "mTime", "mGets", "mArena"];
    const { priorMetrics } = env;
    let mode = env.mode;
    Object.defineProperty(env, "mode", { get: () => mode, set: (v) => { mode = v; } });
    const client = { on: (event, fn) => { handlers[event] = fn; } };
    const showProof = () => {}, requestInspect = () => {};
    const currentZoom = () => 10, fmtBytes = (n) => n + " B";
    ${TIMING}
    ${ON_FIRST_PAINT}
    ${ON_DONE}
  `)(env, $, handlers);
  const stats = { httpBlockFetches: 2, bytesBlocks: 100, blocksFetched: 2, unitsEmitted: 4, resolvedIfd: 1, peakArenaBytes: 10 };
  return {
    $, env, handlers,
    done: (viewportId, elapsedMs) => handlers.done({ viewportId, elapsedMs, stats }),
    firstPaint: (viewportId, firstPaintMs) => handlers.firstPaint({ viewportId, firstPaintMs }),
  };
}

describe("map.html timing metrics", () => {
  test("a first paint before done is in the snapshot done takes", () => {
    const r = timingRig();
    r.firstPaint(1, 12);
    assert.equal(r.$("mTime").textContent, "12 / 0 ms");
    assert.equal(r.env.priorMetrics.native.mTime, undefined, "nothing is snapshotted before done");
    r.done(1, 80);
    assert.equal(r.env.priorMetrics.native.mTime, "12 / 80 ms");
  });

  test("a late first paint after done refreshes the mode's prior mTime", () => {
    const r = timingRig();
    r.done(1, 80); // a warm render completes before its frame
    assert.equal(r.$("mTime").textContent, "— / 80 ms");
    assert.equal(r.env.priorMetrics.native.mTime, "— / 80 ms");
    r.firstPaint(1, 95);
    assert.equal(r.$("mTime").textContent, "95 / 80 ms");
    assert.equal(r.env.priorMetrics.native.mTime, "95 / 80 ms", "the comparison column must not keep the dash");
    assert.equal(r.env.priorMetrics.patches.mTime, undefined);
    assert.equal(r.env.priorMetrics.native.mGets, "2 / 2 blks", "the rest of the snapshot is untouched");
  });

  test("the refresh goes to the mode the render completed in, and a new render starts clean", () => {
    const r = timingRig("patches");
    r.done(1, 40);
    assert.equal(r.env.priorMetrics.patches.mTime, "— / 40 ms");
    r.env.mode = "native"; // the user switched modes; render 1's frame arrives late
    r.firstPaint(1, 55);
    assert.equal(r.env.priorMetrics.patches.mTime, "55 / 40 ms");
    assert.equal(r.env.priorMetrics.native.mTime, undefined);
    // Render 2 (native) has not completed: its first paint must not write any snapshot.
    r.firstPaint(2, 7);
    assert.equal(r.$("mTime").textContent, "7 / 0 ms");
    assert.equal(r.env.priorMetrics.patches.mTime, "55 / 40 ms");
    assert.equal(r.env.priorMetrics.native.mTime, undefined);
  });
});

describe("map.html fallback scope", () => {
  function fallbackRig() {
    const els = new Map();
    const $ = (id) => {
      if (!els.has(id)) els.set(id, { textContent: "", title: "", hidden: true, value: "s2-sf" });
      return els.get(id);
    };
    const handlers = {};
    const env = { mode: "native", clientMode: "native", modeControlsCalls: 0, saveHashCalls: 0 };
    new Function("env", "$", "handlers", `
      let mode = env.mode;
      Object.defineProperty(env, "mode", { get: () => mode, set: (v) => { mode = v; } });
      const client = {
        get mode() { return env.clientMode; },
        on: (event, fn) => { handlers[event] = fn; },
      };
      const activeScene = { custom: false, rgb: false };
      const modeControls = () => { env.modeControlsCalls++; };
      const saveHash = () => { env.saveHashCalls++; };
      const drawTileGrid = () => {};
      const showProof = () => {};
      ${ON_FALLBACK}
      ${ON_VIEW}
    `)(env, $, handlers);
    return { $, env, handlers };
  }

  test("query-scoped fallback shows the badge without latching patches or saving hash", () => {
    const r = fallbackRig();
    r.env.clientMode = "patches";
    r.handlers.fallback({ reason: "GPU budget", scope: "query" });
    assert.equal(r.env.mode, "native", "query-scoped fallback must not latch patches");
    assert.equal(r.env.modeControlsCalls, 0);
    assert.equal(r.env.saveHashCalls, 0);
    assert.equal(r.$("fallback").hidden, false);
    assert.match(r.$("fallback").textContent, /GPU budget/);

    // Next render succeeds in native mode: badge hides even though mode never left native.
    r.env.clientMode = "native";
    r.handlers.view({ rowStreaming: true });
    assert.equal(r.$("fallback").hidden, true);
  });

  test("device-scoped (or unscoped) fallback latches patches and persists to hash", () => {
    for (const scope of ["device", undefined]) {
      const r = fallbackRig();
      r.env.clientMode = "patches";
      r.handlers.fallback({ reason: "no WebGL2", ...(scope ? { scope } : {}) });
      assert.equal(r.env.mode, "patches");
      assert.equal(r.env.modeControlsCalls, 1);
      assert.equal(r.env.saveHashCalls, 1);
      assert.equal(r.$("fallback").hidden, false);
    }
  });
});
