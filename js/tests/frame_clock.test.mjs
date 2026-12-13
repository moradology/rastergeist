// Unit tests for the worker display clock (js/host/frame_clock.js).
// Run: node --test js/tests/frame_clock.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { FrameClock, IDLE_MS } from "../host/frame_clock.js";

function fake() {
  const frames = new Map(), timers = new Map();
  let serial = 0;
  const h = { now: 0, frames, timers };
  h.clock = new FrameClock({
    request: (fn) => (frames.set(++serial, fn), serial),
    cancel: (id) => frames.delete(id),
    setTimer: (fn, ms) => (timers.set(++serial, { fn, ms }), serial),
    clearTimer: (id) => timers.delete(id),
    now: () => h.now,
  });
  h.frame = () => {
    const due = [...frames.values()];
    frames.clear();
    for (const fn of due) fn();
  };
  return h;
}

test("one frame is pending at a time, and run sees when it was requested", () => {
  const h = fake(), runs = [];
  const run = (requested) => {
    runs.push([requested, h.clock.pending]);
    h.now = 20;
  };
  h.now = 5;
  h.clock.schedule(() => false, run);
  h.clock.schedule(() => false, run);
  assert.equal(h.frames.size, 1);
  h.frame();
  assert.deepEqual(runs, [[5, false]], "the request is cleared before run");
  assert.equal(h.clock.lastEnd, 20);
});

test("a stale callback does not run or clear the newer request", () => {
  const h = fake();
  let ran = 0;
  h.clock.schedule(() => true, () => ran++);
  const [stale] = h.frames.values();
  h.clock.reset();
  assert.equal(h.frames.size, 0, "reset cancels the pending frame");
  h.clock.schedule(() => false, () => ran++);
  stale();
  assert.equal(h.clock.pending, true);
  assert.equal(ran, 0);
});

test("retired callback with no-op cancelAnimationFrame cannot run or clear replacement pending flag", () => {
  const callbacks = [];
  let now = 10;
  const clock = new FrameClock({
    request: (fn) => (callbacks.push(fn), callbacks.length),
    cancel: () => {}, // ineffective / no-op cancelAnimationFrame
    setTimer: () => 0,
    clearTimer: () => {},
    now: () => now,
  });
  const ran = [];
  clock.schedule(() => false, (t) => ran.push(["first", t]));
  assert.equal(clock.pending, true);
  clock.reset();
  assert.equal(clock.pending, false);
  now = 25;
  clock.schedule(() => false, (t) => ran.push(["second", t]));
  assert.equal(clock.pending, true);

  // Retired first callback fires in the same generation (isStale() === false).
  callbacks[0]();
  assert.equal(clock.pending, true, "retired callback must not clear replacement pending flag");
  assert.deepEqual(ran, [], "retired callback must not invoke run");
  assert.equal(clock.lastEnd, -Infinity);

  // Replacement callback still runs normally.
  now = 40;
  callbacks[1]();
  assert.equal(clock.pending, false);
  assert.deepEqual(ran, [["second", 25]]);
  assert.equal(clock.lastEnd, 40);
});

test("labels are throttled, deferred until due, and can be expired", () => {
  const h = fake();
  assert.equal(h.clock.takeLabels(1000), true);
  assert.equal(h.clock.takeLabels(1040), false);
  h.clock.deferLabels(1040, () => {});
  h.clock.deferLabels(1050, () => {});
  assert.deepEqual([...h.timers.values()].map((t) => t.ms), [51]);
  h.clock.expireLabels();
  assert.equal(h.clock.takeLabels(1060), true);
});

test("idle and pan state restart and reset", () => {
  const h = fake();
  h.clock.armIdle(() => {});
  h.clock.armIdle(() => {});
  assert.deepEqual([...h.timers.values()].map((t) => t.ms), [IDLE_MS]);
  h.clock.armIdle(null);
  assert.equal(h.timers.size, 0);
  h.clock.markPan(true);
  assert.deepEqual([h.clock.takePan(), h.clock.takePan()], [true, false]);
  h.clock.markPan(true);
  h.clock.armIdle(() => {});
  h.clock.takeLabels(0);
  h.clock.lastStart = h.clock.lastEnd = 7;
  h.clock.reset();
  assert.equal(h.timers.size, 0);
  assert.equal(h.clock.takePan(), false);
  assert.equal(h.clock.takeLabels(1), true);
  assert.deepEqual([h.clock.lastStart, h.clock.lastEnd], [-Infinity, -Infinity]);
});

test("settle timer fires once, a camera move cancels it, and a fired one is retracted", () => {
  const h = fake();
  let asked = 0;
  h.clock.armSettle(() => (asked++, true));
  h.clock.armSettle(() => assert.fail("armed once"));
  assert.equal(h.timers.size, 1);
  h.clock.cancelSettle();
  assert.equal(h.timers.size, 0);
  h.clock.armSettle(() => (asked++, true));
  [...h.timers.values()][0].fn();
  assert.equal(asked, 1);
  h.clock.cancelSettle(); // race: fired, frame not yet run
  assert.equal(h.clock.takeSettle(), false);
  h.clock.armSettle(() => true);
  [...h.timers.values()][0].fn();
  assert.equal(h.clock.takeSettle(), true);
  assert.equal(h.clock.takeSettle(), false, "taken once");
});
