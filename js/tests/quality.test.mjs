// Unit tests for the pure quality governor (js/host/quality.js).
// Run: node --test js/tests/quality.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { initialQuality, reduceQuality } from "../host/quality.js";

const gpu = (state, ms, extra) => reduceQuality(state, { type: "gpuSample", level: state.level, epoch: state.epoch, ms, cpu: 0, upload: 0, ...extra });
const times = (n, state, ms) => Array.from({ length: n }).reduce((s) => gpu(s, ms), state);
// A frame requested right after the previous one ended, `interval` ms after it started.
const drawn = (state, { interval = 16, work = 4, gpuTimed = false, requested = 1000, start = 1000 + interval } = {}) =>
  reduceQuality(state, { type: "drawn", start, requested, work, gpuTimed,
    previousStart: start - interval, previousEnd: requested });

test("slow frames step down; a step that shrinks the buffer needs one more", () => {
  let s = times(1, initialQuality(), 30);
  assert.equal(s.level, 0);
  s = gpu(s, 30);
  assert.deepEqual([s.level, s.changed, s.slowFrames, s.frameMs], [1, true, 0, 30]);
  s = times(2, s, 30);
  assert.equal(s.level, 1, "level 2 lowers the resolution");
  s = gpu(s, 30);
  assert.equal(s.level, 2);
  s = times(30, s, 30);
  assert.equal(s.level, 3, "the ladder ends at level 3");
});

test("90 fast frames recover one level; a middling frame restarts the count", () => {
  let s = times(2, initialQuality(), 30);
  s = times(89, s, 5);
  s = gpu(s, 14);
  s = times(89, s, 5);
  assert.equal(s.level, 1);
  assert.equal(gpu(s, 5).level, 0);
});

test("idle restores full quality at once, and reported clears the change flag", () => {
  const low = times(5, initialQuality(), 30);
  assert.equal(low.level, 2);
  const quiet = reduceQuality(low, { type: "reported" });
  assert.equal(quiet.changed, false);
  const idle = reduceQuality(quiet, { type: "idle" });
  assert.deepEqual([idle.level, idle.changed], [0, true]);
  const full = initialQuality();
  assert.equal(reduceQuality(full, { type: "idle" }), full);
});

test("GPU samples from another level or without a duration are ignored", () => {
  const s = initialQuality();
  assert.equal(gpu(s, 30, { level: 1 }), s);
  assert.equal(gpu(s, 0), s);
  assert.equal(gpu(s, 5, { cpu: 9, upload: 3 }).frameMs, 12, "max(gpu, cpu) plus upload");
});

test("vsync is the median of the last nine backlogged full-quality intervals", () => {
  let s = initialQuality();
  for (const interval of [8, 8, 33, 8]) s = drawn(s, { interval, gpuTimed: true });
  assert.equal(s.vsync, 8);
  for (let i = 0; i < 12; i++) s = drawn(s, { interval: 11, gpuTimed: true });
  assert.equal(s.intervals.length, 9);
  assert.equal(s.vsync, 11);
  // Too short, too long, busy, or not backlogged: not a display period.
  for (const frame of [{ interval: 4 }, { interval: 36 }, { interval: 20, work: 19 }, { requested: 2000, start: 2020 }]) {
    const probe = { interval: 20, ...frame, gpuTimed: true };
    if (frame.requested) {
      assert.equal(reduceQuality(s, { type: "drawn", work: 4, previousStart: 1000, previousEnd: 1000, ...probe }), s);
    } else assert.equal(drawn(s, probe), s);
  }
});

test("without a GPU timer a delayed queued redraw counts as a slow frame", () => {
  let s = drawn(initialQuality(), { interval: 50 });
  assert.equal(s.frameMs, 50);
  s = drawn(s, { interval: 50 });
  assert.equal(s.level, 1);
  assert.equal(drawn(initialQuality(), { interval: 50, gpuTimed: true }).frameMs, 16);
});

test("the reducer never mutates its input", () => {
  const s = initialQuality();
  Object.freeze(s.intervals);
  Object.freeze(s);
  drawn(s);
  gpu(s, 30);
  assert.deepEqual(s, initialQuality());
  assert.throws(() => reduceQuality(s, { type: "nope" }), /Unknown quality event/);
});

test("cheap pan-cache frames never count toward an upgrade; a slow one still resets the streak", () => {
  let s = { ...times(3, initialQuality(), 40) }; // step down to level 1+
  const level = s.level;
  assert.ok(level > 0);
  for (let i = 0; i < 200; i++) s = gpu(s, 1, { cheap: true });
  assert.equal(s.level, level, "blits alone never raise quality");
  s = times(89, s, 1);
  s = gpu(s, 20, { cheap: true }); // slow cheap frame resets the fast streak
  assert.equal(s.fastFrames, 0);
  s = times(90, { ...s, slowFrames: 0 }, 1);
  assert.equal(s.level, level - 1, "full fast frames still upgrade");
});

test("stale GPU samples from before an idle restore cannot re-degrade full quality", () => {
  const start = initialQuality();
  const dropped = times(2, start, 30);
  assert.equal(dropped.level, 1);
  assert.equal(dropped.epoch, 1);
  const restored = reduceQuality(dropped, { type: "idle" });
  assert.equal(restored.level, 0);
  assert.equal(restored.epoch, 2);
  // Two slow samples captured at level 0 / epoch 0 before the drop arrive after idle restore.
  let s = reduceQuality(restored, { type: "gpuSample", level: 0, epoch: start.epoch, ms: 30, cpu: 0, upload: 0 });
  s = reduceQuality(s, { type: "gpuSample", level: 0, epoch: start.epoch, ms: 30, cpu: 0, upload: 0 });
  assert.equal(s, restored, "stale epoch samples must be ignored even when level matches again");
  // Fresh samples from the restored epoch still govern normally.
  s = reduceQuality(s, { type: "gpuSample", level: 0, epoch: restored.epoch, ms: 30, cpu: 0, upload: 0 });
  s = reduceQuality(s, { type: "gpuSample", level: 0, epoch: restored.epoch, ms: 30, cpu: 0, upload: 0 });
  assert.equal(s.level, 1);
});
