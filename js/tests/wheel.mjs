import { strict as assert } from "node:assert";
import test from "node:test";
import { wheelSubmitDelay } from "../host/wheel.js";

test("wheel debounce preserves idle latency and caps continuous motion", () => {
  assert.equal(wheelSubmitDelay(Infinity), 110);
  assert.equal(wheelSubmitDelay(1000), 110);
  for (const gap of [0, 16, 35, 120, 130]) {
    const delay = wheelSubmitDelay(gap);
    assert.ok(delay > gap && delay <= 145);
  }
  assert.ok(wheelSubmitDelay(180) < wheelSubmitDelay(120));
});

test("two close packets form one trailing submit across a short pause", () => {
  const submits = [];
  let previous = -Infinity, deadline = Infinity;
  for (const now of [0, 35, 70, 105, 140, 270, 305, 340, 375, 410]) {
    if (deadline <= now) submits.push(deadline);
    deadline = now + wheelSubmitDelay(now - previous);
    previous = now;
  }
  submits.push(deadline);
  assert.deepEqual(submits, [555]);
});
