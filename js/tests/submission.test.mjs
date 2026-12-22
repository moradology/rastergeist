// Unit tests for the host submission record (js/host/submission.js): the replay token, its epoch
// and the re-plan timer. No WASM or GL.

import { test } from "node:test";
import assert from "node:assert/strict";
import { Submission } from "../host/submission.js";

const PLANNED = Object.freeze({ kind: "mosaic", bilinear: false, lutOpaque: true });
const make = () => new Submission((msg) => msg.type === "viewport3857" ? "patches" : "mosaic");
const submitted = (msg = { type: "native", vmin: 0 }) => {
  const s = make();
  s.prepare(msg);
  return s;
};

test("a submit is prepared, then accepted with what the engine planned", () => {
  const s = make();
  assert.equal(s.token, null);
  const msg = { type: "native" };
  s.prepare(msg);
  assert.deepEqual(s.token, { msg, epoch: 1, kind: "mosaic", phase: "prepared", planned: null });
  assert.equal(s.token.msg, msg, "the message is kept by reference");
  assert.ok(Object.isFrozen(s.token));
  s.accept(PLANNED);
  assert.deepEqual(s.token, { msg, epoch: 1, kind: "mosaic", phase: "accepted", planned: PLANNED });
  assert.ok(Object.isFrozen(s.token));
  s.prepare(msg);
  assert.deepEqual(s.token, { msg, epoch: 2, kind: "mosaic", phase: "prepared", planned: null },
    "the host's next submit starts over, even with the same message");
});

test("a resubmit keeps the epoch and phase, and the token itself if nothing changed", () => {
  const s = submitted();
  s.accept(PLANNED);
  const before = s.token;
  s.resubmit(before.msg);
  assert.equal(s.token, before);
  const msg = { type: "viewport3857" };
  s.resubmit(msg);
  assert.deepEqual(s.token, { msg, epoch: 1, kind: "patches", phase: "accepted", planned: PLANNED });
  assert.equal(before.kind, "mosaic", "a captured token never changes");
});

test("amend restyles the message in place and re-derives its kind", () => {
  const s = submitted();
  s.accept(PLANNED);
  const { msg } = s.token;
  s.amend({ vmin: 5 });
  assert.deepEqual(s.token, { msg: { type: "native", vmin: 5 }, epoch: 1, kind: "mosaic", phase: "accepted", planned: PLANNED });
  assert.equal(msg.vmin, 0, "the host's message is not mutated");
  s.amend({ type: "viewport3857" });
  assert.equal(s.token.kind, "patches");
});

test("one-shot flags are consumed once, from the token only", () => {
  const msg = { type: "native", coldReload: true, forceReplay: false, force: true, vmin: 1 };
  const s = submitted(msg);
  s.consumeOneShot();
  assert.deepEqual(s.token.msg, { type: "native", vmin: 1 });
  assert.equal(s.token.epoch, 1);
  assert.equal(msg.coldReload, true, "the run in progress still sees its flags");
  const cleaned = s.token;
  s.consumeOneShot();
  assert.equal(s.token, cleaned, "nothing to consume keeps the token");
});

for (const flag of ["coldReload", "forceReplay", "force"]) {
  test(`${flag} alone is consumed`, () => {
    const s = submitted({ type: "native", coldReload: false, forceReplay: false, force: false, [flag]: true, vmin: 1 });
    s.consumeOneShot();
    assert.deepEqual(s.token.msg, { type: "native", vmin: 1 });
  });
}

test("replan changes only the planned state", () => {
  const s = submitted();
  s.accept(PLANNED);
  const { msg } = s.token;
  const next = { ...PLANNED, bilinear: true };
  s.replan(next);
  assert.deepEqual(s.token, { msg, epoch: 1, kind: "mosaic", phase: "accepted", planned: next });
});

test("reject forgets its own submit, never a later one", () => {
  const s = submitted();
  const { epoch } = s.token;
  s.prepare({ type: "native" });
  const later = s.token;
  s.reject(epoch);
  assert.equal(s.token, later);
  s.reject(later.epoch);
  assert.equal(s.token, null);
  s.prepare({ type: "native" });
  assert.equal(s.token.epoch, 3, "an epoch is never reused");
});

test("without a submit, transitions of the retained query do nothing", () => {
  const s = make();
  s.accept(PLANNED);
  s.replan(PLANNED);
  s.amend({ vmin: 1 });
  s.consumeOneShot();
  s.reject(undefined);
  s.forget();
  s.cancelReplan();
  assert.equal(s.token, null);
});

test("a re-plan runs once, later, with the token as restyled by then", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const s = submitted();
  const calls = [];
  s.scheduleReplan(() => calls.push("superseded"));
  s.scheduleReplan((token) => calls.push(token));
  s.amend({ vmin: 7 });
  s.resubmit({ ...s.token.msg });
  assert.deepEqual(calls, [], "never synchronously");
  t.mock.timers.tick(0);
  assert.deepEqual(calls, [s.token]);
  assert.equal(calls[0].msg.vmin, 7);
  t.mock.timers.tick(10);
  assert.equal(calls.length, 1);
});

test("a re-plan can schedule the next one", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const s = submitted();
  let runs = 0;
  s.scheduleReplan(() => { runs++; s.scheduleReplan(() => runs++); });
  t.mock.timers.tick(1);
  t.mock.timers.tick(1);
  assert.equal(runs, 2);
});

test("a re-plan of a replaced submit never runs, even if its timer still fires", (t) => {
  // Clearing the timer already stops it, so call the captured callbacks to test the epoch check.
  const fired = [];
  t.mock.method(globalThis, "setTimeout", (fn) => fired.push(fn));
  t.mock.method(globalThis, "clearTimeout", () => {});
  const s = submitted();
  const calls = [];
  s.scheduleReplan((token) => calls.push(["old", token]));
  s.prepare({ type: "native", vmin: 9 });
  s.scheduleReplan((token) => calls.push(["new", token]));
  const [stale, live] = fired;
  stale();
  assert.deepEqual(calls, []);
  live();
  assert.deepEqual(calls, [["new", s.token]]);
});

for (const [name, displace, retained] of [
  ["a new submit", (s) => s.prepare({ type: "native" }), true],
  ["reject", (s) => s.reject(s.token.epoch), false],
  ["forget", (s) => s.forget(), false],
  ["closeScope", (s) => s.closeScope(), false],
  ["cancelReplan", (s) => s.cancelReplan(), true],
]) {
  test(`${name} drops a pending re-plan and ${retained ? "keeps a" : "leaves no"} query`, (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const s = submitted();
    s.scheduleReplan(() => assert.fail("a dropped re-plan ran"));
    displace(s);
    assert.equal(s.token !== null, retained);
    t.mock.timers.tick(10);
  });
}
