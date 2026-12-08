import { test } from "node:test";
import assert from "node:assert/strict";
import { matchFetchTiming, networkSample, timingTracker } from "./fetch_timing.mjs";

const resource = startTime => ({ initiatorType: "fetch", startTime, requestStart: startTime + 15,
  responseStart: startTime + 20, responseEnd: startTime + 40, transferSize: 65536 });

test("out-of-order responses at one URL use the issuing fetch's entry and wire RTT", () => {
  const early = resource(10), late = resource(12);
  const entries = [late, early];
  assert.equal(matchFetchTiming(entries, 11.9, 12), late);
  assert.equal(matchFetchTiming(entries, 10, 10.1), early);
  assert.equal(matchFetchTiming(entries, 10, 12), null);
  assert.deepEqual(networkSample(early, false, 9, 40, 60), { rtt: 5, start: 30, end: 50 });
});

test("HTTP cache observations and missing timing entries are discarded", () => {
  for (const entry of [null, { ...resource(1), deliveryType: "cache" },
      { ...resource(1), transferSize: 0 }]) {
    assert.equal(networkSample(entry, false, 1, 10, 20), null);
  }
  assert.equal(networkSample({ transferSize: 0, requestStart: 0 }, true, 1, 10, 20), null);
});

test("TAO-redacted transfers use wall-clock TTFB and exposed responseEnd", () => {
  const opaque = { transferSize: 0, requestStart: 0, responseStart: 0, responseEnd: 39 };
  assert.equal(networkSample(opaque, false, 2, 21, 50), null);
  assert.deepEqual(networkSample({ ...opaque, transferSize: 65536 }, false, 2, 21, 50),
    { rtt: 19, start: 21, end: 39 });
  assert.deepEqual(networkSample(opaque, false, 2, 21, 50, true), { rtt: 19, start: 21, end: 39 });
});

test("buffer rollover retains active entries and rejects indistinguishable requests", () => {
  let buffer = [], full, size;
  const t = timingTracker({
    setResourceTimingBufferSize(n) { size = n; },
    addEventListener(event, cb) { assert.equal(event, "resourcetimingbufferfull"); full = cb; },
    getEntriesByName(url) { return buffer.filter(e => e.name === url); },
    clearResourceTimings() { buffer = []; },
  });
  assert.ok(size > 250);
  const a = t.track("url", 10, 11);
  const b = t.track("url", 12, 12);
  const c = t.track("url", 12, 13);
  buffer.push({ ...resource(10), name: "url" }, { ...resource(12), name: "url" });
  full();
  assert.equal(t.entry(a).startTime, 10);
  assert.equal(t.entry(b), null);
  assert.equal(t.entry(c), null);
  for (const ticket of [a, b, c]) t.release(ticket);
});

test("touching issue windows retain entries strictly inside each window", () => {
  const entries = [resource(10), resource(11), resource(12)];
  const t = timingTracker({ getEntriesByName: () => entries });
  const a = t.track("url", 10, 11), b = t.track("url", 11, 12);
  assert.equal(t.entry(a), entries[0]);
  assert.equal(t.entry(b), entries[2]);
  t.release(a);
  t.release(b);
});
