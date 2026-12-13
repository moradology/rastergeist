import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { checkWideStack, overlapByStep, pairedInterval, summarizePairs, summarizeStep } from "./paired_ci.mjs";
import { recording } from "./mosaic_replay.mjs";

test("two-sided median CI needs six pairs at 95% and retains ties", () => {
  assert.deepEqual(pairedInterval([-5, -4, -3, -2, -1]), { interval: null, verdict: "inconclusive" });
  assert.deepEqual(pairedInterval([-5, -4, -6, -3, -2, -1]), { interval: [-6, -1], verdict: "improved" });
  assert.deepEqual(pairedInterval([1, 4, 2, 5, 3, 6]), { interval: [1, 6], verdict: "regressed" });
  assert.equal(pairedInterval([0, 1, 2, 3, 4, 5]).verdict, "inconclusive");
  assert.throws(() => pairedInterval([NaN]));
});

test("adjust for the number of steps in the route", () => {
  const deltas = [...Array(11).fill(-2), 5];
  assert.deepEqual(pairedInterval(deltas).interval, [-2, -2]);
  assert.deepEqual(pairedInterval(deltas, 12), { interval: [-2, 5], verdict: "inconclusive" });
});

test("pair before taking the median and flag directional A/A noise separately", () => {
  const pairs = [10, 50, 100, 10, 50, 100].map(ms => ({
    oracle: { ms }, candidate: { ms: ms === 50 ? 2 : ms - 1 },
  }));
  assert.deepEqual(summarizePairs(pairs, 1), {
    pairedMedianMs: -1, intervalMs: [-48, -1], verdict: "improved",
  });
  const control = summarizePairs(pairs, 1, true);
  assert.equal(control.controlVerdict, "improved");
  assert.equal(control.verdict, "inconclusive");
  assert.equal(pairedInterval(Array(12).fill(0)).verdict, "inconclusive");
});

test("charge overlap once per new read across steps, separately per asset", () => {
  assert.deepEqual(overlapByStep([
    [0, "a", 20, 30], [0, "a", 0, 10], [1, "a", 5, 25], [1, "b", 5, 25],
    [2, "a", 0, 30], [3, "a", 30, 40], [4, "a", 25, 35], [4, "a", 25, 35],
  ], 5), [0, 10, 30, 0, 20]);
});

test("offline replay matches STAC bodies, splits and joins ranges, and rejects holes", async t => {
  const dir = await mkdtemp(join(tmpdir(), "mosaic-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const capture = await recording(dir, true);
  function request(store, range, post = null) {
    return store.serve({
      request: () => ({
        method: () => post ? "POST" : "GET", url: () => "https://example.org/data",
        postData: () => post, headers: () => ({ range }),
      }),
      fetch: async () => {
        assert.equal(store, capture, "replay must stay offline");
        const [start, end] = range ? range.slice(6).split("-").map(Number) : [0, 9];
        return {
          status: () => range ? 206 : 200,
          headers: () => range ? { etag: "v1", "content-range": `bytes ${start}-${end}/10` } : {},
          body: async () => Buffer.from("0123456789").subarray(start, end + 1),
          dispose: async () => {},
        };
      },
      fulfill: response => response,
    });
  }
  await request(capture, undefined, "search");
  await request(capture, "bytes=0-3");
  await request(capture, "bytes=4-7");
  await capture.save();
  const replay = await recording(dir, false);
  assert.equal((await request(replay, undefined, "search")).body.toString(), "0123456789");
  await assert.rejects(request(replay, undefined, "other"), /Incomplete replay/);
  const joined = await request(replay, "bytes=2-6");
  assert.equal(joined.headers["content-range"], "bytes 2-6/10");
  assert.equal(joined.body.toString(), "23456");
  await assert.rejects(request(replay, "bytes=7-9"), /Incomplete replay/);
});

test("wide64 tolerates a rolling catalog but still requires two distinct assets per scene", () => {
  const stack = scenes => ({ scenes, check: { sources: Array.from({ length: scenes * 2 }, (_, i) => String(i)) } });
  for (const scenes of [32, 45, 64]) checkWideStack(stack(scenes));
  assert.throws(() => checkWideStack(stack(31)), /at least 32/);
  const duplicate = stack(45);
  duplicate.check.sources[1] = "0";
  assert.throws(() => checkWideStack(duplicate), /distinct/);
});

test("step summaries retain the ratio and report interactive medians without imputing missing values", () => {
  const row = n => ({ ms: n, draws: n, firstEmitMs: n, overlapBytes: n * 10, gpuBytes: n * 20 });
  const pairs = [{ oracle: row(8), candidate: row(2) }, { oracle: row(12), candidate: row(6) }];
  pairs[0].candidate.firstEmitMs = null;
  assert.deepEqual(summarizeStep(pairs, 0), {
    oracleMs: 10, candidateMs: 4, ratio: 0.4,
    draws: { oracle: 10, candidate: 4 }, firstEmitMs: { oracle: 10, candidate: null },
    overlapBytes: { oracle: 100, candidate: 40 }, gpuBytes: { oracle: 200, candidate: 80 },
  });
  assert.equal(summarizeStep(pairs, 3).verdict, "inconclusive");
});
