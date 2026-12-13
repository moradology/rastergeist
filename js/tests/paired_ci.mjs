import assert from "node:assert/strict";

function median(values) {
  const sorted = values.toSorted((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return (sorted[mid] + sorted[sorted.length - 1 - mid]) / 2;
}

// Invert a two-sided sign test. Under the median null the tail up to
// rank k-1 has probability sum(C(n,j), j < k) / 2^n. Keep ties as zeros.
export function pairedInterval(deltas, comparisons = 1) {
  const n = deltas.length;
  assert.ok(n > 0 && n <= 500 && Number.isSafeInteger(comparisons) && comparisons > 0 && deltas.every(Number.isFinite));
  const sorted = deltas.toSorted((a, b) => a - b);
  let mass = 2 ** -n, tail = 0, k = 0;
  while (2 * (tail + mass) * comparisons <= 0.05) {
    tail += mass;
    k++;
    mass *= (n - k + 1) / k;
  }
  if (!k) return { interval: null, verdict: "inconclusive" };
  const low = sorted[k - 1], high = sorted[n - k];
  return {
    interval: [low, high],
    verdict: high < 0 ? "improved" : low > 0 ? "regressed" : "inconclusive",
  };
}

// Keep control signals visible, but never claim a speedup from a same-build pair.
export function summarizePairs(pairs, comparisons, aa = false) {
  const deltas = pairs.map(({ candidate, oracle }) => candidate.ms - oracle.ms);
  const { interval, verdict } = pairedInterval(deltas, comparisons);
  return {
    pairedMedianMs: median(deltas), intervalMs: interval,
    ...(aa ? { verdict: "inconclusive", controlVerdict: verdict } : { verdict }),
  };
}

export function summarizeStep(pairs, comparisons, aa) {
  function medians(key) {
    const result = {};
    for (const side of ["oracle", "candidate"]) {
      const values = pairs.map(pair => pair[side][key]);
      result[side] = values.every(Number.isFinite) ? median(values) : null;
    }
    return result;
  }
  const { oracle: oracleMs, candidate: candidateMs } = medians("ms");
  return {
    oracleMs, candidateMs, ratio: candidateMs / oracleMs,
    draws: medians("draws"), firstEmitMs: medians("firstEmitMs"),
    overlapBytes: medians("overlapBytes"), gpuBytes: medians("gpuBytes"),
    ...(comparisons ? summarizePairs(pairs, comparisons, aa) : {}),
  };
}

// Run after timing. Count bytes requested again, including partial overlaps.
// A range covered by multiple previous reads is counted once per new request.
export function overlapByStep(requests, steps) {
  const byUrl = new Map();
  const bytes = Array(steps).fill(0);
  for (const [step, url, start, end] of requests) {
    const intervals = byUrl.get(url) ?? [];
    let lo = start, hi = end;
    const next = [];
    for (const [a, b] of intervals) {
      if (b < start || a > end) {
        next.push([a, b]);
        continue;
      }
      bytes[step] += Math.min(end, b) - Math.max(start, a);
      lo = Math.min(lo, a);
      hi = Math.max(hi, b);
    }
    next.push([lo, hi]);
    byUrl.set(url, next);
  }
  return bytes;
}

export function checkWideStack(result) {
  assert.ok(result.scenes >= 32, "wide64 requires at least 32 scenes");
  assert.equal(new Set(result.check.sources).size, result.scenes * 2, "Expected distinct red and NIR assets for every scene");
}
