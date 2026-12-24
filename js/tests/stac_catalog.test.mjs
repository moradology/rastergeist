// LazyStacCatalog production behaviour (in-flight dedup, abort/timeout, LRU bounds, honest
// coverage, precomputed metadata) and mosaic.ts <-> mosaic.js/mosaic.d.ts parity.
// Run: node --test js/tests/stac_catalog.test.mjs

import { test, describe } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

import {
  LazyStacCatalog, MAX_STAC_GRID_LEVEL, bounds3857ToBbox4326, bboxTo3857, epsg3857ToLonLat, isAbortError, isTimeoutError, lonLatTo3857, searchStac,
} from "../stac/mosaic.js";

function makeItem(id, bbox = [-120.6, 38.7, -119.7, 39.4], { cloud = 5, datetime = "2026-10-15T18:50:00Z" } = {}) {
  const band = [{ scale: 0.0001, offset: -0.1, nodata: 0 }];
  const type = "image/tiff; application=geotiff; profile=cloud-optimized";
  return {
    id,
    type: "Feature",
    bbox,
    properties: { datetime, "eo:cloud_cover": cloud, "grid:code": `G-${id}`, "proj:epsg": 32610 },
    assets: {
      red: { href: `https://e.test/${id}/B04.tif`, type, "raster:bands": band },
      nir: { href: `https://e.test/${id}/B08.tif`, type, "raster:bands": band },
    },
  };
}

const ok = (features) => ({ ok: true, status: 200, statusText: "OK", json: async () => ({ type: "FeatureCollection", features }) });

/** fetch double whose responses are released manually; records each call's body and signal. */
function deferredFetch() {
  const calls = [];
  const fetchImpl = (url, init) => new Promise((resolve, reject) => {
    calls.push({ url, body: JSON.parse(init.body), signal: init.signal, respond: (f) => resolve(ok(f)), fail: reject });
  });
  return { calls, fetchImpl };
}

const flush = () => new Promise((r) => setImmediate(r));
const [tx0, ty0] = lonLatTo3857(-120.3, 38.9);
const [tx1, ty1] = lonLatTo3857(-119.9, 39.2);
const TAHOE = [tx0, ty0, tx1, ty1];
const inner = (b, d = 1000) => [b[0] + d, b[1] + d, b[2] - d, b[3] - d];
const shift = (b, dx) => [b[0] + dx, b[1], b[2] + dx, b[3]];

describe("in-flight request dedup", () => {
  test("concurrent calls for the same or a covered region share one POST", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ endpoint: "https://e.test/search", fetchImpl, padFraction: 0.3 });
    const a = catalog.ensureCoverage(TAHOE);
    const b = catalog.ensureCoverage(TAHOE);
    const c = catalog.ensureCoverage(inner(TAHOE));
    // A different cloud cap is a different search.
    const d = catalog.ensureCoverage(TAHOE, { maxCloudCover: 20 });
    await flush();
    assert.equal(calls.length, 2);
    assert.equal(catalog.pendingRequests, 2);
    assert.equal(catalog.sharedRequests, 2);
    calls[0].respond([makeItem("A")]);
    calls[1].respond([makeItem("B")]);
    const [ra, rb, rc, rd] = await Promise.all([a, b, c, d]);
    assert.deepEqual([ra.fetched, ra.shared, ra.added], [true, false, 1]);
    assert.deepEqual([rb.fetched, rb.shared, rb.added], [true, true, 1]);
    assert.equal(rc.shared, true);
    assert.equal(rd.shared, false);
    assert.equal(catalog.stacQueries, 2);
    assert.equal(catalog.pendingRequests, 0);
    // Now covered: zero network.
    assert.equal((await catalog.ensureCoverage(inner(TAHOE))).fetched, false);
    assert.equal(calls.length, 2);
  });

  test("a viewport outside the in-flight padded region issues its own search", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, padFraction: 0.1 });
    const a = catalog.ensureCoverage(TAHOE);
    const b = catalog.ensureCoverage(shift(TAHOE, 500000));
    await flush();
    assert.equal(calls.length, 2);
    calls.forEach((c, i) => c.respond([makeItem(`I${i}`)]));
    await Promise.all([a, b]);
  });
});

describe("abort and timeout", () => {
  test("a shared search survives until every waiter abandons it", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl });
    const ca = new AbortController();
    const a = catalog.ensureCoverage(TAHOE, { signal: ca.signal });
    const b = catalog.ensureCoverage(TAHOE); // no signal: keeps the search alive
    await flush();
    ca.abort();
    await assert.rejects(a, (e) => isAbortError(e) && !isTimeoutError(e));
    assert.equal(calls[0].signal.aborted, false);
    calls[0].respond([makeItem("A")]);
    assert.equal((await b).added, 1);

    const c1 = new AbortController(), c2 = new AbortController();
    const x = catalog.ensureCoverage(shift(TAHOE, 900000), { signal: c1.signal });
    const y = catalog.ensureCoverage(shift(TAHOE, 900000), { signal: c2.signal });
    await flush();
    assert.equal(calls.length, 2);
    c1.abort();
    assert.equal(calls[1].signal.aborted, false);
    c2.abort();
    await assert.rejects(x, { name: "AbortError" });
    await assert.rejects(y, { name: "AbortError" });
    assert.equal(calls[1].signal.aborted, true);
    assert.equal(catalog.pendingRequests, 0);
    // A response that arrives anyway (fetch ignored the signal) never enters the cache.
    calls[1].respond([makeItem("LATE", [-112, 36, -111, 37])]);
    await flush();
    assert.equal(catalog.size, 1);
    assert.equal(catalog.isCovered(shift(TAHOE, 900000)), false);
  });

  test("a caller's own abort reason is preserved; an aborted signal never fetches", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl });
    const pre = new AbortController();
    pre.abort();
    await assert.rejects(catalog.ensureCoverage(TAHOE, { signal: pre.signal }), { name: "AbortError" });
    assert.equal(calls.length, 0);
    const custom = new AbortController();
    const p = catalog.ensureCoverage(TAHOE, { signal: custom.signal });
    custom.abort(new RangeError("viewport superseded"));
    await assert.rejects(p, RangeError);
  });

  test("timeoutMs rejects every waiter with a TimeoutError and aborts the fetch", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, timeoutMs: 15 });
    const a = catalog.ensureCoverage(TAHOE);
    const b = catalog.ensureCoverage(TAHOE);
    await assert.rejects(a, (e) => isTimeoutError(e) && !isAbortError(e) && /timed out after 15 ms/.test(e.message));
    await assert.rejects(b, { name: "TimeoutError" });
    assert.equal(calls.length, 1);
    assert.equal(calls[0].signal.aborted, true);
    assert.equal(catalog.pendingRequests, 0);
    // Per-call override, and the next attempt starts a fresh search.
    const c = catalog.ensureCoverage(TAHOE, { timeoutMs: 0 });
    await flush();
    assert.equal(calls.length, 2);
    calls[1].respond([makeItem("A")]);
    assert.equal((await c).fetched, true);
  });

  test("abort() and clear() reject pending waiters", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl });
    const a = catalog.ensureCoverage(TAHOE);
    await flush();
    catalog.abort();
    await assert.rejects(a, { name: "AbortError" });
    const b = catalog.ensureCoverage(TAHOE);
    await flush();
    catalog.clear();
    await assert.rejects(b, { name: "AbortError" });
    assert.ok(calls.every((c) => c.signal.aborted));
  });

  test("searchStac forwards the signal to fetch", async () => {
    let seen;
    const ac = new AbortController();
    await searchStac("https://e.test/search", {}, async (_u, init) => { seen = init.signal; return ok([]); }, { signal: ac.signal });
    assert.equal(seen, ac.signal);
  });
});

describe("searchStac timeoutMs", () => {
  const hang = () => { const seen = []; return { seen, fetchImpl: (_u, init) => { seen.push(init.signal); return new Promise(() => {}); } }; };

  test("rejects with a TimeoutError even if fetch ignores its signal, and aborts that signal", async () => {
    const { seen, fetchImpl } = hang();
    const t0 = Date.now();
    await assert.rejects(searchStac("https://e.test/search", {}, fetchImpl, { timeoutMs: 15 }),
      (e) => isTimeoutError(e) && !isAbortError(e) && /timed out after 15 ms/.test(e.message));
    assert.ok(Date.now() - t0 < 1000);
    assert.equal(seen[0].aborted, true);
  });

  test("the timeout also bounds a slow body", async () => {
    const fetchImpl = async () => ({ ok: true, status: 200, statusText: "OK", json: () => new Promise(() => {}) });
    await assert.rejects(searchStac("https://e.test/search", {}, fetchImpl, { timeoutMs: 10 }), isTimeoutError);
  });

  test("a caller signal still aborts a timed search, with its own reason", async () => {
    const { seen, fetchImpl } = hang();
    const ac = new AbortController();
    const p = searchStac("https://e.test/search", {}, fetchImpl, { signal: ac.signal, timeoutMs: 60000 });
    const reason = new Error("user left");
    ac.abort(reason);
    await assert.rejects(p, (e) => e === reason);
    assert.equal(seen[0].aborted, true);
    const pre = new AbortController();
    pre.abort();
    await assert.rejects(searchStac("https://e.test/search", {}, fetchImpl, { signal: pre.signal, timeoutMs: 50 }), isAbortError);
    assert.equal(seen.length, 1, "an already-aborted signal never fetches");
  });

  test("a fast response resolves and clears the timer; 0/Infinity disable the timeout", async () => {
    const fetchImpl = async () => ok([makeItem("A")]);
    const fc = await searchStac("https://e.test/search", {}, fetchImpl, { timeoutMs: 60000 });
    assert.deepEqual(fc.features.map((f) => f.id), ["A"]);
    for (const timeoutMs of [0, Infinity]) {
      let seen = "unset";
      await searchStac("https://e.test/search", {}, async (_u, init) => { seen = init.signal; return ok([]); }, { timeoutMs });
      assert.equal(seen, undefined);
    }
  });
});

describe("coverage is keyed by search parameters", () => {
  const cloudOf = (call) => call.body.query?.["eo:cloud_cover"]?.lte;

  test("a stricter cloud cap never covers a looser one; a complete looser search covers stricter", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, padFraction: 0.3 });
    const strict = catalog.ensureCoverage(TAHOE, { maxCloudCover: 50 });
    await flush();
    calls[0].respond([makeItem("A", undefined, { cloud: 40 })]);
    assert.equal((await strict).fetched, true);
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 50 }), true);
    assert.equal(catalog.isCovered(inner(TAHOE), { maxCloudCover: 50 }), true);
    // Widening 50 -> 80 (or dropping the cap) must re-query: the 50% search could not see those items.
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 80 }), false);
    assert.equal(catalog.isCovered(TAHOE), false);
    const wide = catalog.ensureCoverage(TAHOE, { maxCloudCover: 80 });
    await flush();
    assert.equal(calls.length, 2);
    assert.equal(cloudOf(calls[1]), 80);
    calls[1].respond([makeItem("A", undefined, { cloud: 40 }), makeItem("B", undefined, { cloud: 70 })]);
    const r = await wide;
    assert.deepEqual([r.fetched, r.added], [true, 1]);
    // The complete 80% search is a superset of any stricter search over the same area.
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 30 }), true);
    assert.equal((await catalog.ensureCoverage(inner(TAHOE), { maxCloudCover: 65 })).fetched, false);
    assert.equal(calls.length, 2);
    // ...but still not of an uncapped search.
    assert.equal(catalog.isCovered(TAHOE), false);
    // The stricter 50% region was merged into the looser one that answers for it.
    assert.equal(catalog.regionCount, 1);
  });

  test("a truncated looser search only covers its exact parameters", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, limit: 2 });
    const p = catalog.ensureCoverage(TAHOE, { maxCloudCover: 80 });
    await flush();
    calls[0].respond([makeItem("A"), makeItem("B")]); // returned == limit: maybe truncated
    await p;
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 80 }), true);
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 30 }), false);
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 80, limit: 3 }), false);
    // A stricter request re-queries rather than trusting the possibly truncated page.
    const strict = catalog.ensureCoverage(TAHOE, { maxCloudCover: 30 });
    await flush();
    assert.equal(calls.length, 2);
    calls[1].respond([makeItem("A")]);
    assert.equal((await strict).fetched, true);
  });

  test("numberMatched marks a full page complete or a short page truncated", async () => {
    for (const [features, numberMatched, complete] of [[2, 2, true], [1, 5, false]]) {
      const fetchImpl = async () => ({
        ok: true, status: 200, statusText: "OK",
        json: async () => ({ features: Array.from({ length: features }, (_, i) => makeItem("I" + i)), numberMatched }),
      });
      const catalog = new LazyStacCatalog({ fetchImpl, limit: 2 });
      await catalog.ensureCoverage(TAHOE, { maxCloudCover: 80 });
      assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 30 }), complete, `${features}/${numberMatched}`);
      assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 80 }), true);
    }
  });

  test("datetime and limit are part of the key; in-flight sharing needs identical parameters", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, datetime: "2026-01-01/2026-12-31" });
    const a = catalog.ensureCoverage(TAHOE);
    const b = catalog.ensureCoverage(TAHOE, { datetime: "2025-01-01/2025-12-31" });
    const c = catalog.ensureCoverage(TAHOE, { maxCloudCover: 20 }); // stricter: cannot join the uncapped search
    await flush();
    assert.equal(calls.length, 3);
    assert.equal(calls[0].body.datetime, "2026-01-01/2026-12-31");
    assert.equal(calls[1].body.datetime, "2025-01-01/2025-12-31");
    for (const call of calls) call.respond([]);
    await Promise.all([a, b, c]);
    assert.equal(catalog.isCovered(TAHOE, { datetime: "2025-01-01/2025-12-31" }), true);
    assert.equal(catalog.isCovered(TAHOE, { datetime: "2024-01-01/2024-12-31" }), false);
    // The complete uncapped search (default datetime) covers any cloud cap and any limit.
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 5, limit: 1 }), true);
  });

  test("a base query cloud constraint is replaced, never silently assumed", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const base = { "eo:cloud_cover": { lt: 20 }, platform: { eq: "sentinel-2a" } };
    const catalog = new LazyStacCatalog({ fetchImpl, query: base });
    const a = catalog.ensureCoverage(TAHOE);
    await flush();
    assert.deepEqual(calls[0].body.query, base);
    calls[0].respond([]);
    await a;
    assert.equal(catalog.isCovered(TAHOE), true);
    // A pushed-down cap replaces the base cloud constraint, so it is a different search.
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 10 }), false);
    const b = catalog.ensureCoverage(TAHOE, { maxCloudCover: 50 });
    await flush();
    assert.deepEqual(calls[1].body.query, { platform: { eq: "sentinel-2a" }, "eo:cloud_cover": { lte: 50 } });
    calls[1].respond([]);
    await b;
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 10 }), true);
  });

  test("addItems coverage is keyed by its query; a stricter region never absorbs a looser one", () => {
    const catalog = new LazyStacCatalog({ fetchImpl: async () => ok([]) });
    catalog.addItems([makeItem("A")], TAHOE, { maxCloudCover: 80 });
    catalog.addItems([makeItem("B")], [TAHOE[0] - 1e5, TAHOE[1] - 1e5, TAHOE[2] + 1e5, TAHOE[3] + 1e5], { maxCloudCover: 30 });
    assert.equal(catalog.regionCount, 2);
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 80 }), true);
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 50 }), true);
    assert.equal(catalog.isCovered(shift(TAHOE, 50000), { maxCloudCover: 50 }), false);
    assert.equal(catalog.isCovered(shift(TAHOE, 50000), { maxCloudCover: 30 }), true);
    // An uncapped, complete region over everything absorbs both.
    catalog.addItems([], [TAHOE[0] - 2e5, TAHOE[1] - 2e5, TAHOE[2] + 2e5, TAHOE[3] + 2e5]);
    assert.equal(catalog.regionCount, 1);
    assert.equal(catalog.isCovered(TAHOE), true);
  });

  test("visibleItems and buildVisibleMosaic filter by the requested parameters", () => {
    const catalog = new LazyStacCatalog({ fetchImpl: async () => ok([]) });
    const items = [
      makeItem("clear", undefined, { cloud: 10, datetime: "2026-03-01T00:00:00Z" }),
      makeItem("cloudy", undefined, { cloud: 60, datetime: "2026-07-01T00:00:00Z" }),
      makeItem("unknown", undefined, { cloud: 5, datetime: "2025-07-01T00:00:00Z" }),
    ];
    delete items[2].properties["eo:cloud_cover"];
    const ranged = makeItem("ranged", undefined, { cloud: 1 });
    ranged.properties.datetime = null;
    Object.assign(ranged.properties, { start_datetime: "2026-05-30T00:00:00Z", end_datetime: "2026-06-02T00:00:00Z" });
    catalog.addItems([...items, ranged], TAHOE);
    const ids = (q) => catalog.visibleItems(TAHOE, q).map((i) => i.id).sort();
    assert.deepEqual(ids(), ["clear", "cloudy", "ranged", "unknown"]);
    assert.deepEqual(ids({ maxCloudCover: 50 }), ["clear", "ranged"]);
    assert.deepEqual(ids({ datetime: "2026-01-01T00:00:00Z/2026-06-30T23:59:59Z" }), ["clear", "ranged"]);
    assert.deepEqual(ids({ datetime: "2026-06-01T00:00:00Z/.." }), ["cloudy", "ranged"]);
    assert.deepEqual(ids({ datetime: "../2025-12-31T00:00:00Z" }), ["unknown"]);
    assert.deepEqual(ids({ datetime: "2026-03-01T00:00:00Z" }), ["clear"]);
    assert.deepEqual(ids({ datetime: "not a date" }), ["clear", "cloudy", "ranged", "unknown"]);
    const built = catalog.buildVisibleMosaic(TAHOE, { query: { maxCloudCover: 50 }, filter: { dedupeByGridCode: false } });
    assert.deepEqual(built.scenes.map((s) => s.id).sort(), ["clear", "ranged"]);
  });
});

describe("bounded LRU cache and honest coverage", () => {
  const regionOf = (dx) => shift(TAHOE, dx);

  test("maxItems evicts the least recently used; visibility counts as use", () => {
    const catalog = new LazyStacCatalog({ maxItems: 3 });
    catalog.addItems([makeItem("a", [0, 0, 1, 1]), makeItem("b", [10, 0, 11, 1]), makeItem("c", [20, 0, 21, 1])]);
    assert.deepEqual(catalog.visibleItems(bboxTo3857([-1, -1, 2, 2])).map((i) => i.id), ["a"]);
    catalog.addItems([makeItem("d", [30, 0, 31, 1])]);
    assert.deepEqual(catalog.allItems().map((i) => i.id).sort(), ["a", "c", "d"]);
    assert.equal(catalog.evictedItems, 1);
    // Re-inserting refreshes recency too.
    catalog.addItems([makeItem("c", [20, 0, 21, 1])]);
    catalog.addItems([makeItem("e", [40, 0, 41, 1])]);
    assert.deepEqual(catalog.allItems().map((i) => i.id).sort(), ["c", "d", "e"]);
    assert.equal(catalog.size, 3);
  });

  test("evicting an item invalidates every region whose search returned it", () => {
    const catalog = new LazyStacCatalog({ maxItems: 3 });
    const r1 = regionOf(0), r2 = regionOf(800000);
    catalog.addItems([makeItem("a"), makeItem("b")], r1);
    catalog.addItems([makeItem("c")], r2);
    assert.ok(catalog.isCovered(inner(r1)) && catalog.isCovered(inner(r2)));
    catalog.addItems([makeItem("d")]); // evicts "a" (LRU)
    assert.equal(catalog.isCovered(inner(r1)), false);
    assert.equal(catalog.isCovered(inner(r2)), true);
    assert.equal(catalog.regionCount, 1);
  });

  test("contained regions merge into their container and keep invalidating it", () => {
    const catalog = new LazyStacCatalog({ maxItems: 3 });
    catalog.addItems([makeItem("small")], inner(TAHOE, 5000));
    catalog.addItems([makeItem("big")], TAHOE);
    assert.equal(catalog.regionCount, 1);
    catalog.addItems([makeItem("x"), makeItem("y")]); // evicts "small"
    assert.equal(catalog.isCovered(inner(TAHOE)), false);
    assert.equal(catalog.regionCount, 0);
  });

  test("maxRegions forgets the least recently hit region", () => {
    const catalog = new LazyStacCatalog({ maxRegions: 2 });
    catalog.addItems([], regionOf(0));
    catalog.addItems([], regionOf(1e6));
    assert.ok(catalog.isCovered(inner(regionOf(0)))); // touch: region 1e6 is now the oldest
    catalog.addItems([], regionOf(2e6));
    assert.equal(catalog.regionCount, 2);
    assert.equal(catalog.isCovered(inner(regionOf(1e6))), false);
    assert.ok(catalog.isCovered(inner(regionOf(0))));
    assert.ok(catalog.isCovered(inner(regionOf(2e6))));
  });

  test("an ensureCoverage response larger than maxItems never claims coverage", async () => {
    const catalog = new LazyStacCatalog({
      maxItems: 2,
      fetchImpl: async () => ok([makeItem("a"), makeItem("b"), makeItem("c")]),
    });
    await catalog.ensureCoverage(TAHOE);
    assert.equal(catalog.size, 2);
    assert.equal(catalog.isCovered(TAHOE), false);
  });
});

test("culling and sorting reuse metadata computed once on insert", () => {
  const catalog = new LazyStacCatalog();
  const items = Array.from({ length: 200 }, (_, i) =>
    makeItem(`S${i}`, [-121 + (i % 20) * 0.1, 38 + Math.floor(i / 20) * 0.1, -120.5 + (i % 20) * 0.1, 38.5 + Math.floor(i / 20) * 0.1],
      { cloud: i % 37, datetime: `2026-${String(1 + (i % 12)).padStart(2, "0")}-15T00:00:00Z` }));
  catalog.addItems(items);
  const view = bboxTo3857([-121, 38, -118, 40]);
  const counts = { log: 0, tan: 0, parse: 0 };
  const saved = { log: Math.log, tan: Math.tan, parse: Date.parse };
  Math.log = (x) => { counts.log++; return saved.log(x); };
  Math.tan = (x) => { counts.tan++; return saved.tan(x); };
  Date.parse = (s) => { counts.parse++; return saved.parse(s); };
  let built;
  try {
    assert.equal(catalog.visibleItems(view).length, 200);
    for (const sortBy of ["cloud", "newest"]) {
      built = catalog.buildVisibleMosaic(view, { filter: { sortBy, maxCloudCover: 30, dedupeByGridCode: false, maxScenes: 64 } });
    }
  } finally {
    Object.assign(Math, { log: saved.log, tan: saved.tan });
    Date.parse = saved.parse;
  }
  assert.deepEqual(counts, { log: 0, tan: 0, parse: 0 });
  assert.equal(built.scenes.length, 64);
  // Cached bounds are copied into results, never aliased.
  built.scenes[0].bounds3857[0] = 123;
  built.mosaic[0].bounds3857[0] = 456;
  const again = catalog.buildVisibleMosaic(view, { filter: { sortBy: "newest", maxCloudCover: 30, dedupeByGridCode: false, maxScenes: 64 } });
  assert.notEqual(again.scenes[0].bounds3857[0], 123);
  assert.notEqual(again.mosaic[0].bounds3857[0], 456);
});

const span = 2 * 20037508.342789244 / 2 ** MAX_STAC_GRID_LEVEL;
const grid = (w, s, e, n) => [w, s, e, n].map((v) => v * span);
const queryBbox = (...cellEdges) => bounds3857ToBbox4326(grid(...cellEdges));

test("a 25% east pan uses one disjoint column, while pans inside the same cells issue no POST", async () => {
  const requests = [];
  const catalog = new LazyStacCatalog({ padFraction: 0, fetchImpl: async (_url, init) => {
    requests.push(JSON.parse(init.body).bbox);
    return ok([]);
  } });
  const initial = await catalog.ensureCoverage(grid(0, 0, 4, 1));
  const pan = await catalog.ensureCoverage(grid(1, 0, 5, 1));
  assert.deepEqual(catalog.lastDelta, { cellsHit: 1, cellsQueried: 1, cellsShared: 0, cellsSaved: 1 });
  assert.deepEqual(requests, [queryBbox(0, 0, 4, 4), queryBbox(4, 0, 8, 4)]);
  const hit = await catalog.ensureCoverage(grid(1.1, 0.1, 4.8, 0.9));
  assert.equal(hit.fetched, false);
  assert.deepEqual([initial.cellsQueried, pan.cellsHit, pan.cellsQueried, hit.cellsSaved], [1, 1, 1, 2]);
  assert.deepEqual(catalog.deltaStats, { cellsHit: 3, cellsQueried: 2, cellsShared: 0, cellsSaved: 3 });
  catalog.lastDelta.cellsHit = 999; // Mutating a snapshot cannot change its source.
  assert.equal(catalog.lastDelta.cellsHit, 2);
  assert.equal(requests.length, 2);
});

test("L-shaped gaps become disjoint row runs and an overlapping waiter survives supersession", async () => {
  const net = deferredFetch();
  const catalog = new LazyStacCatalog({ ...net, padFraction: 0 });
  const ac = new AbortController();
  const first = catalog.ensureCoverage(grid(0, 0, 4, 4), { signal: ac.signal });
  const second = catalog.ensureCoverage(grid(1, 1, 5, 5));
  ac.abort();
  await assert.rejects(first, isAbortError);
  assert.deepEqual(catalog.lastDelta, { cellsHit: 0, cellsQueried: 3, cellsShared: 1, cellsSaved: 1 });
  assert.deepEqual(net.calls.map((call) => call.body.bbox),
    [queryBbox(0, 0, 4, 4), queryBbox(4, 0, 8, 4), queryBbox(0, 4, 8, 8)]);
  assert.equal(net.calls[0].signal.aborted, false);
  net.calls.forEach((call) => call.respond([]));
  const result = await second;
  assert.equal(result.shared, true);
  assert.equal(result.cellsShared, 1);
  assert.equal((await catalog.ensureCoverage(grid(1, 1, 5, 5))).fetched, false);
  assert.equal(net.calls.length, 3);
});

test("LRU eviction cuts only the evicted footprint out of an adaptive multi-cell POST", async () => {
  const requests = [];
  const west = makeItem("west", queryBbox(-0.9, 0.2, -0.1, 0.8));
  const east = makeItem("east", queryBbox(0.1, 0.2, 0.9, 0.8));
  const catalog = new LazyStacCatalog({ padFraction: 0, maxItems: 2, fetchImpl: async (_url, init) => {
    requests.push(JSON.parse(init.body).bbox);
    return ok(requests.length === 1 ? [west, east] : [west]);
  } });
  await catalog.ensureCoverage(grid(-1, 0, 1, 1));
  catalog.addItems([makeItem("other")]);
  assert.equal(catalog.isCovered(grid(-1, 0, 0, 1)), false);
  assert.equal(catalog.isCovered(grid(0, 0, 1, 1)), true);
  await catalog.ensureCoverage(grid(-1, 0, 1, 1));
  assert.deepEqual(requests, [queryBbox(-2, 0, 2, 2), queryBbox(-2, 0, 0, 2)]);
});

test("sticky priority survives a lower-cloud newcomer, grid-code deduplication, and the scene cap", () => {
  const catalog = new LazyStacCatalog();
  const visible = bboxTo3857([0, 0, 4, 1]);
  const east = bboxTo3857([1, 0, 5, 1]);
  const filter = { sortBy: "cloud", maxScenes: 2 };
  const ids = (view, opts = {}) => catalog.buildVisibleMosaic(view, { sticky: true, filter, ...opts }).scenes.map((s) => s.id);
  const incumbent = makeItem("old", [0, 0, 4, 1], { cloud: 5 });
  const newcomer = makeItem("new", [4.1, 0, 6, 1], { cloud: 4.9 });
  // Same footprint as the incumbent: footprint-aware deduplication keeps a same-code scene
  // that adds ground, so only a true duplicate is redundant.
  const duplicate = makeItem("same-grid", [0, 0, 4, 1], { cloud: 3 });
  duplicate.properties["grid:code"] = incumbent.properties["grid:code"];
  catalog.addItems([incumbent]);
  assert.deepEqual(ids(visible), ["old"]);
  catalog.addItems([newcomer, duplicate]);
  assert.deepEqual(ids(east), ["new", "old"]);
  catalog.rerank();
  assert.deepEqual(ids(east), ["new", "same-grid"]);
  catalog.addItems([makeItem("best", [4.1, 0, 6, 1], { cloud: 1 })]);
  assert.deepEqual(ids(east), ["new", "same-grid"]);
  assert.deepEqual(ids(east, { sticky: false }), ["same-grid", "best"]);
  assert.deepEqual(ids(bboxTo3857([5, 0, 6, 1])), ["new", "best"], "off-screen pins vacate their slots");
});

test("seeds keep exact sub-cell bounds; whole seeded cells subtract from a later POST", async () => {
  const posts = [];
  const catalog = new LazyStacCatalog({ padFraction: 0, fetchImpl: async (_url, init) => {
    posts.push(JSON.parse(init.body).bbox);
    return ok([]);
  } });
  catalog.addItems([], grid(0.25, 0, 2, 1));
  assert.equal(catalog.isCovered(grid(0.5, 0.1, 0.7, 0.9)), true);
  assert.equal(catalog.isCovered(grid(0, 0, 1, 1)), false, "seed is never rounded outward");
  await catalog.ensureCoverage(grid(0, 0, 3, 1));
  assert.deepEqual(posts, [queryBbox(0, 0, 1, 1), queryBbox(2, 0, 4, 1), queryBbox(0, 1, 4, 4)]);
});

test("replacing an id that moved releases the old footprint's coverage", async () => {
  const catalog = new LazyStacCatalog({ padFraction: 0, fetchImpl: async () =>
    ok([makeItem("moved", queryBbox(-0.9, 0.1, -0.1, 0.9))]) });
  await catalog.ensureCoverage(grid(-1, 0, 1, 1));
  catalog.addItems([makeItem("moved", queryBbox(3.1, 0.1, 3.9, 0.9))]);
  assert.equal(catalog.isCovered(grid(-1, 0, 0, 1)), false);
  assert.equal(catalog.isCovered(grid(0, 0, 1, 1)), true);
});

test("equivalent filter objects preserve pins independently of property insertion order", () => {
  const catalog = new LazyStacCatalog();
  catalog.addItems([makeItem("incumbent")]);
  catalog.buildVisibleMosaic(TAHOE, { sticky: true, filter: { maxScenes: 1, sortBy: "cloud" } });
  catalog.addItems([makeItem("best", undefined, { cloud: 1 })]);
  const build = catalog.buildVisibleMosaic(TAHOE, { sticky: true, filter: { sortBy: "cloud", maxScenes: 1 } });
  assert.deepEqual(build.scenes.map((scene) => scene.id), ["incumbent"]);
});

test("collection switches abort pending searches and clear old cells and pins; ids are scoped per collection", async () => {
  const net = deferredFetch();
  const collections = ["one", "two"];
  const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, collections, padFraction: 0 });
  collections.push("unrelated");
  const first = catalog.ensureCoverage(TAHOE);
  assert.deepEqual(net.calls[0].body.collections, ["one", "two"]);
  net.calls[0].respond(["one", "two"].map(collection => ({ ...makeItem("same-id"), collection })));
  await first;
  assert.equal(catalog.size, 2);
  const visible = () => catalog.buildVisibleMosaic(TAHOE, { filter: { dedupeByGridCode: false } }).scenes;
  assert.deepEqual(visible().map(s => s.collection).sort(), ["one", "two"]);
  catalog.setCollections(["two", "one"]); // Same selection.
  assert.equal(catalog.isCovered(TAHOE), true);
  const pending = catalog.ensureCoverage(shift(TAHOE, 9e5));
  catalog.setCollections(["three"]);
  await assert.rejects(pending, isAbortError);
  net.calls[1].respond([{ ...makeItem("late"), collection: "one" }]);
  await flush();
  assert.equal(catalog.isCovered(TAHOE), false);
  assert.deepEqual(visible(), []);
  const next = catalog.ensureCoverage(TAHOE);
  assert.deepEqual(net.calls[2].body.collections, ["three"]);
  net.calls[2].respond([{ ...makeItem("same-id"), collection: "three" }]);
  await next;
  assert.deepEqual(visible().map(s => s.collection), ["three"]);
});

test("formula, filter, sort, and asset changes start fresh priority stacks", () => {
  for (const edit of [{ formula: "nir - red" }, { filter: { sortBy: "newest" } },
    { filter: { maxCloudCover: 50 } }, { assets: ["nir"] }]) {
    const catalog = new LazyStacCatalog();
    const incumbent = makeItem("incumbent");
    const newcomer = makeItem("new", undefined, { cloud: 1, datetime: "2026-12-01T00:00:00Z" });
    const ids = (opts = {}) => catalog.buildVisibleMosaic(TAHOE, { sticky: true, filter: {}, formula: "red", ...opts }).scenes.map((s) => s.id);
    catalog.addItems([incumbent]);
    ids();
    catalog.addItems([newcomer]);
    assert.deepEqual(ids(), ["new", "incumbent"]);
    assert.deepEqual(ids(edit), ["incumbent", "new"]);
  }
});

test("quadtree adapts from the world to level 14; ancestor cells and two child levels contribute coverage", async () => {
  function recorder() {
    const boxes = [];
    const catalog = new LazyStacCatalog({ padFraction: 0, fetchImpl: async (_url, init) => {
      boxes.push(JSON.parse(init.body).bbox);
      return ok([]);
    } });
    return { catalog, boxes };
  }
  const parent = recorder();
  await parent.catalog.ensureCoverage(grid(0, 0, 4, 4));
  assert.equal((await parent.catalog.ensureCoverage(grid(.1, .1, .6, .6))).cellsHit, 1);
  assert.deepEqual(parent.boxes, [queryBbox(0, 0, 4, 4)]);

  const child = recorder();
  await child.catalog.ensureCoverage(grid(.0001, .0001, .0002, .0002)); // Sub-metre viewport.
  assert.deepEqual(child.boxes, [queryBbox(0, 0, 1, 1)], "finest zoom is capped at 2.45 km");
  const zoomOut = await child.catalog.ensureCoverage(grid(0, 0, 4, 4));
  assert.deepEqual(child.boxes.slice(1), [queryBbox(1, 0, 4, 1), queryBbox(0, 1, 4, 4)]);
  assert.deepEqual([zoomOut.cellsHit, zoomOut.cellsQueried], [1, 15]);
  assert.equal((await child.catalog.ensureCoverage(grid(0, 0, 4, 4))).fetched, false);

  const globe = recorder();
  const world = grid(-8192, -8192, 8192, 8192);
  await globe.catalog.ensureCoverage(world);
  assert.deepEqual(globe.boxes, [bounds3857ToBbox4326(world)]);
  assert.equal((await globe.catalog.ensureCoverage(TAHOE)).fetched, false);
});

test("persistent prefetch ring extends on uncovered pans and stays quiet while the viewport is covered", async () => {
  const boxes = [];
  const catalog = new LazyStacCatalog({ padFraction: .25, fetchImpl: async (_, init) => {
    boxes.push(JSON.parse(init.body).bbox);
    return ok([]);
  } });
  await catalog.ensureCoverage(grid(.1, .1, 3.9, 3.9));
  await catalog.ensureCoverage(grid(7.6, .1, 11.4, 3.9));
  const later = await catalog.ensureCoverage(grid(12.1, .1, 15.9, 3.9));
  assert.equal(later.fetched, false);
  assert.deepEqual(boxes, [queryBbox(-4, -4, 8, 8), queryBbox(8, -4, 16, 8)]);
});

test("a viewport outside the Web Mercator Y caps has no covered cells and issues no POST", async () => {
  const catalog = new LazyStacCatalog({ fetchImpl: () => { throw Error("unexpected STAC query"); } });
  for (const view of [grid(0, 8300, 5, 8310), grid(0, -8310, 5, -8300)]) {
    assert.equal(catalog.isCovered(view), false);
    for (const force of [false, true]) {
      const result = await catalog.ensureCoverage(view, { force });
      assert.deepEqual([result.fetched, result.cellsHit, result.cellsShared, result.cellsQueried, result.cellsSaved],
        [false, 0, 0, 0, 0]);
    }
  }
  assert.equal(catalog.cacheHits, 0);
});

test("antimeridian-crossing viewports and items split across both hemispheres consistently", async () => {
  const CAP = 20037508.342789244;
  const boxes = [];
  const crossingItem = makeItem("anti", [179, -1, -179, 1], { cloud: 5 });
  const catalog = new LazyStacCatalog({
    padFraction: 0,
    fetchImpl: async (_, init) => {
      const bbox = JSON.parse(init.body).bbox;
      boxes.push(bbox);
      return ok([crossingItem]);
    },
  });
  const crossingView = [CAP - 1000, -500, CAP + 1000, 500];
  const res = await catalog.ensureCoverage(crossingView);
  assert.equal(res.fetched, true);
  assert.equal(boxes.length, 2, "must query both eastern and western hemispheres");
  assert.ok(boxes.some(([w, , e]) => w > 170 && e === 180), "queried eastern hemisphere");
  assert.ok(boxes.some(([w, , e]) => w === -180 && e < -170), "queried western hemisphere");
  assert.equal(catalog.isCovered(crossingView), true);
  assert.deepEqual(catalog.visibleItems(crossingView).map((i) => i.id), ["anti"]);
  // Adjacent world viewport wraps modulo 2*CAP into the canonical world.
  const adjacent = [CAP + 100, -500, CAP + 900, 500];
  assert.equal(catalog.isCovered(adjacent), true);
  assert.deepEqual(catalog.visibleItems(adjacent).map((i) => i.id), ["anti"]);
  // Exact equator conversion has zero floating-point drift.
  const westOfEq = makeItem("south", [0, -1, 1, 0]);
  catalog.addItems([westOfEq]);
  assert.ok(catalog.visibleItems([0, 0, 100000, 100000]).some((i) => i.id === "south"));
  // Caller-seeded coverage splits crossing and adjacent-world viewports identically to lookup.
  const seeded = new LazyStacCatalog({
    padFraction: 0,
    fetchImpl: () => { throw Error("unexpected POST for seeded wrapped viewport"); },
  });
  seeded.addItems([crossingItem], crossingView);
  assert.equal(seeded.isCovered(crossingView), true);
  assert.equal((await seeded.ensureCoverage(crossingView)).fetched, false);
  const adjacentSeeded = new LazyStacCatalog({
    padFraction: 0,
    fetchImpl: () => { throw Error("unexpected POST for seeded adjacent viewport"); },
  });
  adjacentSeeded.addItems([], adjacent);
  assert.equal(adjacentSeeded.isCovered(adjacent), true);
  assert.equal((await adjacentSeeded.ensureCoverage(adjacent)).fetched, false);
});

test("truncated pages (limit=1 or next link) never satisfy child viewports, even via in-flight sharing", async () => {
  // Keep `west` realistic (~2°×2°) so `groundAreaKm2(world) > MAX_MOSAIC_SCENES * typical`
  // suppresses world-scale gap-fill and isolates truncated-page child handling.
  const west = makeItem("west", [-122, 37, -120, 39], { cloud: 5 });
  const east = makeItem("east", [10, 30, 30, 45], { cloud: 5 });
  const world = [-20037508.342789244, -20037508.342789244, 20037508.342789244, 20037508.342789244];
  const eastView = [1500000, 3800000, 2800000, 5200000];
  let calls = 0;
  const catalog = new LazyStacCatalog({
    limit: 1,
    padFraction: 0,
    fetchImpl: async (_, init) => {
      calls++;
      const [w] = JSON.parse(init.body).bbox;
      if (w < 0) return ok([west], { numberMatched: 2 });
      return ok([east], { numberMatched: 1 });
    },
  });
  await catalog.ensureCoverage(world);
  assert.equal(calls, 1);
  // Exact identical world search reuses the truncated page.
  assert.equal(catalog.isCovered(world), true);
  // Child eastern viewport must NOT be considered covered by the truncated world search.
  assert.equal(catalog.isCovered(eastView), false);
  const child = await catalog.ensureCoverage(eastView);
  assert.equal(child.fetched, true);
  assert.equal(calls, 2);
  assert.deepEqual(catalog.visibleItems(eastView).map((i) => i.id), ["east"]);

  // Short page carrying a `next` link is also treated as truncated.
  let nextCalls = 0;
  const linked = new LazyStacCatalog({
    limit: 10,
    padFraction: 0,
    // Every page here is truncated, so gap-fill would add a follow-up per discovery.
    maxGapRequests: 0,
    fetchImpl: async () => {
      nextCalls++;
      return new Response(JSON.stringify({
        type: "FeatureCollection",
        features: [west],
        links: [{ rel: "next", href: "https://example.test/next" }],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    },
  });
  await linked.ensureCoverage(world);
  assert.equal(linked.isCovered(eastView), false);
  await linked.ensureCoverage(eastView);
  assert.equal(nextCalls, 2);

  // In-flight sharing with a truncated parent re-evaluates child waiter after parent settles.
  let releaseParent;
  let raceCalls = 0;
  const racing = new LazyStacCatalog({
    limit: 1,
    padFraction: 0,
    fetchImpl: async (_, init) => {
      raceCalls++;
      const [w] = JSON.parse(init.body).bbox;
      if (w < 0) {
        await new Promise((r) => { releaseParent = r; });
        return ok([west], { numberMatched: 2 });
      }
      return ok([east], { numberMatched: 1 });
    },
  });
  const pWorld = racing.ensureCoverage(world);
  const pEast = racing.ensureCoverage(eastView);
  releaseParent();
  await Promise.all([pWorld, pEast]);
  assert.equal(raceCalls, 2, "child waiter must issue its own POST once parent turns out truncated");
  assert.deepEqual(racing.visibleItems(eastView).map((i) => i.id), ["east"]);

  // Evicting an item from a truncated multi-cell search invalidates the entire truncated region
  // rather than shrinking it to falsely exact-match a child cell.
  let evictCalls = 0;
  const evicting = new LazyStacCatalog({
    limit: 1,
    maxItems: 1,
    padFraction: 0,
    fetchImpl: async (_, init) => {
      evictCalls++;
      const [w] = JSON.parse(init.body).bbox;
      if (w < 0) return ok([west], { numberMatched: 2 });
      return ok([east], { numberMatched: 1 });
    },
  });
  const twoCells = grid(-10, 10, 10, 20);
  await evicting.ensureCoverage(twoCells);
  assert.equal(evictCalls, 1);
  // Insert an unrelated item to evict `west` under maxItems=1.
  evicting.addItems([makeItem("evictor", [-5, -5, -4, -4])]);
  const eastHalf = grid(1, 10, 9, 20);
  assert.equal(evicting.isCovered(eastHalf), false);
  const afterEvict = await evicting.ensureCoverage(eastHalf);
  assert.equal(afterEvict.fetched, true);
  assert.equal(evictCalls, 2);
});

test("direct catalog builds remain ranked by default, with unfiltered painter order distinct from filter:{}", () => {
  const catalog = new LazyStacCatalog();
  const a = makeItem("a", undefined, { cloud: 1 });
  const b = makeItem("b", undefined, { cloud: 80 });
  a.properties["grid:code"] = b.properties["grid:code"] = "shared";
  const missing = makeItem("missing");
  delete missing.assets.nir;
  catalog.addItems([a, missing]);
  catalog.buildVisibleMosaic(TAHOE);
  catalog.addItems([b]);
  const plain = catalog.buildVisibleMosaic(TAHOE);
  assert.deepEqual(plain.scenes.map(s => s.id), ["a", "b"], "input order wins; no implicit grid dedup");
  assert.deepEqual(plain.excluded.map(s => s.id), ["missing"]);
  assert.equal(plain.stack.mode, "ranked");
  const filtered = catalog.buildVisibleMosaic(TAHOE, { sticky: true, filter: {} });
  assert.deepEqual(filtered.scenes.map(s => s.id), ["a"]);
  assert.deepEqual([filtered.stack.reason, filtered.stack.pinned, filtered.stack.dropped], ["rank-change", 0, 1]);

  const newcomer = makeItem("c");
  catalog.addItems([newcomer]);
  const fresh = catalog.buildVisibleMosaic(TAHOE, { sticky: true });
  assert.deepEqual(fresh.scenes.map(s => s.id), ["a", "b", "c"]);
  assert.equal(fresh.stack.reason, "rank-change");
  catalog.addItems([makeItem("d")]);
  const sticky = catalog.buildVisibleMosaic(TAHOE, { sticky: true });
  assert.deepEqual(sticky.scenes.map(s => s.id), ["d", "a", "b", "c"]);
  assert.equal(sticky.stack.outranked, 1);
});

test("stack reports enduring rank inversions among retained scenes and resets on re-rank or rankKey", () => {
  const catalog = new LazyStacCatalog();
  const build = (opts = {}) => catalog.buildVisibleMosaic(TAHOE, {
    filter: { dedupeByGridCode: false }, sticky: true, rankKey: 1, ...opts,
  });
  assert.equal(build().stack.reason, "initial"); // Empty pre-search preview.
  catalog.addItems([makeItem("old", undefined, { cloud: 9 })]);
  assert.equal(build().stack.reason, "initial");
  const incompatible = makeItem("excluded", undefined, { cloud: 0 });
  incompatible.assets.red["raster:bands"][0].scale = 3;
  catalog.addItems([makeItem("better", undefined, { cloud: 1 }), incompatible]);
  const first = build();
  assert.deepEqual(first.scenes.map(s => s.id), ["better", "old"]);
  assert.deepEqual(first.stack, { mode: "sticky", reason: "pan", kept: 1, pinned: 1, appended: 1, dropped: 0,
    outranked: 1, pinnedIds: ["old"], appendedIds: ["better"], pinnedOrders: [1], appendedOrders: [0] });
  assert.equal(build().stack.outranked, 1, "newcomer remains buried after it becomes pinned");
  catalog.rerank();
  assert.deepEqual([build().stack.reason, build().stack.outranked], ["rerank", 0]);
  const changed = build({ rankKey: 2 });
  assert.deepEqual([changed.stack.mode, changed.stack.reason, changed.stack.outranked], ["ranked", "rank-change", 0]);
});

// ---------------------------------------------------------------------------------------------
// P2-PR-02: gap-fill extent, catalogGeneration/revision commit guard, unified residual planner
// ---------------------------------------------------------------------------------------------

describe("gap-fill extent is separate from the snapped page", () => {
  const CELL = (2 * 20037508.342789244) / 2 ** MAX_STAC_GRID_LEVEL;
  // Two disjoint 900 m squares inside one finest-level cell (padding included).
  const [ox, oy] = [Math.ceil(tx0 / CELL) * CELL, Math.ceil(ty0 / CELL) * CELL];
  const square = (dx) => [ox + dx, oy + 300, ox + dx + 900, oy + 1200];
  const V1 = square(300);
  const V2 = square(1300);
  const sceneAround = (id, v, pad = 50) =>
    makeItem(id, [...[[v[0] - pad, v[1] - pad], [v[2] + pad, v[3] + pad]].flatMap(([x, y]) => {
      const lon = (x / 20037508.342789244) * 180;
      const lat = (Math.atan(Math.exp((y / 20037508.342789244) * Math.PI)) * 360) / Math.PI - 90;
      return [lon, lat];
    })]);

  test("a disjoint viewport in the same cell reuses the page but assesses its own holes", async () => {
    const posts = [];
    const catalog = new LazyStacCatalog({
      limit: 1,
      fetchImpl: async (_, init) => {
        const body = JSON.parse(init.body);
        posts.push(body);
        return ok([body.bbox ? sceneAround("one", V1) : sceneAround("two", V2)]);
      },
    });
    const q = { maxCloudCover: 50 };
    await catalog.ensureCoverage(V1, q);
    assert.equal(posts.length, 1, "the first page already covers V1: no gap-fill needed");
    assert.equal(catalog.isCovered(V1, q), true);
    // Old behaviour: covered === true, zero POSTs, nothing visible.
    assert.equal(catalog.isCovered(V2, q), false, "V2's holes were never assessed");
    const result = await catalog.ensureCoverage(V2, q);
    assert.equal(result.fetched, true);
    assert.equal(posts.length, 2);
    assert.equal(posts.filter((p) => p.bbox).length, 1, "the snapped page is reused, not re-POSTed");
    assert.equal(posts[1].intersects.type, "MultiPoint");
    assert.deepEqual(catalog.visibleItems(V2).map((i) => i.id), ["two"]);
    assert.equal(catalog.isCovered(V2, q), true);
    assert.equal(catalog.isCovered(V1, q), true);
    assert.equal((await catalog.ensureCoverage(V2, q)).fetched, false);
    assert.equal(posts.length, 2);
  });

  test("an uncertain short page assesses only the covered viewport in its cell", async () => {
    const posts = [];
    const catalog = new LazyStacCatalog({
      limit: 10,
      fetchImpl: async (_, init) => {
        const body = JSON.parse(init.body);
        posts.push(body);
        return ok([body.bbox ? sceneAround("one", V1) : sceneAround("two", V2)]);
      },
    });
    const query = { gapCloudCover: 10 };
    await catalog.ensureCoverage(V1, query);
    assert.equal(catalog.isCovered(V1, query), true);
    assert.equal(catalog.isCovered(V2, query), false);
    await catalog.ensureCoverage(V2, query);
    assert.equal(posts.length, 2);
    assert.equal(posts[1].intersects.type, "MultiPoint");
    assert.deepEqual(catalog.visibleItems(V2).map(i => i.id), ["two"]);
  });

  test("capacity exhaustion reports partial on the first reassessment and during cooldown", async () => {
    const catalog = new LazyStacCatalog({
      limit: 1, maxItems: 1,
      fetchImpl: async () => ok([sceneAround("one", V1)]),
    });
    assert.equal((await catalog.ensureCoverage(V1)).partial, false);
    const first = await catalog.ensureCoverage(V2);
    const again = await catalog.ensureCoverage(V2);
    assert.deepEqual([first.partial, again.partial], [true, true]);
    assert.equal(catalog.stacQueries, 1);
  });

  test("identical concurrent assessments share one gap POST", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, limit: 1 });
    const first = catalog.ensureCoverage(V1);
    await flush();
    calls[0].respond([sceneAround("one", V1)]);
    await first;
    const a = catalog.ensureCoverage(V2);
    const b = catalog.ensureCoverage(V2);
    await flush();
    assert.equal(calls.length, 2);
    calls[1].respond([sceneAround("two", V2)]);
    await Promise.all([a, b]);
    assert.equal(calls.length, 2);
  });
});

describe("catalogGeneration and item revision commit guard", () => {
  test("a collection switch while discover() resumes never leaks items into the new catalog", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, collections: ["a"] });
    // Switch collections exactly between the response arriving and discover() resuming.
    const request = catalog.request.bind(catalog);
    catalog.request = async (...args) => {
      const page = await request(...args);
      catalog.setCollections(["b"]);
      return page;
    };
    const pending = catalog.ensureCoverage(TAHOE);
    await flush();
    calls[0].respond([makeItem("from-a")]);
    await assert.rejects(pending, (err) => err.name === "AbortError");
    assert.equal(catalog.size, 0);
    assert.equal(catalog.regionCount, 0);
    assert.deepEqual(catalog.visibleItems(TAHOE), []);
    assert.equal(catalog.isCovered(TAHOE), false);
  });

  test("an item moved while gap-fill is in flight does not certify the ground it vacated", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, limit: 1, padFraction: 0 });
    const sliver = bboxTo3857([-120.0, 39.0, -119.99, 39.01]);
    // X is already cached and covers the middle of the eastern half.
    catalog.addItems([makeItem("X", [-120.1, 38.7, -119.95, 39.4])], sliver);
    // A second seed keeps the grid lattice finer once X's own seed is invalidated by the move.
    catalog.addItems([makeItem("Y", [-120.2, 39.1, -120.19, 39.11])], bboxTo3857([-120.2, 39.1, -120.19, 39.11]));
    const pending = catalog.ensureCoverage(TAHOE, { maxCloudCover: 50 });
    await flush();
    calls[0].respond([makeItem("W", [-120.6, 38.7, -120.1, 39.4])]);
    await flush();
    assert.equal(calls.length, 2, "gap-fill is in flight");
    // Same id, new place: X no longer covers what the claim relied on.
    catalog.addItems([makeItem("X", [10, 10, 11, 11])]);
    calls[1].respond([]);
    await pending;
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 50 }), false);
  });
});

describe("unified residual pan-delta planner", () => {
  test("a failed truncated residual strip honours its cooldown on immediate refreshes", async () => {
    const [x0, y0] = lonLatTo3857(-121, 38.5);
    const [x1, y1] = lonLatTo3857(-119, 39.5);
    const wide = [x0, y0, x1, y1];
    const seedView = [x0, y0, x0 + (x1 - x0) * 0.3, y1];
    const posts = [];
    let seeding = true;
    const catalog = new LazyStacCatalog({
      limit: 1,
      padFraction: 0,
      fetchImpl: async (_, init) => {
        const body = JSON.parse(init.body);
        posts.push(body);
        if (!body.bbox) throw new Error("gap POST failed");
        return new Response(JSON.stringify({
          type: "FeatureCollection",
          features: [makeItem("strip", [-120.05, 38.8, -119.85, 39.3])],
          numberMatched: seeding ? 1 : 2,
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      },
    });
    await catalog.ensureCoverage(seedView); // complete: the western part is covered
    seeding = false;
    posts.length = 0;
    const first = await catalog.ensureCoverage(wide);
    const afterFirst = posts.length;
    assert.ok(afterFirst >= 2 && posts.some((p) => !p.bbox), "residual bbox POSTs plus a failed gap POST");
    const again = [await catalog.ensureCoverage(wide), await catalog.ensureCoverage(wide)];
    // Old behaviour: every refresh re-POSTed the residual and its failing gap-fill.
    assert.equal(posts.length, afterFirst, "cooldown: no further POSTs");
    assert.deepEqual([first.partial, ...again.map((r) => r.partial)], [true, true, true]);
    assert.deepEqual(again.map((r) => r.fetched), [false, false]);
  });

  test("two identical child waiters joining a truncated parent start one child POST", async () => {
    const west = makeItem("west", [-122, 37, -120, 39]);
    const east = makeItem("east", [10, 30, 30, 45]);
    const world = [-20037508.342789244, -20037508.342789244, 20037508.342789244, 20037508.342789244];
    const eastView = [1500000, 3800000, 2800000, 5200000];
    let releaseParent;
    let posts = 0;
    const catalog = new LazyStacCatalog({
      limit: 1,
      padFraction: 0,
      fetchImpl: async (_, init) => {
        posts++;
        const [w] = JSON.parse(init.body).bbox;
        if (w < 0) {
          await new Promise((r) => { releaseParent = r; });
          return ok([west]);
        }
        return ok([east]);
      },
    });
    // numberMatched is absent, so limit 1 with one item reads as truncated.
    const parent = catalog.ensureCoverage(world);
    const a = catalog.ensureCoverage(eastView);
    const b = catalog.ensureCoverage(eastView);
    await flush();
    releaseParent();
    await Promise.all([parent, a, b]);
    assert.equal(posts, 2, "one parent POST plus one shared child POST");
    assert.deepEqual(catalog.visibleItems(eastView).map((i) => i.id), ["east"]);
  });
});

// ---------------------------------------------------------------------------------------------
// mosaic.ts <-> mosaic.js / mosaic.d.ts parity
// ---------------------------------------------------------------------------------------------

const read = (rel) => readFileSync(new URL(rel, import.meta.url), "utf8");
const TS = read("../stac/mosaic.ts");
const JS = read("../stac/mosaic.js");
const DTS = read("../stac/mosaic.d.ts");

function exportsOf(src) {
  const out = new Map();
  const re = /^export\s+(?:declare\s+)?(?:async\s+)?(const|function|class|interface|type)\s+([A-Za-z_$][\w$]*)/gm;
  for (const m of src.matchAll(re)) out.set(m[2], m[1]);
  return out;
}

/** Member names of `export class name` at exactly `indent` spaces inside the class body. */
function classMembers(src, name, indent) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) => new RegExp(`^export\\s+(?:declare\\s+)?class\\s+${name}\\b`).test(l));
  assert.ok(start >= 0, `class ${name} not found`);
  const members = new Set();
  const lead = " ".repeat(indent);
  const memberRe = /^(?:(?:public|private|protected|readonly|static|async|declare|get|set)\s+)*([A-Za-z_$][\w$]*)\s*[?!]?\s*[(:=;<]/;
  let depth = 0;
  for (let i = start; i < lines.length; i++) {
    const line = lines[i];
    if (depth === 1 && line.startsWith(lead) && line[indent] !== " ") {
      const m = memberRe.exec(line.slice(indent));
      if (m) members.add(m[1]);
    }
    for (const ch of line) {
      if (ch === "{") depth++;
      else if (ch === "}") depth--;
    }
    if (i > start && depth === 0) break;
  }
  return members;
}

test("mosaic.ts, mosaic.js and mosaic.d.ts declare the same exports and class members", () => {
  const ts = exportsOf(TS), js = exportsOf(JS), dts = exportsOf(DTS);
  const values = [...ts].filter(([, kind]) => kind !== "interface" && kind !== "type").map(([n]) => n).sort();
  assert.deepEqual([...js.keys()].sort(), values);
  assert.deepEqual([...dts.keys()].sort(), [...ts.keys()].sort());
  for (const [name, kind] of ts) assert.equal(dts.get(name), kind, `${name} kind in mosaic.d.ts`);
  for (const name of [...ts].filter(([, k]) => k === "class").map(([n]) => n)) {
    const tsMembers = [...classMembers(TS, name, 2)].sort();
    if (name === "StacApiBackend") assert.deepEqual(tsMembers, ["constructor", "endpoint", "fetchImpl", "requests", "search"]);
    else assert.ok(tsMembers.length > 10, `parsed ${name} members`);
    assert.deepEqual([...classMembers(JS, name, 4)].sort(), tsMembers, `${name} members in mosaic.js`);
    assert.deepEqual([...classMembers(DTS, name, 4)].sort(), tsMembers, `${name} members in mosaic.d.ts`);
  }
});

async function loadTypeScript() {
  try {
    return (await import("typescript")).default;
  } catch {
    // Optional: point RG_TYPESCRIPT at a typescript package directory (e.g. from an npx cache).
    if (!process.env.RG_TYPESCRIPT) return null;
    try { return createRequire(import.meta.url)(process.env.RG_TYPESCRIPT); } catch { return null; }
  }
}

test("mosaic.js and mosaic.d.ts are exactly what TypeScript emits for mosaic.ts", async (t) => {
  const ts = await loadTypeScript();
  if (!ts) {
    t.skip("typescript is not importable; the structural parity test above still ran");
    return;
  }
  const compilerOptions = { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022, strict: true, declaration: true };
  assert.equal(ts.transpileModule(TS, { compilerOptions }).outputText, JS);
  if (typeof ts.transpileDeclaration === "function") {
    assert.equal(ts.transpileDeclaration(TS, { compilerOptions }).outputText, DTS);
  }
});

describe("gap-fill discovery", () => {
  const half = (id, west, { cloud = 5, datetime = "2026-10-15T18:50:00Z" } = {}) =>
    makeItem(id, west ? [-120.6, 38.7, -120.1, 39.4] : [-120.1, 38.7, -119.6, 39.4], { cloud, datetime });
  /**
   * Seeds an earlier search's region without claiming a whole grid cell, so the viewport stays
   * one discovery (a seeded cell would be subtracted, splitting the padded POST around it).
   */
  const sliver = bboxTo3857([-120.0, 39.0, -119.99, 39.01]);
  /** A first page cut off by `limit: 1`, leaving the eastern half empty. */
  const begin = async (opts = {}, callOpts = { maxCloudCover: 50 }) => {
    const net = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, limit: 1, ...opts });
    const pending = catalog.ensureCoverage(TAHOE, callOpts);
    pending.catch(() => undefined);
    await flush();
    net.calls[0].respond([half("W", true)]);
    await flush();
    return { ...net, catalog, pending };
  };

  test("one MultiPoint follow-up samples only the holes, with the caller's limit and an older cursor", async () => {
    const { calls, catalog, pending } = await begin();
    assert.equal(calls.length, 2);
    const [first, fill] = calls.map((c) => c.body);
    assert.equal(fill.bbox, undefined, "intersects and bbox are mutually exclusive");
    assert.equal(fill.intersects.type, "MultiPoint");
    const points = fill.intersects.coordinates;
    assert.ok(points.length > 32 && points.length <= 128, String(points.length));
    // Inside the viewport (never the padding) and east of the covered western half.
    assert.ok(points.every(([lon, lat]) => lon > -120.1 && lon < -119.9 && lat > 38.9 && lat < 39.2));
    assert.deepEqual(fill.query, { "eo:cloud_cover": { lte: 5 } });
    assert.equal(fill.datetime, "../2026-10-15T18:50:00.000Z");
    assert.equal(fill.limit, first.limit);
    calls[1].respond([half("E", false)]);
    const result = await pending;
    assert.deepEqual([result.added, result.stacQueries, result.partial], [2, 2, false]);
    assert.equal((await catalog.ensureCoverage(inner(TAHOE), { maxCloudCover: 50 })).fetched, false);
    assert.equal(calls.length, 2);
  });

  test("multi-pass sampling covers narrow edge strips even when a row stride would miss them", async () => {
    // A 64 x 64 grid with the eastern 32 columns empty. Every 16th cell samples
    // just two columns, leaving both east and west edges of the hole unqueried.
    const square = [tx0, ty0, tx1, ty0 + tx1 - tx0];
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, limit: 100, maxGapRequests: 3 });
    const pending = catalog.ensureCoverage(square);
    await flush();
    calls[0].respond(Array.from({ length: 100 }, (_, i) => half("W" + i, true)));
    await flush();
    const { intersects, limit } = calls[1].body;
    const points = intersects.coordinates;
    assert.equal(new Set(points.map(String)).size, 128);
    assert.ok(points.every(([lon]) => lon > -120.1 && lon < -119.9));
    assert.ok(points.some(([lon]) => lon < -120.09));
    assert.ok(points.some(([lon]) => lon > -119.91));
    assert.equal(limit, 71);
    calls[1].respond([half("E", false)]);
    assert.equal((await pending).added, 101);
  });

  test("multiple passes retarget only the remaining holes and reuse the settled view", async () => {
    const { calls, catalog, pending } = await begin({ maxGapRequests: 6 });
    calls[1].respond([makeItem("middle", [-120.1, 38.7, -120, 39.4])]);
    await flush();
    assert.equal(calls.length, 3);
    assert.ok(calls[2].body.intersects.coordinates.every(([lon]) => lon > -120));
    calls[2].respond([makeItem("east", [-120, 38.7, -119.6, 39.4])]);
    assert.equal((await pending).added, 3);
    assert.equal((await catalog.ensureCoverage(TAHOE, { maxCloudCover: 50 })).fetched, false);
    assert.equal(calls.length, 3);
  });

  test("a repeated page cannot spin or displace the first page", async () => {
    const { calls, pending } = await begin({ maxGapRequests: 6 });
    calls[1].respond([half("W", true)]);
    assert.equal((await pending).added, 1);
    assert.equal(calls.length, 2);
  });

  test("late failure preserves successful gap pages and suppresses immediate retries", async () => {
    const { calls, catalog, pending } = await begin({ maxGapRequests: 6 });
    calls[1].respond([makeItem("middle", [-120.1, 38.7, -120, 39.4])]);
    await flush();
    calls[2].fail(new Error("unavailable"));
    assert.equal((await pending).partial, true);
    assert.equal(catalog.size, 2);
    assert.equal((await catalog.ensureCoverage(TAHOE, { maxCloudCover: 50 })).fetched, false);
  });

  test("disjoint holes share the single follow-up, however small the limit", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, limit: 1 });
    const pending = catalog.ensureCoverage(TAHOE);
    await flush();
    calls[0].respond([makeItem("middle", [-120.2, 38.7, -120.0, 39.4])]);
    await flush();
    assert.equal(calls.length, 2);
    const lons = calls[1].body.intersects.coordinates.map(([lon]) => lon);
    assert.ok(lons.some((lon) => lon < -120.2) && lons.some((lon) => lon > -120.0));
    assert.ok(lons.every((lon) => lon < -120.2 || lon > -120.0));
    calls[1].respond([makeItem("again", [-120.2, 38.7, -120.0, 39.4])]);
    await pending;
    assert.equal(calls.length, 2, "holes that remain are not chased further");
  });

  test("holes only in the padding need no follow-up", async () => {
    let posts = 0;
    const catalog = new LazyStacCatalog({
      limit: 1,
      padFraction: 1,
      fetchImpl: async () => (posts++, ok([makeItem("view", [-120.31, 38.89, -119.89, 39.21])])),
    });
    await catalog.ensureCoverage(TAHOE);
    assert.equal(posts, 1);
  });

  test("the gap cap never loosens the search's own cap; the caller's datetime is kept", async () => {
    const { calls, pending } = await begin({}, { maxCloudCover: 3, datetime: "2026-01-01T00:00:00Z/.." });
    assert.deepEqual(calls[1].body.query, { "eo:cloud_cover": { lte: 3 } });
    assert.equal(calls[1].body.datetime, "2026-01-01T00:00:00.000Z/2026-10-15T18:50:00.000Z");
    calls[1].respond([]);
    await pending;
  });

  test("complete pages, covered areas and maxGapRequests: 0 need no follow-up", async () => {
    for (const [opts, features] of [
      [{ limit: 5 }, [half("W", true)]],
      [{ limit: 2 }, [half("W", true), half("E", false)]],
      [{ limit: 1, maxGapRequests: 0 }, [half("W", true)]],
    ]) {
      let posts = 0;
      const catalog = new LazyStacCatalog({ ...opts, fetchImpl: async () => (posts++, ok(features)) });
      await catalog.ensureCoverage(TAHOE);
      assert.equal(posts, 1);
    }
  });

  test("an area far beyond what one mosaic can hold is not gap-filled", async () => {
    let posts = 0;
    const catalog = new LazyStacCatalog({ limit: 1, fetchImpl: async () => (posts++, ok([half("W", true)])) });
    await catalog.ensureCoverage(bboxTo3857([-150, 10, -60, 60]));
    assert.equal(posts, 1);
  });

  test("collections without cloud cover are not filtered by it", async () => {
    const bodies = [];
    const item = half("W", true);
    delete item.properties["eo:cloud_cover"];
    const catalog = new LazyStacCatalog({
      limit: 1,
      fetchImpl: async (_u, init) => (bodies.push(JSON.parse(init.body)), ok(bodies.length === 1 ? [item] : [])),
    });
    await catalog.ensureCoverage(TAHOE);
    assert.equal(bodies.length, 2);
    assert.equal(bodies[1].query, undefined);
  });

  test("cached scenes from earlier searches count, and evicting one voids the claim", async () => {
    let posts = 0;
    const catalog = new LazyStacCatalog({ limit: 1, maxItems: 2, fetchImpl: async () => (posts++, ok([half("W", true)])) });
    catalog.addItems([half("E", false)], sliver);
    await catalog.ensureCoverage(TAHOE);
    assert.equal(posts, 1);
    assert.equal(catalog.isCovered(TAHOE), true);
    catalog.addItems([makeItem("x", [0, 0, 1, 1]), makeItem("y", [2, 0, 3, 1])]);
    assert.equal(catalog.isCovered(TAHOE), false);
  });

  test("the follow-up is capped or skipped by maxItems, so page 1 survives and stays covered", async () => {
    const page = Array.from({ length: 20 }, (_, i) => half(`W${i}`, true));
    for (const [maxItems, followLimit] of [[39, 16], [26, 6], [20, undefined]]) {
      const limits = [];
      const catalog = new LazyStacCatalog({
        limit: 20,
        maxItems,
        fetchImpl: async (_u, init) => {
          const body = JSON.parse(init.body);
          limits.push(body.limit);
          return ok(body.intersects ? Array.from({ length: body.limit }, (_, i) => half(`E${i}`, false)) : page);
        },
      });
      catalog.addItems([makeItem("unrelated", [0, 0, 1, 1])]);
      await catalog.ensureCoverage(TAHOE);
      assert.deepEqual(limits, followLimit === undefined ? [20] : [20, followLimit], `maxItems ${maxItems}`);
      const ids = new Set(catalog.allItems().map((i) => i.id));
      assert.ok(page.every((item) => ids.has(item.id)), `page 1 evicted at maxItems ${maxItems}`);
      assert.ok(catalog.size <= maxItems);
      assert.equal((await catalog.ensureCoverage(TAHOE)).fetched, false, `refetch at maxItems ${maxItems}`);
    }
  });

  test("scenes the follow-up relied on are counted against maxItems and outlive unrelated ones", async () => {
    const limits = [];
    const catalog = new LazyStacCatalog({
      limit: 1,
      maxItems: 3,
      fetchImpl: async (_u, init) => {
        limits.push(JSON.parse(init.body).limit);
        return ok([limits.length === 1 ? half("W", true) : makeItem("N", [-120.1, 38.7, -119.95, 39.4])]);
      },
    });
    catalog.addItems([makeItem("E", [-119.95, 38.7, -119.6, 39.4])], sliver);
    catalog.addItems([makeItem("unrelated", [0, 0, 1, 1])]);
    await catalog.ensureCoverage(TAHOE);
    assert.deepEqual(limits, [1, 1]);
    assert.deepEqual(catalog.allItems().map((i) => i.id).sort(), ["E", "N", "W"]);
    assert.equal(catalog.isCovered(TAHOE), true);
  });

  test("the follow-up page shrinks with the uncovered share", async () => {
    const followUp = async (east) => {
      const limits = [];
      const catalog = new LazyStacCatalog({
        limit: 100,
        fetchImpl: async (_u, init) => {
          limits.push(JSON.parse(init.body).limit);
          const filler = Array.from({ length: 100 }, (_, i) => makeItem(`F${i}`, [-120.6, 38.7, east, 39.4]));
          return ok(limits.length === 1 ? filler : []);
        },
      });
      await catalog.ensureCoverage(TAHOE);
      return limits[1];
    };
    // Half of the viewport bare: ceil(100 * ~0.5^1.25); a sliver bare: the floor.
    assert.equal(await followUp(-120.1), 42);
    assert.equal(await followUp(-119.92), 16);
  });

  test("the default gap threshold follows the first page's clearest fifth, within 5..20", async () => {
    const target = async (clouds, opts = {}, callOpts = {}) => {
      const bodies = [];
      const features = clouds.map((cloud, i) => {
        const item = half(`W${i}`, true, { cloud: cloud ?? 0 });
        if (cloud === null) delete item.properties["eo:cloud_cover"];
        return item;
      });
      const catalog = new LazyStacCatalog({
        ...opts,
        limit: clouds.length,
        fetchImpl: async (_u, init) => (bodies.push(JSON.parse(init.body)), ok(bodies.length === 1 ? features : [])),
      });
      await catalog.ensureCoverage(TAHOE, callOpts);
      return bodies[1].query?.["eo:cloud_cover"]?.lte;
    };
    assert.equal(await target([40, 10, 12, 30, 45, 50]), 12);
    assert.equal(await target([0, 1, 2]), 5);
    assert.equal(await target([35, 40, 45]), 20);
    assert.equal(await target([35, 40, 45], {}, { maxCloudCover: 8 }), 8);
    assert.equal(await target([35, 40, 45], { gapCloudCover: 3 }), 3);
  });

  test("a 5xx follow-up keeps page 1, reports partial, and is not re-fired until the cooldown", async () => {
    let posts = 0;
    const down = { ok: false, status: 503, statusText: "Unavailable", text: async () => "busy" };
    let healthy = false;
    const catalog = new LazyStacCatalog({
      limit: 1,
      fetchImpl: async (_u, init) => {
        posts++;
        if (!JSON.parse(init.body).intersects) return ok([half("W", true)]);
        return healthy ? ok([half("E", false)]) : down;
      },
    });
    const query = { maxCloudCover: 50 };
    const realNow = Date.now;
    let now = realNow();
    Date.now = () => now;
    try {
      const failed = await catalog.ensureCoverage(TAHOE, query);
      assert.deepEqual([failed.partial, failed.added, posts], [true, 1, 2]);
      assert.deepEqual(catalog.visibleItems(TAHOE).map((i) => i.id), ["W"]);
      for (let i = 0; i < 5; i++) {
        const again = await catalog.ensureCoverage(inner(TAHOE), query);
        assert.deepEqual([again.fetched, again.partial], [false, true]);
      }
      assert.equal(posts, 2);
      // Partial coverage answers only the exact search, never a stricter one.
      assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 30 }), false);
      now += 30001;
      healthy = true;
      assert.equal(catalog.isCovered(TAHOE, query), false);
      const retried = await catalog.ensureCoverage(TAHOE, query);
      assert.deepEqual([retried.fetched, retried.partial, posts], [true, false, 4]);
      assert.equal((await catalog.ensureCoverage(TAHOE, query)).partial, false);
    } finally {
      Date.now = realNow;
    }
  });

  test("force retries a partial area at once, and success replaces it", async () => {
    const { calls, catalog, pending } = await begin();
    calls[1].fail(new Error("HTTP 502"));
    assert.equal((await pending).partial, true);
    const forced = catalog.ensureCoverage(TAHOE, { maxCloudCover: 50, force: true });
    await flush();
    calls[2].respond([half("W", true)]);
    await flush();
    calls[3].respond([half("E", false)]);
    assert.equal((await forced).partial, false);
    assert.equal(catalog.regionCount, 1);
    assert.equal((await catalog.ensureCoverage(TAHOE, { maxCloudCover: 50 })).partial, false);
  });

  test("a deadline during the follow-up resolves with the partial result", async () => {
    const { calls, catalog, pending } = await begin({ timeoutMs: 25 });
    const result = await pending;
    assert.deepEqual([result.added, result.partial], [1, true]);
    assert.equal(calls[1].signal.aborted, true);
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 50 }), true);
    assert.equal(catalog.pendingRequests, 0);
  });

  test("abandoning or aborting during follow-ups rejects, aborts them and caches nothing", async () => {
    const controller = new AbortController();
    const viaSignal = await begin({}, { maxCloudCover: 50, signal: controller.signal });
    controller.abort();
    const viaCatalog = await begin();
    viaCatalog.catalog.abort();
    for (const { calls, catalog, pending } of [viaSignal, viaCatalog]) {
      await assert.rejects(pending, { name: "AbortError" });
      assert.equal(calls[1].signal.aborted, true);
      calls[1].respond([half("E", false)]);
      await flush();
      assert.equal(catalog.size, 0);
      assert.equal(catalog.pendingRequests, 0);
      assert.equal(calls.length, 2);
    }
  });
});

describe("footprint cover with #29 viewports and sticky pins", () => {
  /** An item whose `geometry` is the lon/lat rectangle of its bbox. */
  const shaped = (id, [w, s, e, n], opts) => {
    const item = makeItem(id, [w, s, e, n], opts);
    item.geometry = { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] };
    return item;
  };

  test("a capped pan revisit restores the original cover after discovering an overlapping scene", () => {
    const catalog = new LazyStacCatalog();
    const home = bboxTo3857([0, 0, 2, 1]);
    const east = bboxTo3857([1, 0, 3, 1]);
    const ids = (view) => catalog.buildVisibleMosaic(view, {
      sticky: true, filter: { maxScenes: 2 },
    }).scenes.map(s => s.id);
    catalog.addItems([
      shaped("left", [0, 0, 1, 1], { cloud: 2 }),
      shaped("right", [1, 0, 2, 1], { cloud: 4 }),
    ]);
    assert.deepEqual(ids(home), ["right", "left"]);
    catalog.addItems([
      shaped("bridge", [0.5, 0, 3, 1], { cloud: 1 }),
      shaped("cloudy", [2, 0, 3, 1], { cloud: 40 }),
    ]);
    assert.deepEqual(ids(east), ["bridge", "right"]);
    assert.deepEqual(ids(home), ["right", "left"]);
    catalog.rerank();
    assert.deepEqual(ids(home), ["left", "bridge"]);
  });

  test("Auto zoom-back restores painter order and still fills newly discovered gaps", () => {
    const catalog = new LazyStacCatalog();
    let painterStack = null;
    const build = (bbox) => {
      const built = catalog.buildVisibleMosaic(bboxTo3857(bbox), {
        sticky: true, painterStack, filter: { fillViewport: true, sortBy: "newest" },
      });
      painterStack = built.painterStack;
      return built;
    };
    const wide = [0, 0, 3, 1];
    catalog.addItems([
      shaped("recent", [0, 0, 1, 1]),
      shaped("older", [1, 0, 2, 1], { datetime: "2025-01-01T00:00:00Z" }),
    ]);
    const first = build(wide);
    assert.deepEqual(first.scenes.map(s => s.id), ["older", "recent"]);
    assert.deepEqual(build([1.1, 0, 1.9, 1]).scenes.map(s => s.id), ["older"]);
    assert.deepEqual(build(wide).scenes, first.scenes);
    catalog.addItems([
      shaped("stale", [2, 0, 3, 1], { datetime: "2024-01-01T00:00:00Z" }),
      shaped("fresh", [2, 0, 3, 1]),
    ]);
    const filled = build(wide);
    assert.deepEqual(filled.scenes.map(s => s.id), ["fresh", "older", "recent"]);
    assert.equal(filled.footprintCoverage, 1);
  });

  test("clear() drops historical sticky rankings even for callers holding an explicit painterStack", () => {
    const catalog = new LazyStacCatalog();
    const viewA = bboxTo3857([0, 0, 1, 1]);
    const viewB = bboxTo3857([5, 0, 6, 1]);
    const opts = { sticky: true, filter: { maxScenes: 1 } };
    catalog.addItems([shaped("cloudy", [0, 0, 1, 1], { cloud: 30 }), shaped("b", [5, 0, 6, 1], { cloud: 10 })]);
    let { painterStack } = catalog.buildVisibleMosaic(viewA, { ...opts, painterStack: null });
    ({ painterStack } = catalog.buildVisibleMosaic(viewB, { ...opts, painterStack }));
    catalog.clear();
    catalog.addItems([shaped("cloudy", [0, 0, 1, 1], { cloud: 30 }), shaped("clear", [0, 0, 1, 1], { cloud: 1 })]);
    const after = catalog.buildVisibleMosaic(viewA, { ...opts, painterStack });
    assert.deepEqual(after.scenes.map((s) => s.id), ["clear"]);
  });

  test("approximate pan-back preserves original scene identity and painter order despite clearer newcomers", () => {
    const catalog = new LazyStacCatalog();
    const westView = bboxTo3857([0, 0, 2, 1]);
    const eastView = bboxTo3857([1.2, 0, 3.2, 1]);
    // Approximate return: shifted by 0.08 deg so exact viewport-bounds matching would miss.
    const approxWest = bboxTo3857([0.08, 0.02, 2.08, 1.02]);
    const opts = { sticky: true, filter: { maxScenes: 2 } };
    catalog.addItems([
      shaped("west-top", [0, 0, 1.1, 1.1], { cloud: 15 }),
      shaped("mid", [1.0, 0, 2.2, 1.1], { cloud: 20 }),
      shaped("east", [2.1, 0, 3.3, 1.1], { cloud: 10 }),
    ]);
    let { scenes: initial, painterStack } = catalog.buildVisibleMosaic(westView, { ...opts, painterStack: null });
    assert.deepEqual(initial.map((s) => s.id), ["mid", "west-top"]);

    // Pan east: west-top leaves the viewport; a clearer newcomer covering west is discovered.
    ({ painterStack } = catalog.buildVisibleMosaic(eastView, { ...opts, painterStack }));
    catalog.addItems([shaped("newcomer-clear", [0, 0, 1.2, 1.1], { cloud: 1 })]);

    // Approximate pan-back must keep west-top above mid and refuse displacement by newcomer-clear.
    const back = catalog.buildVisibleMosaic(approxWest, { ...opts, painterStack });
    assert.deepEqual(back.scenes.map((s) => s.id), ["mid", "west-top"]);
  });

  test("side-trip pins do not block full coverage when zooming back out to a wide viewport", () => {
    const catalog = new LazyStacCatalog();
    const wide = bboxTo3857([0, 0, 3, 1]);
    const eastView = bboxTo3857([1, 0, 2, 1]);
    const westView = bboxTo3857([0, 0, 1, 1]);
    const opts = { sticky: true, filter: { maxScenes: 2, fillViewport: true } };
    catalog.addItems([shaped("west", [0, 0, 1, 1], { cloud: 2 })]);
    let { painterStack } = catalog.buildVisibleMosaic(wide, { ...opts, painterStack: null });
    catalog.addItems([shaped("east", [1, 0, 2, 1], { cloud: 35 })]);
    ({ painterStack } = catalog.buildVisibleMosaic(eastView, { ...opts, painterStack }));
    ({ painterStack } = catalog.buildVisibleMosaic(westView, { ...opts, painterStack }));
    catalog.addItems([shaped("clear", [1, 0, 3, 1], { cloud: 1 })]);
    const back = catalog.buildVisibleMosaic(wide, { ...opts, painterStack });
    assert.deepEqual(back.scenes.map((s) => s.id), ["clear", "west"]);
    assert.equal(back.footprintCoverage, 1);
  });

  test("approximate IoU match never sacrifices fillViewport coverage vs. prev.pins", () => {
    const catalog = new LazyStacCatalog();
    const opts = { sticky: true, filter: { maxScenes: 2, fillViewport: true } };
    catalog.addItems([shaped("west", [0, 0, 1, 1], { cloud: 2 })]);
    let { painterStack } = catalog.buildVisibleMosaic(bboxTo3857([0, 0, 3, 1]), { ...opts, painterStack: null });
    catalog.addItems([shaped("east", [1, 0, 2, 1], { cloud: 35 })]);
    ({ painterStack } = catalog.buildVisibleMosaic(bboxTo3857([0, 0, 2.5, 1]), { ...opts, painterStack }));
    ({ painterStack } = catalog.buildVisibleMosaic(bboxTo3857([0, 0, 1, 1]), { ...opts, painterStack }));
    catalog.addItems([shaped("clear", [1, 0, 3.1, 1], { cloud: 1 })]);
    const back = catalog.buildVisibleMosaic(bboxTo3857([0, 0, 2.6, 1]), { ...opts, painterStack });
    assert.deepEqual(back.scenes.map((s) => s.id), ["clear", "west"]);
    assert.equal(back.footprintCoverage, 1);
  });

  test("approximate IoU match recognizes equivalent wrapped world copies across the antimeridian", () => {
    const catalog = new LazyStacCatalog();
    const world = 2 * 20037508.342789244;
    const [x178, y0] = lonLatTo3857(178, 0);
    const [x180, y1] = lonLatTo3857(180, 1);
    const span = 2 * (x180 - x178);
    const initialView = [x178, y0, x178 + span, y1];
    const distantView = bboxTo3857([0, 0, 2, 1]);
    const wrappedApprox = [x178 - world + (x180 - x178) * 0.05, y0, x178 + span - world + (x180 - x178) * 0.05, y1];
    const opts = { sticky: true, filter: { maxScenes: 1 } };
    catalog.addItems([shaped("orig", [178, 0, 180, 1], { cloud: 20 }), shaped("far", [0, 0, 2, 1], { cloud: 10 })]);
    let { painterStack } = catalog.buildVisibleMosaic(initialView, { ...opts, painterStack: null });
    ({ painterStack } = catalog.buildVisibleMosaic(distantView, { ...opts, painterStack }));
    catalog.addItems([shaped("clearer", [178, 0, 180, 1], { cloud: 1 })]);
    const back = catalog.buildVisibleMosaic(wrappedApprox, { ...opts, painterStack });
    assert.deepEqual(back.scenes.map((s) => s.id), ["orig"]);
  });

  test("wrapped coverage weights unequal fragments by width regardless of scanline count", () => {
    const catalog = new LazyStacCatalog();
    catalog.addItems([shaped("covered", [177, 0, 180, 1])]);
    const [x, y] = lonLatTo3857(177, 0);
    const [edge, top] = lonLatTo3857(180, 1);
    const view = [x, y, edge + (edge - x) / 3, top];
    const { footprintCoverage } = catalog.buildVisibleMosaic(view, { filter: { fillViewport: true } });
    assert.ok(Math.abs(footprintCoverage - 0.75) < 1e-10, String(footprintCoverage));
  });

  test("a wrapped viewport across the antimeridian is covered on both sides", () => {
    const catalog = new LazyStacCatalog();
    catalog.addItems([shaped("west-of-180", [178, 0, 180, 1]), shaped("east-of-180", [-180, 0, -178, 1])]);
    const [x178, y0] = lonLatTo3857(178, 0);
    const [, y1] = lonLatTo3857(0, 1);
    const wrapped = [x178, y0, x178 + 2 * (20037508.342789244 - x178), y1];
    const ids = catalog.buildVisibleMosaic(wrapped, { filter: {} }).scenes.map((s) => s.id).sort();
    assert.deepEqual(ids, ["east-of-180", "west-of-180"]);
  });

  test("a bbox crossing the antimeridian without geometry falls back to both of its parts", () => {
    const catalog = new LazyStacCatalog();
    catalog.addItems([makeItem("crossing", [179, 0, -179, 1])]);
    const east = bboxTo3857([-179.5, 0.2, -179.2, 0.8]);
    assert.deepEqual(catalog.buildVisibleMosaic(east, { filter: {} }).scenes.map((s) => s.id), ["crossing"]);
  });

  test("a pinned scene still adding ground survives a clearer newcomer that covers more", () => {
    const view = bboxTo3857([0, 0, 1, 1]);
    const build = (catalog, sticky) =>
      catalog.buildVisibleMosaic(view, { sticky, filter: {} }).scenes.map((s) => s.id);
    const catalog = new LazyStacCatalog();
    catalog.addItems([shaped("incumbent", [0, 0, 0.7, 1], { cloud: 5 })]);
    assert.deepEqual(build(catalog, true), ["incumbent"]);
    catalog.addItems([shaped("clearer", [0, 0, 1, 1], { cloud: 1 })]);
    assert.deepEqual(build(catalog, true), ["clearer", "incumbent"], "incumbent stays on top");
    catalog.rerank();
    assert.deepEqual(build(catalog, false), ["clearer"], "a fresh ranking needs only the clearer scene");
  });

  test("post-prune refill fills slots freed when redundancy pruning drops an overlapping pick", () => {
    const view = bboxTo3857([0, 0, 1, 1]);
    const catalog = new LazyStacCatalog();
    // Greedy picks west-clear (0.5 * 1.0 = 0.5) then wide-mid (0.3 * 0.5 = 0.15), hitting
    // maxScenes: 2. Pruning drops west-clear (fully covered by wide-mid), freeing a slot
    // that refill must populate with east-gap for 100% coverage.
    catalog.addItems([
      shaped("west-clear", [0, 0, 0.5, 1], { cloud: 0 }),
      shaped("wide-mid", [0, 0, 0.8, 1], { cloud: 8 }),
      shaped("east-gap", [0.8, 0, 1.0, 1], { cloud: 15 }),
    ]);
    const filled = catalog.buildVisibleMosaic(view, { filter: { maxScenes: 2, fillViewport: true } });
    assert.deepEqual(filled.scenes.map((s) => s.id), ["east-gap", "wide-mid"]);
    assert.equal(filled.footprintCoverage, 1);

    // Also works without fillViewport (refill itself is independent of coverage-first retry).
    const plain = catalog.buildVisibleMosaic(view, { filter: { maxScenes: 2 } });
    assert.deepEqual(plain.scenes.map((s) => s.id), ["east-gap", "wide-mid"]);
  });

  test("unconstrained fillViewport preserves cloud-quality picks instead of switching to a cloudier full scene", () => {
    const view = bboxTo3857([0, 0, 1, 1]);
    const catalog = new LazyStacCatalog();
    catalog.addItems([
      shaped("A", [0, 0, 0.6, 1], { cloud: 0 }),
      shaped("B", [0, 0, 1.0, 1], { cloud: 25 }),
      shaped("C", [0.5, 0, 1.0, 1], { cloud: 0 }),
    ]);
    const res = catalog.buildVisibleMosaic(view, { filter: { maxScenes: 170, fillViewport: true } });
    assert.deepEqual(res.scenes.map((s) => s.id).sort(), ["A", "C"]);
    assert.equal(res.footprintCoverage, 1);
  });

  test("constrained fillViewport retries coverage-first with soft pins when maxScenes leaves reachable ground bare", () => {
    const tileGrid = (prefix, cols, rows, [w, s, e, n], cloud) => {
      const out = [];
      const dx = (e - w) / cols;
      const dy = (n - s) / rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          out.push(shaped(`${prefix}-${r}-${c}`, [w + c * dx, s + r * dy, w + (c + 1) * dx, s + (r + 1) * dy], { cloud }));
        }
      }
      return out;
    };
    const wide = bboxTo3857([0, 0, 10, 4]);
    // 170 0%-cloud western partials (74.8% of viewport) outscore 88 larger 25%-cloud full tiles
    // under quality-weighted greedy (0.176 * 1.0 > 0.455 * 0.242), exhausting maxScenes: 170.
    const westPartials = tileGrid("west", 17, 10, [0, 0, 7.48, 4], 0);
    const fullTiles = tileGrid("full", 11, 8, [0, 0, 10, 4], 25);

    const catalog = new LazyStacCatalog({ maxItems: 1000 });
    catalog.addItems([...westPartials, ...fullTiles]);
    const res = catalog.buildVisibleMosaic(wide, { filter: { maxScenes: 170, fillViewport: true } });
    assert.equal(res.footprintCoverage, 1);
    assert.equal(res.scenes.length, 88);

    // Earlier sticky pins on the 170 western partials must also yield under a binding cap.
    const stickyCat = new LazyStacCatalog({ maxItems: 1000 });
    stickyCat.addItems(westPartials);
    const initial = stickyCat.buildVisibleMosaic(wide, { sticky: true, filter: { maxScenes: 170, fillViewport: true } });
    assert.equal(initial.scenes.length, 170);
    assert.ok(initial.footprintCoverage < 0.8);
    stickyCat.addItems(fullTiles);
    const after = stickyCat.buildVisibleMosaic(wide, { sticky: true, filter: { maxScenes: 170, fillViewport: true } });
    assert.equal(after.footprintCoverage, 1);
    assert.equal(after.scenes.length, 88);
  });

  test("coverage-first retry with a bbox fallback never regresses viewport coverage", () => {
    const view = bboxTo3857([0, 0, 1, 1]);
    const catalog = new LazyStacCatalog();
    // Quality mode picks A (0.4, cloud 0); coverage retry picks B (0.9, cloud 30).
    // Bbox-only fallback D (0.9..1.0, cloud 5) outranks B by cloud but must not evict B under cap: 1.
    catalog.addItems([
      shaped("A", [0, 0, 0.4, 1], { cloud: 0 }),
      shaped("B", [0, 0, 0.9, 1], { cloud: 30 }),
      makeItem("D", [0.9, 0, 1, 1], { cloud: 5 }),
    ]);
    const res = catalog.buildVisibleMosaic(view, { filter: { maxScenes: 1, fillViewport: true } });
    assert.deepEqual(res.scenes.map((s) => s.id), ["B"]);
    assert.ok(res.footprintCoverage >= 0.89, `expected >= 0.89 coverage, got ${res.footprintCoverage}`);
  });

  test("coverage-first retry across an antimeridian-wrapped viewport never regresses coverage", () => {
    const [x178, y0] = lonLatTo3857(178, 0);
    const [, y1] = lonLatTo3857(0, 1);
    const wrapped = [x178, y0, x178 + 2 * (20037508.342789244 - x178), y1];
    const catalog = new LazyStacCatalog();
    // Quality picks west-small (25% of viewport, cloud 0) and east-sliver (12.5%, cloud 5) -> cap: 1 keeps west-small.
    // Coverage retry finds west-full (50%, cloud 30) and must not let east-sliver (cloud 5) evict it under cap: 1.
    catalog.addItems([
      shaped("west-small", [178, 0, 179, 1], { cloud: 0 }),
      shaped("west-full", [178, 0, 180, 1], { cloud: 30 }),
      shaped("east-sliver", [-180, 0, -179.5, 1], { cloud: 5 }),
    ]);
    const res = catalog.buildVisibleMosaic(wrapped, { filter: { maxScenes: 1, fillViewport: true } });
    assert.deepEqual(res.scenes.map((s) => s.id), ["west-full"]);
    assert.ok(res.footprintCoverage >= 0.49, `expected >= 0.49 coverage, got ${res.footprintCoverage}`);
  });

  test("post-prune refill with a bbox fallback never drops an exact pick to regress coverage", () => {
    const view = bboxTo3857([0, 0, 1, 1]);
    const catalog = new LazyStacCatalog();
    // Greedy picks A (0..0.5, 0%) + B (0..0.8, 8%), prunes A, refills with C (0.8..0.9, 3%).
    // Bbox-only fallback D (0.9..1, 5%) outranks B by cloud but must not displace B under cap: 2.
    catalog.addItems([
      shaped("A", [0, 0, 0.5, 1], { cloud: 0 }),
      shaped("B", [0, 0, 0.8, 1], { cloud: 8 }),
      shaped("C", [0.8, 0, 0.9, 1], { cloud: 3 }),
      makeItem("D", [0.9, 0, 1, 1], { cloud: 5 }),
    ]);
    const filled = catalog.buildVisibleMosaic(view, { filter: { maxScenes: 2, fillViewport: true } });
    assert.deepEqual(filled.scenes.map((s) => s.id), ["B", "C"]);
    assert.ok(filled.footprintCoverage >= 0.8929, `expected >= 0.8929 coverage, got ${filled.footprintCoverage}`);

    const plain = catalog.buildVisibleMosaic(view, { filter: { maxScenes: 2 } });
    assert.deepEqual(plain.scenes.map((s) => s.id), ["B", "C"]);
  });

  test("coverage-first retry breaks only exact gain ties by priority so 96% cannot displace 100%", () => {
    const view = bboxTo3857([0, 0, 1, 1]);
    const catalog = new LazyStacCatalog();
    catalog.addItems([
      shaped("near-full", [0, 0, 0.96, 1], { cloud: 0 }),
      shaped("full", [0, 0, 1, 1], { cloud: 25 }),
    ]);
    const res = catalog.buildVisibleMosaic(view, { filter: { maxScenes: 1, fillViewport: true } });
    assert.deepEqual(res.scenes.map((s) => s.id), ["full"]);
    assert.equal(res.footprintCoverage, 1);
  });
});

describe("STAC discovery & coverage validity (#13a, #13b, #13c)", () => {
  test("#13a: concurrent disjoint viewports in the same snapped cell still gap-assess the waiter", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({
      fetchImpl,
      padFraction: 0,
      limit: 1,
      maxGapRequests: 1,
    });
    // Two disjoint viewports inside the same level-8 Web Mercator cell [0, 0, S, S].
    const S = (2 * 20037508.342789244) / 256;
    const v1 = [0.05 * S, 0.2 * S, 0.4 * S, 0.8 * S];
    const v2 = [0.6 * S, 0.2 * S, 0.95 * S, 0.8 * S];
    const v1Bbox = bounds3857ToBbox4326(v1);
    const v2Bbox = bounds3857ToBbox4326(v2);

    const p1 = catalog.ensureCoverage(v1);
    const p2 = catalog.ensureCoverage(v2);
    await flush();
    // Both share the single primary cell POST.
    assert.equal(calls.length, 1);
    assert.equal(catalog.sharedRequests, 1);

    // Primary POST returns a truncated first page (1 === limit) covering only v1.
    calls[0].respond([makeItem("S1", v1Bbox, { cloud: 2 })]);
    await flush();
    await flush();

    // v2 must trigger a gap-assessment follow-up POST (no duplicate primary POST).
    assert.equal(calls.length, 2);
    assert.equal(calls[1].body.intersects?.type, "MultiPoint");
    calls[1].respond([makeItem("S2", v2Bbox, { cloud: 3 })]);

    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.fetched, true);
    assert.equal(r2.fetched, true);
    assert.equal(r2.shared, true);
    assert.equal(catalog.stacQueries, 2);
    assert.deepEqual(catalog.visibleItems(v2).map((i) => i.id), ["S2"]);
  });

  test("#13b: same-bbox item replacement with cloud 5 -> 98 invalidates dependent coverage", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, padFraction: 0 });
    const p = catalog.ensureCoverage(TAHOE, { maxCloudCover: 50 });
    await flush();
    calls[0].respond([makeItem("A", [-120.6, 38.7, -119.7, 39.4], { cloud: 5 })]);
    await p;
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 50 }), true);

    // Replace A with identical ID and bbox, but cloud cover 98 (ineligible under cap 50).
    catalog.addItems([makeItem("A", [-120.6, 38.7, -119.7, 39.4], { cloud: 98 })]);
    assert.equal(catalog.isCovered(TAHOE, { maxCloudCover: 50 }), false);
  });

  test("#13c: forced complete refresh returning [] retires disappeared items while preserving other regions", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, padFraction: 0 });
    const eastView = shift(TAHOE, 500000);
    const eastBbox = bounds3857ToBbox4326(eastView);

    const p1 = catalog.ensureCoverage(TAHOE);
    const p2 = catalog.ensureCoverage(eastView);
    await flush();
    calls[0].respond([makeItem("A")]);
    calls[1].respond([makeItem("B", eastBbox)]);
    await Promise.all([p1, p2]);
    assert.deepEqual(catalog.visibleItems(TAHOE).map((i) => i.id), ["A"]);
    assert.deepEqual(catalog.visibleItems(eastView).map((i) => i.id), ["B"]);

    // Forced complete refresh for TAHOE returns []: A disappeared and must be retired.
    const forced = catalog.ensureCoverage(TAHOE, { force: true });
    await flush();
    assert.equal(calls.length, 3);
    calls[2].respond([]);
    await forced;

    assert.deepEqual(catalog.visibleItems(TAHOE), []);
    assert.deepEqual(catalog.visibleItems(eastView).map((i) => i.id), ["B"]);
  });

  test("#13c + #13b: forced complete refresh with semantic replacement still retires disappeared items", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, padFraction: 0 });

    const initial = catalog.ensureCoverage(TAHOE);
    await flush();
    calls[0].respond([
      makeItem("A", [-120.6, 38.7, -119.7, 39.4], { cloud: 5 }),
      makeItem("B", [-120.6, 38.7, -119.7, 39.4], { cloud: 5 }),
    ]);
    await initial;
    assert.deepEqual(catalog.visibleItems(TAHOE).map((i) => i.id).sort(), ["A", "B"]);

    // Force-refresh with complete response where A's cloud changed (5 -> 6) and B disappeared.
    const forced = catalog.ensureCoverage(TAHOE, { force: true });
    await flush();
    calls[1].respond([makeItem("A", [-120.6, 38.7, -119.7, 39.4], { cloud: 6 })]);
    await forced;

    const visible = catalog.visibleItems(TAHOE);
    assert.deepEqual(visible.map((i) => i.id), ["A"]);
    assert.equal(visible[0].properties["eo:cloud_cover"], 6);
  });

  test("#13c: shared item backed by two regions survives forced complete refresh of only one region", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl, padFraction: 0 });
    const eastView = shift(TAHOE, 500000);
    const wideBbox = [
      bounds3857ToBbox4326(TAHOE)[0],
      bounds3857ToBbox4326(TAHOE)[1],
      bounds3857ToBbox4326(eastView)[2],
      bounds3857ToBbox4326(eastView)[3],
    ];
    const shared = makeItem("SHARED", wideBbox, { cloud: 5 });

    const p1 = catalog.ensureCoverage(TAHOE);
    const p2 = catalog.ensureCoverage(eastView);
    await flush();
    calls[0].respond([shared, makeItem("ONLY-WEST")]);
    calls[1].respond([shared]);
    await Promise.all([p1, p2]);

    // Force-refresh TAHOE with []: ONLY-WEST is retired, SHARED survives because eastView still backs it.
    const forced = catalog.ensureCoverage(TAHOE, { force: true });
    await flush();
    calls[2].respond([]);
    await forced;

    assert.deepEqual(catalog.visibleItems(TAHOE).map((i) => i.id), ["SHARED"]);
    assert.deepEqual(catalog.visibleItems(eastView).map((i) => i.id), ["SHARED"]);
  });

  test("#16a: late gap assessment completing after forced complete refresh does not resurrect scenes", async () => {
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({
      fetchImpl,
      padFraction: 0,
      limit: 1,
      maxGapRequests: 1,
    });
    const S = (2 * 20037508.342789244) / 256;
    const v1 = [0.05 * S, 0.2 * S, 0.4 * S, 0.8 * S];
    const v2 = [0.6 * S, 0.2 * S, 0.95 * S, 0.8 * S];
    const v1Bbox = bounds3857ToBbox4326(v1);
    const v2Bbox = bounds3857ToBbox4326(v2);

    // 1. Seed a truncated region covering v1.
    const p1 = catalog.ensureCoverage(v1);
    await flush();
    assert.equal(calls.length, 1);
    calls[0].respond([makeItem("S1", v1Bbox, { cloud: 2 })]);
    await p1;
    assert.equal(catalog.size, 1);

    // 2. Start a gap assessment for v2 in the same cell (leaves assessRegion in flight).
    const pGap = catalog.ensureCoverage(v2);
    await flush();
    assert.equal(calls.length, 2);
    assert.equal(calls[1].body.intersects?.type, "MultiPoint");

    // 3. Forced complete refresh returns [], retiring the originating region and S1.
    const pForce = catalog.ensureCoverage(v1, { force: true });
    await flush();
    assert.equal(calls.length, 3);
    calls[2].respond([]);
    await pForce;
    assert.equal(catalog.size, 0);

    // 4. Late gap assessment resolves with a scene: must be discarded, never resurrecting items.
    calls[1].respond([makeItem("ZOMBIE", v2Bbox, { cloud: 1 })]);
    const gapResult = await pGap;
    assert.equal(gapResult.added, 0);
    assert.equal(catalog.size, 0);
    assert.deepEqual(catalog.visibleItems(v2), []);
  });
});

// ---- Sweep #5: re-rank intent has one owner per painter stack ----
describe("single-owner rerank", () => {
  const opts = { filter: { dedupeByGridCode: false }, sticky: true, rankKey: 1 };
  const seeded = () => {
    const catalog = new LazyStacCatalog();
    catalog.addItems([makeItem("old", undefined, { cloud: 9 })]);
    return catalog;
  };

  test("catalog.rerank() never leaks into builds that own their painter stack", () => {
    const catalog = seeded();
    let mine = catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: null });
    assert.equal(mine.stack.reason, "initial");
    mine = catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: mine.painterStack });
    assert.equal(mine.stack.reason, "pan");

    catalog.rerank();
    // Before: the catalog flag was read by isolated builds but only ever reset by catalog-wide
    // ones, so every per-viewport build reported "rerank" from here on.
    for (let i = 0; i < 3; i++) {
      mine = catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: mine.painterStack });
      assert.equal(mine.stack.reason, "pan", `isolated build ${i} after catalog.rerank()`);
      assert.equal(mine.stack.pinned, 1, "and its pins are untouched");
    }
    // The catalog-wide stack still consumes its own request, exactly once.
    assert.equal(catalog.buildVisibleMosaic(TAHOE, opts).stack.reason, "rerank");
    assert.equal(catalog.buildVisibleMosaic(TAHOE, opts).stack.reason, "pan");
  });

  test("`rerank: true` marks one build as a re-rank and ranks it from scratch", () => {
    const catalog = seeded();
    let mine = catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: null });
    catalog.addItems([makeItem("better", undefined, { cloud: 1 })]);
    mine = catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: mine.painterStack });
    assert.deepEqual(mine.scenes.map((s) => s.id), ["better", "old"], "sticky: the incumbent stays on top");
    assert.equal(mine.stack.outranked, 1);

    const reranked = catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: mine.painterStack, rerank: true });
    assert.equal(reranked.stack.reason, "rerank");
    assert.deepEqual([reranked.stack.mode, reranked.stack.pinned, reranked.stack.outranked], ["ranked", 0, 0]);
    assert.deepEqual(reranked.scenes.map((s) => s.id), ["old", "better"], "the sort applies despite sticky: true");
    // The intent lived in that call's options only.
    const next = catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: reranked.painterStack });
    assert.equal(next.stack.reason, "pan");
    assert.equal(next.stack.pinned, 2);
  });

  test("an isolated re-rank neither sets nor consumes the catalog-wide request", () => {
    const catalog = seeded();
    assert.equal(catalog.buildVisibleMosaic(TAHOE, opts).stack.reason, "initial");
    catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: null, rerank: true });
    assert.equal(catalog.buildVisibleMosaic(TAHOE, opts).stack.reason, "pan", "not set by an isolated re-rank");
    catalog.rerank();
    catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: null, rerank: true });
    catalog.buildVisibleMosaic(TAHOE, { ...opts, painterStack: null });
    assert.equal(catalog.buildVisibleMosaic(TAHOE, opts).stack.reason, "rerank", "not consumed by isolated builds");
  });

  test("clear() leaves no re-rank request behind", () => {
    const catalog = seeded();
    catalog.rerank();
    catalog.clear();
    catalog.addItems([makeItem("old", undefined, { cloud: 9 })]);
    assert.equal(catalog.buildVisibleMosaic(TAHOE, opts).stack.reason, "initial");
  });
});

test("a bounded search resumes eastern holes on revisit without repeating the bbox", async () => {
  const requests = [];
  const middle = makeItem("middle", [-120.2, 38.7, -120, 39.4]);
  const west = makeItem("west", [-120.6, 38.7, -120.2, 39.4]);
  const east = makeItem("east", [-120, 38.7, -119.6, 39.4]);
  const catalog = new LazyStacCatalog({
    limit: 1, maxGapRequests: 1,
    fetchImpl: async (_, init) => {
      const body = JSON.parse(init.body);
      requests.push(body);
      if (body.bbox) return ok([middle]);
      // A western-first server always spends its one slot in the west if possible.
      return ok([body.intersects.coordinates.some(([x]) => x < -120.2) ? west : east]);
    },
  });
  assert.equal((await catalog.ensureCoverage(TAHOE)).partial, true);
  assert.equal(requests.length, 2);
  assert.equal(catalog.isCovered(TAHOE), false);
  assert.equal((await catalog.ensureCoverage(TAHOE)).fetched, true);
  assert.equal(requests.length, 3);
  assert.ok(requests[2].intersects.coordinates.every(([x]) => x > -120));
  assert.equal(requests[2].datetime, undefined, "new points must see the original time window");
  assert.equal(catalog.buildVisibleMosaic(TAHOE, { filter: { fillViewport: true } }).footprintCoverage, 1);
  assert.equal((await catalog.ensureCoverage(TAHOE)).fetched, false);
});

for (const outcome of ["empty", "duplicate", "complete"]) {
  test(`an exhausted ${outcome} follow-up settles the view across six visits`, async () => {
    const middle = makeItem("middle", [-120.2, 38.7, -120, 39.4]);
    const west = makeItem("west", [-120.6, 38.7, -120.2, 39.4]);
    const catalog = new LazyStacCatalog({
      limit: 1, maxGapRequests: 1,
      fetchImpl: async (_, init) => {
        if (JSON.parse(init.body).bbox || outcome === "duplicate") return ok([middle]);
        if (outcome === "empty") return ok([]);
        return { ...ok([west]), json: async () => ({ type: "FeatureCollection", features: [west], numberMatched: 1 }) };
      },
    });
    const visits = [];
    for (let i = 0; i < 6; i++) visits.push(await catalog.ensureCoverage(TAHOE));
    assert.equal(catalog.stacQueries, 2);
    assert.ok(visits.every(result => !result.partial));
    assert.equal(catalog.isCovered(TAHOE), true);
  });
}

test("a new item leaving the identical seam request settles the view", async () => {
  // A sub-cell strip has no sample centers to alternate, and no timestamp narrows the query.
  const catalog = new LazyStacCatalog({
    limit: 1, maxGapRequests: 1,
    fetchImpl: async (_, init) => {
      const id = JSON.parse(init.body).bbox ? "first" : "second";
      return ok([makeItem(id, [-120.6, 38.7, -119.901, 39.4], { datetime: null })]);
    },
  });
  const result = await catalog.ensureCoverage(TAHOE);
  assert.equal(result.added, 2);
  assert.equal(result.partial, false);
  assert.equal((await catalog.ensureCoverage(TAHOE)).fetched, false);
  assert.equal(catalog.stacQueries, 2);
});

/** A STAC API over `scenes` in the given order that reports how many match. */
const gapServer = (scenes) => async (_, init) => {
  const { bbox, intersects, datetime = "../..", limit } = JSON.parse(init.body);
  const [from, to] = datetime.split("/").map((end, i) => (end === ".." ? [-Infinity, Infinity][i] : Date.parse(end)));
  const features = scenes.filter(({ bbox: b, properties }) => {
    const time = Date.parse(properties.datetime);
    return time >= from && time <= to &&
      (bbox || intersects.coordinates.some(([x, y]) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]));
  });
  return { ...ok([]), json: async () => ({ type: "FeatureCollection", features: features.slice(0, limit), numberMatched: features.length }) };
};

for (const maxGapRequests of [1, 6]) {
  test(`a full answer for one side of the holes does not settle the other (maxGapRequests: ${maxGapRequests})`, async () => {
    const catalog = new LazyStacCatalog({ limit: 1, maxGapRequests, fetchImpl: gapServer([
      makeItem("middle", [-120.2, 38.7, -120, 39.4]), makeItem("southwest", [-120.6, 38.7, -120.2, 39.05]),
      makeItem("east", [-120, 38.7, -119.6, 39.4]), makeItem("northwest", [-120.6, 39.05, -120.2, 39.4])]) });
    let visits = 0;
    while (!catalog.isCovered(TAHOE)) {
      assert.ok(++visits <= 4, "the view settles");
      await catalog.ensureCoverage(TAHOE);
    }
    assert.equal(catalog.buildVisibleMosaic(TAHOE, { filter: { fillViewport: true } }).footprintCoverage, 1);
    assert.equal(catalog.stacQueries, 4, "each scene took one request");
  });
}

test("a first page of scenes from one time does not hide newer ones from its follow-up", async () => {
  const datetime = "2026-10-01T00:00:00Z";
  const catalog = new LazyStacCatalog({ limit: 2, fetchImpl: gapServer([
    makeItem("w1", [-120.6, 38.7, -120.1, 39.4], { datetime }), makeItem("w2", [-120.6, 38.7, -120.1, 39.4], { datetime }),
    makeItem("east", [-120.1, 38.7, -119.6, 39.4], { datetime: "2026-10-02T00:00:00Z" })]) });
  await catalog.ensureCoverage(TAHOE);
  assert.equal(catalog.buildVisibleMosaic(TAHOE, { filter: { fillViewport: true } }).footprintCoverage, 1);
});

for (const { limit, cap = limit, maxGapRequests, matched = true, requests } of [
  { limit: 1, requests: 2 }, { limit: 1, maxGapRequests: 3, requests: 3 },
  { limit: 1, maxGapRequests: 3, matched: false, requests: 2 },
  { limit: 40, cap: 1, requests: 2 }, { limit: 40, cap: 1, maxGapRequests: 3, requests: 2 },
  { limit: 40, cap: 1, matched: false, requests: 2 },
]) {
  test(`a first page of one scene does not hide newer ones: ${JSON.stringify({ limit, cap, maxGapRequests, matched })}`, async () => {
    const answer = gapServer([makeItem("west", [-120.6, 38.7, -120.1, 39.4], { datetime: "2026-10-01T00:00:00.000Z" }),
      makeItem("east", [-120.1, 38.7, -119.6, 39.4], { datetime: "2026-10-01T00:00:00.001Z" })]);
    const catalog = new LazyStacCatalog({ limit, maxGapRequests, fetchImpl: async (url, init) => {
      const page = await (await answer(url, { body: JSON.stringify({ ...JSON.parse(init.body), limit: cap }) })).json();
      if (!matched) delete page.numberMatched;
      return { ...ok([]), json: async () => page };
    } });
    // Without a count, only a search for a cloud cover doubts a page shorter than its limit.
    const query = matched ? {} : { gapCloudCover: 20 };
    assert.equal((await catalog.ensureCoverage(TAHOE, query)).partial, false);
    assert.equal(catalog.buildVisibleMosaic(TAHOE, { filter: { fillViewport: true } }).footprintCoverage, 1);
    assert.equal(catalog.isCovered(TAHOE, query), true);
    assert.equal(catalog.stacQueries, requests);
  });
}

test("a first page of one scene does not hide newer ones from a later view of it", async () => {
  const at = (id, [w, e], day) => makeItem(id, [w, 38.7, e, 39.4], { datetime: `2026-10-0${day}T00:00:00Z` });
  const catalog = new LazyStacCatalog({ limit: 1, maxGapRequests: 1, fetchImpl: gapServer([
    at("west", [-120.6, -120.1], 1), at("east", [-120.1, -119.6], 2)]) });
  const part = (w, e) => bboxTo3857([w, 38.95, e, 39.0]);
  await catalog.ensureCoverage(part(-120.14, -120.11)); // covered by the first page alone
  const view = part(-120.12, -120.09);
  await catalog.ensureCoverage(view);
  assert.equal(catalog.buildVisibleMosaic(view, { filter: { fillViewport: true } }).footprintCoverage, 1);
});

test("a disabled gap budget keeps the truncated page without certifying its holes", async () => {
  const catalog = new LazyStacCatalog({
    limit: 1, maxGapRequests: 0,
    fetchImpl: async () => ok([makeItem("W", [-120.6, 38.7, -120.1, 39.4])]),
  });
  await catalog.ensureCoverage(TAHOE);
  assert.equal(catalog.size, 1);
  assert.equal(catalog.isCovered(TAHOE), false);
  assert.equal((await catalog.ensureCoverage(TAHOE)).fetched, true);
  assert.equal(catalog.stacQueries, 2);
});

test("replacing a cached band scale invalidates an otherwise unchanged coverage claim", async () => {
  const catalog = new LazyStacCatalog({ limit: 1, fetchImpl: async () => ok([makeItem("A")]) });
  await catalog.ensureCoverage(TAHOE);
  assert.equal(catalog.isCovered(TAHOE), true);
  const changed = makeItem("A");
  changed.assets.red["raster:bands"][0].scale = 0.05;
  catalog.addItems([changed]);
  assert.equal(catalog.isCovered(TAHOE), false);
});

// 80 × 51 sample grid in Mercator. Ocean occupies the first 24 columns.
// Three tall triangular gaps exceed the entire point budget before the short
// northeastern wedge begins. None reaches a column center.
function seamFixture(coast = 24, width = 0.35) {
  const step = 30000;
  const point = (x, y) => epsg3857ToLonLat(-14400000 + x * step, 4000000 + y * step);
  const view = [-14400000, 4000000, -12000000, 5530000];
  const seams = [30, 40, 50, 70];
  const bottom = x => x === 70 ? 49 : 0;
  const polygon = (id, west, east, ring) => ({
    ...makeItem(id, [...point(west, 0), ...point(east, 51)]),
    geometry: { type: "Polygon", coordinates: [ring.map(([x, y]) => point(x, y))] },
  });
  const land = [coast, ...seams].map((x, i) => {
    const east = seams[i] ?? 80;
    const edge = [[i === 0 ? x : x + width, 51]];
    if (bottom(x)) edge.push([x, bottom(x)]);
    return polygon("land-" + i, x, east, [[x, 0], [east, 0], [east, 51], ...edge, [x, 0]]);
  });
  const fillers = seams.map(x => polygon("fill-" + x, x, x + width,
    [[x, 0], [x + width, 0], [x + width, 51], [x, 51], [x, 0]]));
  const cells = request => request.intersects.coordinates.map(p => {
    const [x, y] = lonLatTo3857(...p);
    return [(x - view[0]) / step, (y - view[1]) / step];
  });
  const hits = ([x, y], seam) => {
    const height = (y - bottom(seam)) / (51 - bottom(seam));
    return x > seam && x < seam + width * height;
  };
  return { view, land, seams, fillers, cells, hits };
}

test("one gap POST samples ocean and every sub-cell wedge, including the last two rows", async () => {
  const { view, land, seams, fillers, cells, hits } = seamFixture();
  const calls = [];
  const catalog = new LazyStacCatalog({
    limit: land.length, maxGapRequests: 3,
    fetchImpl: async (_, init) => {
      const request = JSON.parse(init.body);
      calls.push(request);
      if (request.bbox) return ok(land);
      const points = cells(request);
      return ok(fillers.filter((_, i) => points.some(p => hits(p, seams[i]))));
    },
  });
  await catalog.ensureCoverage(view);
  assert.equal(calls.length, 2);
  assert.equal(calls[1].intersects.type, "MultiPoint");
  const points = cells(calls[1]);
  assert.equal(points.length, 128);
  assert.equal(points.filter(([x]) => x < 24).length, 64);
  const mosaic = catalog.buildVisibleMosaic(view, { filter: { fillViewport: true } });
  assert.deepEqual(mosaic.scenes.map(s => s.id).sort(), [...land, ...fillers].map(s => s.id).sort());
  assert.ok(Math.abs(mosaic.footprintCoverage - 0.7) < 1e-10);
});

test("microscopic shared-edge roundoff does not trigger a gap POST", async () => {
  const { view, land } = seamFixture(0, 1e-7);
  const catalog = new LazyStacCatalog({ limit: land.length, fetchImpl: async () => ok(land) });
  await catalog.ensureCoverage(view);
  assert.equal(catalog.stacQueries, 1);
});

test("seams alone use the full point budget and alternate east then west on truncated pages", async () => {
  const { view, land, cells, seams, hits } = seamFixture(0);
  const requests = [];
  const catalog = new LazyStacCatalog({
    limit: 500, maxGapRequests: 3,
    fetchImpl: async (_, init) => {
      const request = JSON.parse(init.body);
      if (request.intersects) requests.push(request);
      // New IDs on truncated pages keep discovery moving without closing any gaps.
      const features = land.map(item => ({ ...item, id: item.id + "-" + requests.length }));
      return { ...ok(features), json: async () => ({ type: "FeatureCollection", features, numberMatched: 600 }) };
    },
  });
  await catalog.ensureCoverage(view);
  assert.equal(requests.length, 3);
  const [all, east, west] = requests.map(cells);
  assert.equal(all.length, 128);
  assert.ok(requests[0].limit > 16, "fragmented seams should raise the limit above the floor");
  assert.ok(seams.every(seam => all.some(p => hits(p, seam))));
  assert.ok(east.length && east.every(([x]) => x >= 40));
  assert.ok(west.length && west.every(([x]) => x < 40));
});

// ---------------------------------------------------------------------------------------------
// Access scopes and redaction (#264)
// ---------------------------------------------------------------------------------------------

describe("access scopes and redaction", () => {
  const SENTINEL = "SENTINELbody264";

  test("a failed STAC search never surfaces the server body", async () => {
    let cancelled = false;
    const fetchImpl = async () => ({ ok: false, status: 403, statusText: `Forbidden ${SENTINEL}`,
      text: async () => `token=${SENTINEL}`, body: { cancel: async () => { cancelled = true; } } });
    await assert.rejects(searchStac("https://e.test/search?token=" + SENTINEL, { limit: 1 }, fetchImpl, {}), (error) => {
      assert.equal(error.message, "STAC search failed (HTTP 403)");
      return true;
    });
    assert.ok(cancelled, "the body is discarded unread");
  });

  test("closing the scope mid-search rejects waiters, clears every cache and refuses later calls", async () => {
    const { createRequestContext } = await import("../host/request_context.js");
    const requests = createRequestContext();
    const { calls, fetchImpl } = deferredFetch();
    const catalog = new LazyStacCatalog({ endpoint: "https://e.test/search", fetchImpl, requests });
    const warm = catalog.ensureCoverage(TAHOE);
    await flush();
    calls.at(-1).respond([makeItem("warm")]);
    await warm;
    assert.equal(catalog.size, 1);
    const pending = catalog.ensureCoverage(shift(TAHOE, 5e5));
    const outcome = pending.then(() => "resolved", (e) => e.name);
    await flush();
    await requests.close();
    calls.at(-1).respond([makeItem("late")]);
    assert.notEqual(await outcome, "resolved");
    assert.equal(catalog.size, 0, "no item survives the close");
    assert.equal(catalog.regionCount, 0);
    await assert.rejects(catalog.ensureCoverage(TAHOE), { name: "RequestContextClosedError" });
    assert.throws(() => new LazyStacCatalog({ fetchImpl, requests }), { name: "RequestContextClosedError" });
  });

  test("GeoParquet errors omit partition URLs and queries; closing clears footers and refuses searches", async () => {
    const { GeoParquetBackend } = await import("../stac/geoparquet.js");
    const { createRequestContext } = await import("../host/request_context.js");
    const size = 4096, bytes = new Uint8Array(size);
    bytes.set([80, 65, 82, 49]); bytes.set([80, 65, 82, 49], size - 4);
    new DataView(bytes.buffer).setUint32(size - 8, 8, true);
    const signedUrl = `https://catalog.example/items.parquet?sig=${SENTINEL}`;
    const headerUrl = "https://private.example/items.parquet";
    let bad = true;
    const inits = [];
    const fetchImpl = async (href, init) => {
      inits.push({ href, cache: init.cache });
      const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
      return new Response(bytes.slice(Number(a), Number(b) + 1), { status: 206, headers: { ETag: '"p1"',
        "Content-Range": bad ? `bytes 0-1/${size}` : `bytes ${a}-${b}/${size}` } });
    };
    const reader = { readFooter: () => ({ columns: ["id"], rowGroups: [] }), readRows: async () => [] };
    const requests = createRequestContext({ routes: [{ id: "tenant", match: "https://private.example/" }] });
    for (const url of [signedUrl, headerUrl]) {
      const backend = new GeoParquetBackend({ manifest: { partitions: [{ url, size, validator: '"p1"' }] }, reader, fetchImpl, requests });
      await assert.rejects(backend.search({ bbox: [-2, -2, 2, 2] }), (error) => {
        assert.ok(!error.message.includes(SENTINEL) && !error.message.includes("items.parquet"), error.message);
        assert.match(error.message, /\[protected\]/);
        return true;
      });
    }
    assert.ok(inits.filter((i) => i.href === headerUrl).every((i) => i.cache === "no-store"));
    bad = false;
    const backend = new GeoParquetBackend({ manifest: { partitions: [{ url: headerUrl, size, validator: '"p1"' }] }, reader, fetchImpl, requests });
    await backend.search({ bbox: [-2, -2, 2, 2] });
    assert.equal(backend.footers.size, 1);
    await requests.close();
    assert.equal(backend.footers.size, 0);
    await assert.rejects(backend.search({ bbox: [-2, -2, 2, 2] }), { name: "RequestContextClosedError" });
  });
});
