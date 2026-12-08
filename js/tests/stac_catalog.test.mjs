// LazyStacCatalog production behaviour (in-flight dedup, abort/timeout, LRU bounds, honest
// coverage, precomputed metadata) and mosaic.ts <-> mosaic.js/mosaic.d.ts parity.
// Run: node --test js/tests/stac_catalog.test.mjs

import { test, describe } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

import {
  LazyStacCatalog, bboxTo3857, isAbortError, isTimeoutError, lonLatTo3857, searchStac,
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
    assert.ok(tsMembers.length > 10, `parsed ${name} members`);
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
    catalog.addItems([half("E", false)], inner(TAHOE));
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
    catalog.addItems([makeItem("E", [-119.95, 38.7, -119.6, 39.4])], inner(TAHOE));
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
