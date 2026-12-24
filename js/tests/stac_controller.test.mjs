// StacViewportController ordering rules (preview-first, latest-wins, race-free query button)
// plus the demo's style keeper and frame batcher. Run: node --test js/tests/stac_controller.test.mjs

import { test, describe } from "node:test";
import assert from "node:assert/strict";

import { LazyStacCatalog, lonLatTo3857 } from "../stac/mosaic.js";
import {
  StacViewportController, createFrameBatcher, createStyleKeeper, declutterLabels, isValidStyle,
} from "../stac/viewport-controller.js";

const flush = () => new Promise((r) => setImmediate(r));

function makeItem(id, bbox, cloud = 5) {
  const band = [{ scale: 0.0001, offset: -0.1, nodata: 0 }];
  const type = "image/tiff; application=geotiff; profile=cloud-optimized";
  return {
    id, type: "Feature", bbox,
    properties: { datetime: "2026-10-15T18:50:00Z", "eo:cloud_cover": cloud, "grid:code": `G-${id}`, "proj:epsg": 32610 },
    assets: {
      red: { href: `https://e.test/${id}/B04.tif`, type, "raster:bands": band },
      nir: { href: `https://e.test/${id}/B08.tif`, type, "raster:bands": band },
    },
  };
}
const view3857 = (w, s, e, n) => [...lonLatTo3857(w, s), ...lonLatTo3857(e, n)];
const VIEW_A = view3857(-120.3, 38.9, -119.9, 39.2); // Tahoe: uncovered at first
const VIEW_B = view3857(6.0, 46.0, 6.5, 46.4); // Alps: pre-covered
const ITEM_A = makeItem("A", [-120.6, 38.7, -119.7, 39.4]);
const ITEM_B = makeItem("B", [5.8, 45.9, 6.8, 46.6]);

function deferredFetch() {
  const calls = [];
  const fetchImpl = (_url, init) => new Promise((resolve, reject) => {
    calls.push({
      body: JSON.parse(init.body),
      signal: init.signal,
      respond: (features) => resolve({ ok: true, status: 200, statusText: "OK", json: async () => ({ features }) }),
      fail: reject,
    });
  });
  return { calls, fetchImpl };
}

/** Controller over a real LazyStacCatalog with a manual fetch, a mutable view and filter. */
function harness({ catalog, fetchImpl, stacCloudFloor, fillCloudFloor, fillGapRequests } = {}) {
  const net = fetchImpl ? null : deferredFetch();
  const cat = catalog ?? new LazyStacCatalog({ fetchImpl: fetchImpl ?? net.fetchImpl, padFraction: 0.3 });
  const state = { view: VIEW_A, filter: { maxCloudCover: 25, maxScenes: 8, requiredAssets: ["red", "nir"] }, autoFetch: true };
  const queryButton = { disabled: false };
  const renders = [];
  const infos = [];
  const statuses = [];
  const discovery = [];
  const controller = new StacViewportController({
    catalog: cat, stacCloudFloor, fillCloudFloor, fillGapRequests,
    getBounds: () => state.view,
    getFilter: () => ({ ...state.filter }),
    autoFetch: () => state.autoFetch,
    queryButton,
    setStatus: (s) => statuses.push(s),
    onDiscovery: (e) => discovery.push(e),
    render: (mosaic, info) => {
      infos.push(info);
      renders.push({ phase: info.phase, seq: info.seq, ids: mosaic.scenes.map((s) => s.id) });
    },
  });
  return { controller, catalog: cat, calls: net?.calls, state, queryButton, renders, infos, statuses, discovery };
}

test("fill mode checks the drawable cache before searching and honors a forced refresh", async () => {
  const h = harness();
  h.state.filter.fillViewport = true;
  h.catalog.addItems([ITEM_A]);
  assert.equal(h.controller.build().footprintCoverage, 1);
  assert.equal((await h.controller.refresh()).fetched, false);
  assert.equal(h.calls.length, 0);
  const forced = h.controller.refresh({ forceStac: true });
  await flush();
  h.calls[0].respond([ITEM_A]);
  await forced;
  assert.equal(h.calls.length, 1);
});

test("fill mode can restrict the initial POST to eligible scenes without changing fixed counts", async () => {
  const h = harness({ stacCloudFloor: 60, fillCloudFloor: 0, fillGapRequests: 3 });
  h.state.filter.fillViewport = true;
  assert.deepEqual(h.controller.stacQuery(), { maxCloudCover: 25, gapCloudCover: 25, maxGapRequests: 3 });
  const pending = h.controller.refresh();
  await flush();
  assert.equal(h.calls[0].body.query["eo:cloud_cover"].lte, 25);
  h.calls[0].respond([ITEM_A]);
  await pending;
  h.state.filter.fillViewport = false;
  assert.deepEqual(h.controller.stacQuery(), { maxCloudCover: 60 });
});

test("fill mode inherits a configured STAC floor when the override is omitted", () => {
  const h = harness({ stacCloudFloor: 40 });
  h.state.filter.fillViewport = true;
  assert.deepEqual(h.controller.stacQuery(), { maxCloudCover: 40, gapCloudCover: 25 });
  h.state.filter.maxCloudCover = 45;
  assert.deepEqual(h.controller.stacQuery(), { maxCloudCover: 45, gapCloudCover: 45 });
});

test("a cached item excluded by the filter cannot suppress a gap search", async () => {
  const h = harness();
  h.state.filter.fillViewport = true;
  h.catalog.addItems([makeItem("cloudy", ITEM_A.bbox, 40)]);
  assert.equal(h.controller.build().footprintCoverage, 0);
  assert.deepEqual(h.controller.stacQuery(), { maxCloudCover: 50, gapCloudCover: 25 });
  const pending = h.controller.refresh();
  await flush();
  h.calls[0].respond([ITEM_A]);
  await pending;
  assert.equal(h.controller.build().footprintCoverage, 1);
});

describe("query button never sticks disabled", () => {
  test("delayed A -> covered B renders -> A settles: button re-enabled, A never renders", async () => {
    const h = harness();
    h.catalog.addItems([ITEM_B], view3857(5.5, 45.5, 7.0, 46.9));
    const pA = h.controller.refresh();
    await flush();
    assert.equal(h.queryButton.disabled, true);
    assert.equal(h.calls.length, 1);

    h.state.view = VIEW_B;
    const pB = h.controller.refresh();
    assert.deepEqual(h.renders.at(-1), { phase: "final", seq: 2, ids: ["B"] });
    const [rA, rB] = await Promise.all([pA, pB]);
    assert.equal(rA.superseded, true);
    assert.equal(rB.fetched, false);
    assert.equal(h.queryButton.disabled, false);
    // A's search was abandoned by its only waiter, so it was aborted.
    assert.equal(h.calls[0].signal.aborted, true);

    h.calls[0].respond([ITEM_A]); // the response arrives anyway
    await flush();
    assert.equal(h.queryButton.disabled, false);
    assert.equal(h.renders.length, 1);
    assert.equal(h.catalog.size, 1); // aborted responses never enter the cache
  });

  test("same race with a catalog that ignores abort signals", async () => {
    const pending = [];
    const catalog = {
      covered: new Set(),
      isCovered(b) { return this.covered.has(b); },
      ensureCoverage(b, o = {}) {
        if (!o.force && this.isCovered(b)) return Promise.resolve({ fetched: false });
        return new Promise((resolve, reject) => pending.push({ resolve, reject }));
      },
      buildVisibleMosaic(b) { return { scenes: b === VIEW_B ? [{ id: "B" }] : [] }; },
    };
    catalog.covered.add(VIEW_B);
    for (const settle of ["resolve", "reject"]) {
      const h = harness({ catalog });
      h.state.view = VIEW_A;
      const pA = h.controller.refresh();
      assert.equal(h.queryButton.disabled, true);
      h.state.view = VIEW_B;
      await h.controller.refresh();
      assert.deepEqual(h.renders.map((r) => r.ids), [["B"]]);
      assert.equal(h.queryButton.disabled, true); // A's search is genuinely still in flight
      if (settle === "resolve") pending.shift().resolve({ fetched: true });
      else pending.shift().reject(new Error("HTTP 502"));
      const rA = await pA;
      assert.equal(rA.superseded, true);
      assert.equal(h.queryButton.disabled, false, settle);
      assert.deepEqual(h.renders.map((r) => r.ids), [["B"]], "a superseded refresh never renders");
      assert.ok(!h.statuses.some((s) => s.includes("HTTP 502")), "superseded errors stay silent");
    }
  });

  test("A settles before B, overlapping searches, and errors on the latest refresh", async () => {
    const h = harness();
    const pA = h.controller.refresh();
    await flush();
    h.calls[0].respond([ITEM_A]);
    await pA;
    assert.equal(h.queryButton.disabled, false);
    assert.deepEqual(h.renders.at(-1), { phase: "final", seq: 1, ids: ["A"] });

    // Two uncovered refreshes in flight: disabled until both settle; only the latest renders.
    h.state.view = view3857(10, 40, 10.4, 40.3);
    const p1 = h.controller.refresh();
    h.state.view = view3857(20, 40, 20.4, 40.3);
    const p2 = h.controller.refresh();
    await flush();
    assert.equal(h.queryButton.disabled, true);
    h.calls[2].respond([makeItem("C", [19.9, 39.9, 20.5, 40.4])]);
    await Promise.all([p1, p2]);
    assert.equal(h.queryButton.disabled, false);
    assert.deepEqual(h.renders.at(-1).ids, ["C"]);

    // An error on the latest refresh is reported and still re-enables the button.
    h.state.view = view3857(30, 40, 30.4, 40.3);
    const p3 = h.controller.refresh({ forceStac: true });
    await flush();
    h.calls.at(-1).fail(new Error("HTTP 503"));
    const r3 = await p3;
    assert.match(r3.error.message, /503/);
    assert.match(h.statuses.at(-1), /STAC error: HTTP 503/);
    assert.equal(h.queryButton.disabled, false);
  });

  test("a timeout reports distinctly and re-enables the button", async () => {
    const net = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, timeoutMs: 10 });
    const h = harness({ catalog, fetchImpl: net.fetchImpl });
    const r = await h.controller.refresh();
    assert.equal(r.error.name, "TimeoutError");
    assert.match(h.statuses.at(-1), /timed out/);
    assert.equal(h.queryButton.disabled, false);
  });
});

describe("preview first, latest values after await", () => {
  test("cached scenes render before /search; the result re-renders with mid-flight filter edits", async () => {
    const h = harness();
    // Cached but not covered (e.g. from a neighbouring query): previewed immediately.
    const cloudy = makeItem("cloudy", [-120.5, 38.8, -119.8, 39.3], 40);
    h.catalog.addItems([ITEM_A, cloudy]);
    h.state.filter.maxCloudCover = 50;
    const p = h.controller.refresh();
    assert.deepEqual(h.renders, [{ phase: "preview", seq: 1, ids: ["cloudy", "A"] }]);
    assert.match(h.statuses.at(-1), /2 cached scene/);
    await flush();
    // The user drags the cloud slider while the search is in flight.
    h.state.filter.maxCloudCover = 10;
    h.calls[0].respond([ITEM_A, cloudy, makeItem("new", [-120.4, 38.8, -119.9, 39.3], 2)]);
    await p;
    assert.deepEqual(h.renders.at(-1), { phase: "final", seq: 1, ids: ["A", "new"] });
    // The pushed-down cloud cap honours the floor so the slider can filter the cache locally.
    assert.equal(h.calls[0].body.query["eo:cloud_cover"].lte, 50);
  });

  test("build options and dynamic sticky/rank settings are read for the current build", async () => {
    const net = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, padFraction: 0 });
    let sticky = true, revision = 1;
    const draws = [];
    const controller = new StacViewportController({ catalog, getBounds: () => VIEW_A,
      getFilter: () => ({}), sticky: () => sticky, getRankKey: () => revision,
      render: result => draws.push(result) });
    catalog.addItems([ITEM_A]);
    controller.build();
    const refresh = controller.refresh();
    assert.equal(draws.length, 1);
    revision++;
    const cleaner = makeItem("clean", ITEM_A.bbox, 0);
    net.calls[0].respond([cleaner, ITEM_A]);
    await refresh;
    assert.equal(draws.at(-1).scenes.at(-1).id, "clean", "post-search build read the new rank key");
    assert.equal(draws.at(-1).stack.reason, "rank-change");
    assert.equal(controller.build().stack.kept, 2);
    sticky = false;
    assert.equal(controller.build().stack.mode, "ranked");
    assert.equal(controller.build(undefined, { sticky: true }).stack.kept, 2);
    assert.equal(controller.build(undefined, false).stack.mode, "ranked", "legacy flag");
    assert.equal(controller.build(VIEW_A, { rankKey: "season" }).stack.reason, "rank-change");
  });

  test("an empty, uncovered viewport is not rendered empty while its search runs", async () => {
    const h = harness();
    const p = h.controller.refresh();
    assert.equal(h.renders.length, 0);
    await flush();
    h.calls[0].respond([]);
    await p;
    assert.deepEqual(h.renders, [{ phase: "final", seq: 1, ids: [] }]);
  });

  test("a refresh inside an in-flight search joins it instead of aborting it", async () => {
    const h = harness();
    const pA = h.controller.refresh();
    await flush();
    const [x0, y0, x1, y1] = VIEW_A;
    h.state.view = [x0 + 2000, y0 + 2000, x1 + 2000, y1 + 2000]; // small pan, inside the padding
    const pB = h.controller.refresh();
    await flush();
    assert.equal(h.calls.length, 1);
    assert.equal(h.calls[0].signal.aborted, false);
    h.calls[0].respond([ITEM_A]);
    const [rA, rB] = await Promise.all([pA, pB]);
    assert.equal(rA.superseded, true);
    assert.equal(rB.fetched, true);
    assert.deepEqual(h.renders.at(-1), { phase: "final", seq: 2, ids: ["A"] });
    assert.equal(h.queryButton.disabled, false);
  });

  test("auto-fetch off renders cache only; abort() abandons the current wait", async () => {
    const h = harness();
    h.state.autoFetch = false;
    await h.controller.refresh();
    assert.equal(h.calls.length, 0);
    assert.deepEqual(h.renders, [{ phase: "final", seq: 1, ids: [] }]);
    const p = h.controller.refresh({ forceStac: true });
    await flush();
    h.controller.abort();
    const r = await p;
    assert.equal(r.error.name, "AbortError");
    assert.equal(h.queryButton.disabled, false);
    assert.equal(h.calls[0].signal.aborted, true);
  });
});

describe("filter-keyed coverage and discovery reporting", () => {
  test("isCovered and ensureCoverage get the same STAC parameters", async () => {
    const h = harness();
    const seen = [];
    const isCovered = h.catalog.isCovered.bind(h.catalog);
    h.catalog.isCovered = (b, q) => { seen.push(q); return isCovered(b, q); };
    const p = h.controller.refresh();
    await flush();
    assert.deepEqual(seen, [{ maxCloudCover: 50 }]);
    assert.deepEqual(h.controller.stacQuery(), { maxCloudCover: 50 });
    assert.equal(h.calls[0].body.query["eo:cloud_cover"].lte, 50);
    h.calls[0].respond([ITEM_A]);
    await p;
    // Covered for those parameters: panning inside makes no request.
    await h.controller.refresh();
    assert.equal(h.calls.length, 1);
    // A cloud cap above the floor is a looser search: the 50% coverage must not be trusted.
    h.state.filter.maxCloudCover = 80;
    assert.deepEqual(h.controller.stacQuery(), { maxCloudCover: 80 });
    const wide = h.controller.refresh();
    await flush();
    assert.equal(h.calls.length, 2);
    assert.equal(h.calls[1].body.query["eo:cloud_cover"].lte, 80);
    h.calls[1].respond([ITEM_A]);
    await wide;
    // ...and once it settled (complete), tightening back below it is free.
    h.state.filter.maxCloudCover = 10;
    await h.controller.refresh();
    assert.equal(h.calls.length, 2);
  });

  test("searching/settled events and the searched flag, also for unchanged results", async () => {
    const h = harness();
    h.catalog.addItems([ITEM_A]); // cached, not covered
    const p = h.controller.refresh();
    assert.equal(h.controller.searching, true);
    assert.deepEqual(h.discovery, [{ state: "searching", seq: 1, cached: 1 }]);
    assert.deepEqual(h.infos, [{ phase: "preview", seq: 1, searched: false }]);
    await flush();
    h.calls[0].respond([ITEM_A]); // nothing new: the final render will be identical
    await p;
    assert.equal(h.controller.searching, false);
    assert.deepEqual(h.infos.at(-1), { phase: "final", seq: 1, searched: true });
    assert.deepEqual(h.discovery.at(-1), { state: "settled", seq: 1 });

    // Errors settle too; superseded refreshes report nothing.
    h.state.view = view3857(10, 40, 10.4, 40.3);
    const p1 = h.controller.refresh();
    h.state.view = view3857(20, 40, 20.4, 40.3);
    const p2 = h.controller.refresh();
    await flush();
    h.calls.at(-1).fail(new Error("HTTP 500"));
    await Promise.all([p1, p2]);
    const tail = h.discovery.slice(2);
    assert.deepEqual(tail.map((e) => [e.state, e.seq]), [["searching", 2], ["searching", 3], ["settled", 3]]);
    assert.match(tail.at(-1).error.message, /500/);
    assert.equal(h.controller.searching, false);
    // A covered refresh renders final without a search.
    h.state.view = VIEW_A;
    await h.controller.refresh();
    assert.deepEqual(h.infos.at(-1), { phase: "final", seq: 4, searched: false });
  });

  test("abort() settles active discovery once and is a no-op for discovery when idle", async () => {
    const h = harness();
    // Idle abort emits no discovery event.
    h.controller.abort();
    assert.deepEqual(h.discovery, []);

    const p = h.controller.refresh();
    assert.equal(h.controller.searching, true);
    assert.deepEqual(h.discovery, [{ state: "searching", seq: 2, cached: 0 }]);
    await flush();

    h.controller.abort();
    assert.equal(h.controller.searching, false);
    assert.equal(h.discovery.length, 2);
    assert.equal(h.discovery[1].state, "settled");
    assert.equal(h.discovery[1].seq, 3);
    assert.equal(h.discovery[1].aborted, true);
    assert.equal(h.discovery[1].error?.name, "AbortError");

    // A second abort while idle does not emit a duplicate settled event.
    h.controller.abort();
    assert.equal(h.discovery.length, 2);

    const r = await p;
    assert.equal(r.superseded, true);
    assert.equal(r.error?.name, "AbortError");
    assert.equal(h.controller.fetching, 0);
    assert.equal(h.queryButton.disabled, false);
    assert.equal(h.discovery.length, 2, "aborted refresh catch does not emit a second settled");
  });

  test("a cache-only refresh superseding an in-flight search settles discovery", async () => {
    const h = harness();
    // Pre-cover VIEW_B so a refresh on VIEW_B is cache-only (!shouldFetch).
    h.catalog.addItems([ITEM_B], VIEW_B);

    // Start searching uncovered VIEW_A.
    const pSearch = h.controller.refresh();
    assert.equal(h.controller.searching, true);
    assert.deepEqual(h.discovery, [{ state: "searching", seq: 1, cached: 0 }]);
    await flush();

    // Supersede with a cache-only refresh on covered VIEW_B.
    h.state.view = VIEW_B;
    const rCache = await h.controller.refresh();
    assert.deepEqual(rCache, { fetched: false });
    assert.equal(h.controller.searching, false);
    assert.deepEqual(h.discovery, [
      { state: "searching", seq: 1, cached: 0 },
      { state: "settled", seq: 2 },
    ]);
    assert.deepEqual(h.infos.at(-1), { phase: "final", seq: 2, searched: false });

    // Once the superseded search finishes, fetching drops to 0 without extra settled events.
    const rSearch = await pSearch;
    assert.equal(rSearch.superseded, true);
    assert.equal(h.controller.fetching, 0);
    assert.equal(h.queryButton.disabled, false);
    assert.deepEqual(h.discovery, [
      { state: "searching", seq: 1, cached: 0 },
      { state: "settled", seq: 2 },
    ]);
  });
});

describe("discovery key, per-viewport painter stack and cleanup", () => {
  test("a viewport that drifted during the search is not announced as searched unless covered", async () => {
    const h = harness();
    const p = h.controller.refresh();
    await flush();
    h.state.view = VIEW_B; // uncovered: moved while the search for A was in flight
    h.calls[0].respond([ITEM_A]);
    const result = await p;
    assert.equal(result.drifted, true);
    assert.deepEqual(h.infos.at(-1), { phase: "preview", seq: 1, searched: false });
    assert.equal(h.infos.some((i) => i.searched), false);
    assert.deepEqual(h.discovery.at(-1), { state: "settled", seq: 1, covered: false });
    assert.equal(h.controller.searching, false);

    // A live viewport the search did cover is announced as before.
    const covered = harness();
    const r = covered.controller.refresh();
    await flush();
    covered.state.view = covered.state.view.map((v, i) => v + (i < 2 ? 500 : -500));
    covered.calls[0].respond([ITEM_A]);
    assert.equal((await r).drifted, undefined);
    assert.deepEqual(covered.infos.at(-1), { phase: "final", seq: 1, searched: true });
  });

  test("a partial search surfaces honestly in render info, discovery and status", async () => {
    const infos = [];
    const events = [];
    const statuses = [];
    const controller = new StacViewportController({
      catalog: {
        isCovered: () => false,
        ensureCoverage: async () => ({ fetched: true, partial: true }),
        buildVisibleMosaic: () => ({ scenes: [] }),
      },
      getBounds: () => VIEW_A,
      getFilter: () => ({}),
      render: (_m, info) => infos.push(info),
      onDiscovery: (e) => events.push(e),
      setStatus: (t) => statuses.push(t),
    });
    const result = await controller.refresh();
    assert.equal(result.partial, true);
    assert.deepEqual(infos.at(-1), { phase: "final", seq: 1, searched: true, partial: true });
    assert.deepEqual(events.at(-1), { state: "settled", seq: 1, partial: true });
    assert.match(statuses.at(-1), /partial/i);
  });

  test("another viewport's build cannot destabilize this viewport's sticky ranking", async () => {
    const catalog = new LazyStacCatalog({ fetchImpl: () => { throw Error("no network"); } });
    const view = view3857(-120.3, 38.9, -119.9, 39.2);
    const elsewhere = view3857(6.0, 46.0, 6.5, 46.4);
    const slow = makeItem("slow", [-120.6, 38.7, -119.7, 39.4], 40);
    const mid = makeItem("mid", [-120.6, 38.7, -119.7, 39.4], 20);
    catalog.addItems([slow, mid], view);
    catalog.addItems([makeItem("alps", [5.8, 45.9, 6.8, 46.6], 1)], elsewhere);
    const stacks = [];
    const controller = new StacViewportController({
      catalog, getBounds: () => view, getFilter: () => ({ maxCloudCover: 50, maxScenes: 8, requiredAssets: ["red", "nir"] }),
      render: (m) => stacks.push(m.stack),
    });
    await controller.refresh();
    // An unrelated viewport builds against the shared catalog (e.g. a second map).
    catalog.buildVisibleMosaic(elsewhere, { assets: ["red", "nir"], filter: { maxCloudCover: 50 }, sticky: true });
    catalog.addItems([makeItem("clear", [-120.6, 38.7, -119.7, 39.4], 1)], view);
    await controller.refresh();
    const last = stacks.at(-1);
    assert.equal(last.reason, "pan");
    assert.equal(last.pinned, 2, "the viewport's own pins survived");
    assert.deepEqual(last.appendedIds, ["clear"]);
  });

  test("an isolated painter stack never touches the catalog-wide one", () => {
    const catalog = new LazyStacCatalog({ fetchImpl: () => { throw Error("no network"); } });
    const view = view3857(-120.3, 38.9, -119.9, 39.2);
    catalog.addItems([ITEM_A], view);
    const opts = { assets: ["red", "nir"], filter: { maxCloudCover: 50 }, sticky: true };
    const isolated = catalog.buildVisibleMosaic(view, { ...opts, painterStack: null });
    assert.equal(isolated.painterStack.pins.size, 1);
    // The catalog-wide stack is still untouched: a legacy build starts from scratch.
    assert.equal(catalog.buildVisibleMosaic(view, opts).stack.reason, "initial");
  });

  test("a throwing discovery callback never strands fetching, searching or the query button", async () => {
    const h = harness();
    const throwing = new StacViewportController({
      catalog: h.catalog, getBounds: () => h.state.view, getFilter: () => ({ ...h.state.filter }),
      queryButton: h.queryButton, setStatus: () => {},
      onDiscovery: (e) => { if (e.state === "searching") throw new Error("callback boom"); },
      render: () => {},
    });
    const result = await throwing.refresh();
    assert.match(result.error.message, /callback boom/);
    assert.equal(throwing.fetching, 0);
    assert.equal(throwing.searching, false);
    assert.equal(h.queryButton.disabled, false);
    assert.equal(h.calls.length, 0, "no search was started");

    // A synchronous throw from the catalog cleans up too.
    const sync = new StacViewportController({
      catalog: { isCovered: () => false, ensureCoverage: () => { throw new Error("sync boom"); }, buildVisibleMosaic: () => ({ scenes: [] }) },
      getBounds: () => VIEW_A, getFilter: () => ({}), queryButton: h.queryButton, render: () => {},
    });
    assert.match((await sync.refresh()).error.message, /sync boom/);
    assert.equal(sync.fetching, 0);
    assert.equal(sync.searching, false);
    assert.equal(h.queryButton.disabled, false);
  });
});

describe("demo helpers", () => {
  test("declutterLabels keeps non-overlapping on-screen labels up to the cap", () => {
    const box = (x, y, id) => ({ x, y, w: 50, h: 16, id });
    const boxes = [box(0, 0, "a"), box(10, 5, "overlaps a"), box(60, 0, "b"), box(-500, 0, "off-screen"),
      box(0, 30, "c"), box(120, 0, "d")];
    let r = declutterLabels(boxes, { width: 400, height: 300, pad: 2 });
    assert.deepEqual(r.kept.map((b) => b.id), ["a", "b", "c", "d"]);
    assert.equal(r.hidden, 1);
    r = declutterLabels(boxes, { width: 400, height: 300, maxLabels: 2 });
    assert.deepEqual(r.kept.map((b) => b.id), ["a", "b"]);
    assert.equal(r.hidden, 3);
    // A pad wider than the gap rejects near neighbours.
    assert.deepEqual(declutterLabels([box(0, 0, "a"), box(55, 0, "b")], { pad: 10 }).kept.map((b) => b.id), ["a"]);
    // A dense 40x40 grid of overlapping labels stays bounded.
    const dense = [];
    for (let i = 0; i < 1600; i++) dense.push(box((i % 40) * 12, Math.floor(i / 40) * 6, i));
    r = declutterLabels(dense, { width: 500, height: 260, maxLabels: 80 });
    assert.ok(r.kept.length <= 80 && r.kept.length > 10);
    assert.equal(r.kept.length + r.hidden, dense.filter((b) => b.y <= 260).length);
  });

  test("style keeper keeps the last valid stretch while vmin/vmax are invalid", () => {
    const keeper = createStyleKeeper({ rampKind: 1, vmin: -0.25, vmax: 0.75, resample: 1 });
    assert.equal(isValidStyle({ vmin: NaN, vmax: 1 }), false);
    let r = keeper.resolve({ rampKind: 2, vmin: NaN, vmax: 0.75, resample: 1 });
    assert.equal(r.valid, false);
    assert.deepEqual(r.style, { rampKind: 2, vmin: -0.25, vmax: 0.75, resample: 1 });
    r = keeper.resolve({ rampKind: 2, vmin: 1, vmax: 0.5, resample: 1 });
    assert.deepEqual([r.style.vmin, r.style.vmax], [-0.25, 0.75]);
    r = keeper.resolve({ rampKind: 3, vmin: 0, vmax: 0.5, resample: 1 });
    assert.equal(r.valid, true);
    assert.deepEqual(keeper.last, { rampKind: 3, vmin: 0, vmax: 0.5, resample: 1 });
    assert.equal(createStyleKeeper({ vmin: 1, vmax: 0 }).resolve({ vmin: NaN, vmax: 0 }).style, null);
  });

  test("frame batcher runs once per frame however many requests arrive", () => {
    const frames = [];
    let runs = 0;
    const batch = createFrameBatcher(() => runs++, (cb) => frames.push(cb));
    for (let i = 0; i < 50; i++) batch.request();
    assert.equal(frames.length, 1);
    assert.equal(batch.queued, true);
    frames.shift()();
    assert.equal(runs, 1);
    batch.request();
    assert.equal(frames.length, 1);
  });

  test("a mid-flight pan superseding rerank() preserves sticky:false until the next completed render", async () => {
    const stickyFlags = [];
    let releaseFirst;
    let calls = 0;
    const catalog = {
      rerank() {},
      isCovered() { return false; },
      async ensureCoverage(_bounds, opts) {
        calls++;
        if (calls === 1) {
          await new Promise((r) => { releaseFirst = r; });
          if (opts.signal?.aborted) throw opts.signal.reason;
        }
        return { fetched: true };
      },
      buildVisibleMosaic(_bounds, opts) {
        stickyFlags.push(opts.sticky);
        return { scenes: [{ id: "a" }] };
      },
    };
    const ctrl = new StacViewportController({
      catalog,
      getBounds: () => [0, 0, 100, 100],
      getFilter: () => ({ maxCloudCover: 20 }),
      render: () => {},
      sticky: true,
    });
    const pRerank = ctrl.rerank();
    const pPan = ctrl.refresh(); // supersedes rerank() mid-flight without explicit sticky:false
    releaseFirst();
    await Promise.all([pRerank, pPan]);
    // Both preview and final of the superseding pan must have observed sticky:false.
    assert.deepEqual(stickyFlags, [false, false, false]);
    // Subsequent refresh after completion returns to sticky:true.
    await ctrl.refresh();
    assert.equal(stickyFlags.at(-1), true);
  });
});

test("header page discovery overlaps the search and a slow page cannot hold the final render", async () => {
  const h = harness();
  let packSignal;
  h.catalog.readHeaderPacks = (_bounds, _query, signal) => {
    packSignal = signal;
    return new Promise(resolve => signal.addEventListener("abort", resolve, { once: true }));
  };
  const pending = h.controller.refresh();
  assert.ok(packSignal && !packSignal.aborted);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(h.calls.length, 1);
  h.calls[0].respond([ITEM_A]);
  assert.equal((await pending).fetched, true);
  assert.equal(h.renders.at(-1).phase, "final");
  assert.ok(packSignal.aborted);
  assert.equal(h.controller.packReadFailures, 0);
});

test("a broken pack is counted while live STAC coverage still renders", async () => {
  const h = harness();
  h.catalog.readHeaderPacks = () => { throw new Error("Invalid header pack CRC"); };
  const pending = h.controller.refresh();
  await new Promise(resolve => setImmediate(resolve));
  h.calls[0].respond([ITEM_A]);
  assert.equal((await pending).fetched, true);
  assert.equal(h.controller.packReadFailures, 1);
  assert.equal(h.renders.at(-1).phase, "final");
});

test("provisional preview renders do not poison sticky pins before STAC settles", async () => {
  const shaped = (id, bbox, cloud) => {
    const [w, s, e, n] = bbox;
    return {
      ...makeItem(id, bbox, cloud),
      geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] },
    };
  };
  const tileGrid = (prefix, cols, rows, [w, s, e, n], cloud) => {
    const out = [];
    const dx = (e - w) / cols;
    const dy = (n - s) / rows;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        out.push(shaped(`${prefix}-${r}-${c}`, [w + c * dx, s + r * dy, w + (c + 1) * dx, s + (r + 1) * dy], cloud));
      }
    }
    return out;
  };
  const wide = view3857(0, 0, 10, 4);
  const net = deferredFetch();
  const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, padFraction: 0, maxItems: 1000 });
  const draws = [];
  const controller = new StacViewportController({
    catalog,
    getBounds: () => wide,
    getFilter: () => ({ maxCloudCover: 25, maxScenes: 170, fillViewport: true, requiredAssets: ["red", "nir"] }),
    render: (mosaic, info) => draws.push({ mosaic, info }),
  });

  // 170 cached western scenes (74.5% of the viewport) render as a provisional preview.
  catalog.addItems(tileGrid("west", 17, 10, [0, 0, 7.45, 4], 15));
  const pending = controller.refresh();
  await flush();
  assert.equal(draws.length, 1);
  assert.equal(draws[0].info.phase, "preview");
  assert.equal(draws[0].mosaic.scenes.length, 170);
  assert.ok(draws[0].mosaic.footprintCoverage < 0.8);

  // STAC settles with 170 clearer full-coverage scenes; preview pins must not lock them out.
  net.calls[0].respond(tileGrid("full", 17, 10, [0, 0, 10, 4], 2));
  await pending;
  const finalDraw = draws.at(-1);
  assert.equal(finalDraw.info.phase, "final");
  assert.equal(finalDraw.mosaic.footprintCoverage, 1);
  assert.equal(finalDraw.mosaic.stack.pinned, 0, "provisional preview must not commit sticky pins");
  assert.ok(finalDraw.mosaic.scenes.every((s) => s.id.startsWith("full-")));
});

test("#16e: throwing getBounds() or getFilter() aborts prior live search and cleans up controller state", async () => {
  for (const failingHook of ["getBounds", "getFilter"]) {
    let failNow = false;
    let firstSignal = null;
    const events = [];
    const button = { disabled: false };
    const catalog = {
      isCovered() { return false; },
      ensureCoverage(_bounds, opts) {
        firstSignal = opts.signal;
        return new Promise((_resolve, reject) => {
          opts.signal.addEventListener("abort", () => reject(opts.signal.reason), { once: true });
        });
      },
      buildVisibleMosaic() { return { scenes: [] }; },
    };
    const ctrl = new StacViewportController({
      catalog,
      getBounds() {
        if (failNow && failingHook === "getBounds") throw new Error("boom bounds");
        return [0, 0, 100, 100];
      },
      getFilter() {
        if (failNow && failingHook === "getFilter") throw new Error("boom filter");
        return { maxCloudCover: 20 };
      },
      render: () => {},
      queryButton: button,
      onDiscovery: (ev) => events.push(ev),
    });

    const first = ctrl.refresh();
    assert.equal(ctrl.searching, true);
    assert.equal(ctrl.fetching, 1);
    assert.equal(button.disabled, true);
    assert.ok(firstSignal && !firstSignal.aborted);

    failNow = true;
    const second = await ctrl.refresh();
    assert.equal(second.fetched, false);
    assert.equal(second.superseded, false);
    assert.match(second.error.message, new RegExp(failingHook === "getBounds" ? "boom bounds" : "boom filter"));
    assert.equal(firstSignal.aborted, true, `${failingHook} throw must abort prior live search`);

    const firstResult = await first;
    assert.equal(firstResult.superseded, true);
    assert.equal(ctrl.searching, false);
    assert.equal(ctrl.fetching, 0);
    assert.equal(button.disabled, false);
    assert.equal(events.at(-1).state, "settled");
    assert.equal(events.at(-1).error, second.error);
  }
});

test("#16e P2: cache-only renderMosaic throw does not leak unhandled rejection from hit ensureCoverage", async () => {
  const unhandled = [];
  const onUnhandled = (reason) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);
  try {
    const ctrl = new StacViewportController({
      catalog: {
        isCovered() { return true; },
        ensureCoverage() { return Promise.reject(new Error("covered hit failed")); },
        buildVisibleMosaic() { return { scenes: [] }; },
      },
      getBounds: () => [0, 0, 100, 100],
      getFilter: () => ({ maxCloudCover: 20 }),
      render() { throw new Error("render boom"); },
    });
    const res = await ctrl.refresh();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(res.fetched, false);
    assert.match(res.error.message, /render boom/);
    assert.deepEqual(unhandled, []);
  } finally {
    process.off("unhandledRejection", onUnhandled);
  }
});

test("preview() builds against the current stack without committing sticky pins", async () => {
  const net = deferredFetch();
  const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, padFraction: 0 });
  const draws = [];
  const controller = new StacViewportController({
    catalog,
    getBounds: () => VIEW_A,
    getFilter: () => ({ maxCloudCover: 50, maxScenes: 8, requiredAssets: ["red", "nir"] }),
    render: (m) => draws.push(m),
  });

  const cloudy = makeItem("cloudy", ITEM_A.bbox, 20);
  catalog.addItems([cloudy]);
  // Non-committing preview must return the cached scene without pinning it into controller._stack.
  const peeked = controller.preview();
  assert.deepEqual(peeked.scenes.map((s) => s.id), ["cloudy"]);

  // A subsequent settled search returning a cleaner scene must rank it on top with 0 pinned scenes.
  const pending = controller.refresh();
  await flush();
  net.calls[0].respond([cloudy, makeItem("clear", ITEM_A.bbox, 2)]);
  await pending;
  const finalDraw = draws.at(-1);
  assert.equal(finalDraw.stack.pinned, 0, "preview() must not commit sticky pins");
  assert.deepEqual(finalDraw.scenes.map((s) => s.id), ["cloudy", "clear"]);
});

// ---- Sweep #5: the controller is the single owner of its viewport's re-rank intent ----
describe("single-owner rerank", () => {
  /** A cache-only controller over `catalog` recording each render's stack. */
  function viewer(catalog) {
    const draws = [];
    const controller = new StacViewportController({
      catalog,
      getBounds: () => VIEW_A,
      getFilter: () => ({ maxCloudCover: 60, maxScenes: 8, requiredAssets: ["red", "nir"], dedupeByGridCode: false }),
      autoFetch: () => false,
      sticky: true,
      render: (mosaic, info) => draws.push({ phase: info.phase, reason: mosaic.stack.reason, pinned: mosaic.stack.pinned,
        ids: mosaic.scenes.map((s) => s.id) }),
    });
    return { controller, draws };
  }
  const BOX = [-120.6, 38.7, -119.7, 39.4];

  test("rerank() is reported once, by the controller that asked, and never sticks", async () => {
    const catalog = new LazyStacCatalog({ fetchImpl: () => { throw new Error("no network"); } });
    let catalogReranks = 0;
    const realRerank = catalog.rerank.bind(catalog);
    catalog.rerank = () => { catalogReranks++; realRerank(); };
    catalog.addItems([makeItem("old", BOX, 9)]);
    const a = viewer(catalog), b = viewer(catalog);
    await a.controller.refresh();
    await b.controller.refresh();
    catalog.addItems([makeItem("better", BOX, 1)]);
    await a.controller.refresh();
    await b.controller.refresh();
    assert.deepEqual(a.draws.at(-1), { phase: "final", reason: "pan", pinned: 1, ids: ["better", "old"] });
    // The legacy catalog-wide stack, used by a direct build elsewhere on the page.
    const wide = { filter: { dedupeByGridCode: false }, sticky: true };
    catalog.buildVisibleMosaic(VIEW_A, wide);

    await a.controller.rerank();
    assert.deepEqual(a.draws.at(-1), { phase: "final", reason: "rerank", pinned: 0, ids: ["old", "better"] });
    assert.equal(catalogReranks, 0, "the controller does not reach into the catalog-wide stack");
    assert.equal(a.controller._rerankPending, false, "settled with the final render");

    // Not sticky: A's next refresh is an ordinary pan again...
    await a.controller.refresh();
    assert.deepEqual(a.draws.at(-1), { phase: "final", reason: "pan", pinned: 2, ids: ["old", "better"] });
    // ...B never saw the re-rank and keeps its own pins...
    await b.controller.refresh();
    assert.deepEqual(b.draws.at(-1), { phase: "final", reason: "pan", pinned: 2, ids: ["better", "old"] });
    // ...and neither did the catalog-wide stack.
    assert.equal(catalog.buildVisibleMosaic(VIEW_A, wide).stack.reason, "pan");
    // preview()/build() outside a pending re-rank are not labelled as one.
    assert.equal(a.controller.preview().stack.reason, "pan");
  });

  test("a re-rank pending across a superseded search stays owned by the controller until a final render", async () => {
    const net = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, padFraction: 0.3 });
    catalog.addItems([makeItem("old", BOX, 9)]);
    const built = [];
    const real = catalog.buildVisibleMosaic.bind(catalog);
    catalog.buildVisibleMosaic = (bounds, opts) => { built.push({ sticky: opts.sticky, rerank: opts.rerank === true }); return real(bounds, opts); };
    const draws = [];
    const controller = new StacViewportController({
      catalog,
      getBounds: () => VIEW_A,
      getFilter: () => ({ maxCloudCover: 60, maxScenes: 8, requiredAssets: ["red", "nir"] }),
      sticky: true,
      render: (mosaic, info) => draws.push({ phase: info.phase, reason: mosaic.stack.reason }),
    });
    const first = controller.rerank(); // uncovered: starts a search
    const second = controller.refresh(); // a pan supersedes it mid-flight
    await flush();
    assert.equal(controller._rerankPending, true);
    for (const call of net.calls) call.respond([ITEM_A]);
    await Promise.all([first, second]);
    assert.ok(built.length >= 3);
    assert.ok(built.every((o) => o.sticky === false && o.rerank), JSON.stringify(built));
    assert.equal(draws.at(-1).phase, "final");
    assert.equal(draws.at(-1).reason, "rerank");
    assert.equal(controller._rerankPending, false);
    await controller.refresh();
    assert.deepEqual(built.at(-1), { sticky: true, rerank: false });
    assert.equal(draws.at(-1).reason, "pan");
  });

  test("a drifted rerank search that only renders a preview keeps _rerankPending until a final build", async () => {
    const net = deferredFetch();
    const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, padFraction: 0.3 });
    let bounds = VIEW_A;
    const draws = [];
    const controller = new StacViewportController({
      catalog,
      getBounds: () => bounds,
      getFilter: () => ({ maxCloudCover: 60, maxScenes: 8, requiredAssets: ["red", "nir"] }),
      sticky: true,
      render: (mosaic, info) => draws.push({ phase: info.phase, reason: mosaic.stack.reason }),
    });

    const p1 = controller.rerank();
    await flush();
    // Viewport drifts to an uncovered area before the STAC search resolves.
    bounds = VIEW_B;
    net.calls[0].respond([ITEM_A]);
    const r1 = await p1;
    assert.equal(r1.drifted, true);
    assert.equal(draws.at(-1).phase, "preview");
    assert.equal(controller._rerankPending, true, "preview-only drift must not consume _rerankPending");

    // Follow-up refresh on the new viewport produces the final build and consumes _rerankPending.
    const p2 = controller.refresh();
    await flush();
    net.calls[1].respond([ITEM_B]);
    await p2;
    assert.equal(draws.at(-1).phase, "final");
    assert.equal(draws.at(-1).reason, "rerank");
    assert.equal(controller._rerankPending, false);
  });

  test("pipelines page-1 preview render while gap-fill follow-up STAC request is still in flight", async () => {
    const net = deferredFetch();
    // limit: 1 forces page 1 to be truncated and trigger a gap-fill follow-up for the eastern half.
    const catalog = new LazyStacCatalog({ fetchImpl: net.fetchImpl, limit: 1, padFraction: 0 });
    const westHalf = makeItem("W", [-120.6, 38.7, -120.1, 39.4], 5);
    const eastHalf = makeItem("E", [-120.1, 38.7, -119.6, 39.4], 5);
    const draws = [];
    const controller = new StacViewportController({
      catalog,
      getBounds: () => VIEW_A,
      getFilter: () => ({ maxCloudCover: 50, maxScenes: 8, requiredAssets: ["red", "nir"], fillViewport: true }),
      render: (mosaic, info) => draws.push({
        phase: info.phase,
        searched: info.searched,
        ids: mosaic.scenes.map((s) => s.id),
      }),
    });

    const pending = controller.refresh();
    await flush();
    assert.equal(net.calls.length, 1, "page 1 STAC request started");
    assert.equal(draws.length, 0, "no empty preview before page 1 arrives");

    // Page 1 arrives -> triggers gap-fill page 2 AND immediately emits a page-1 preview render!
    net.calls[0].respond([westHalf]);
    await flush();
    assert.equal(net.calls.length, 2, "gap-fill follow-up STAC request started");
    assert.equal(draws.length, 1, "page-1 preview must render before page 2 settles");
    assert.deepEqual(draws[0], { phase: "preview", searched: false, ids: ["W"] });
    assert.equal(catalog.isCovered(VIEW_A, controller.stacQuery()), false, "region must not be marked covered yet");

    // Page 2 arrives -> emits final render with both scenes.
    net.calls[1].respond([eastHalf]);
    await pending;
    assert.equal(draws.length, 2);
    assert.equal(draws[1].phase, "final");
    assert.equal(draws[1].searched, true);
    assert.deepEqual(draws[1].ids.slice().sort(), ["E", "W"]);
  });
});

test("fill mode revisits a searched eastern half excluded by band scaling", async () => {
  const west = [-120.6, 38.7, -120.1, 39.4], east = [-120.1, 38.7, -119.6, 39.4];
  const odd = makeItem("odd", east);
  odd.assets.red["raster:bands"][0].scale = 0.05;
  const requests = [];
  const catalog = new LazyStacCatalog({
    limit: 3, maxGapRequests: 1,
    fetchImpl: async (_, init) => {
      const req = JSON.parse(init.body);
      requests.push(req);
      const features = req.bbox ? [makeItem("W1", west), makeItem("W2", west), odd]
        : requests.length === 2 ? [makeItem("strip", [-120.1, 38.7, -120.08, 39.4])] : [makeItem("E", east)];
      // The first follow-up makes progress but leaves a truncated eastern gap.
      return { ok: true, json: async () => ({ features, numberMatched: requests.length === 2 ? 2 : undefined }) };
    },
  });
  const { controller, state } = harness({ catalog });
  state.filter.fillViewport = true;
  await controller.refresh();
  assert.equal(requests.length, 2);
  assert.equal(catalog.isCovered(VIEW_A, controller.stacQuery()), false);
  assert.ok(controller.build().footprintCoverage < 0.6);
  assert.equal((await controller.refresh()).fetched, true);
  assert.equal(requests.length, 3);
  for (const req of requests.slice(1)) assert.ok(req.intersects.coordinates.every(([lon]) => lon > -120.1));
  assert.equal(controller.build().footprintCoverage, 1);
  assert.equal((await controller.refresh()).fetched, false);
  assert.equal(requests.length, 3);
});

test("fill mode checks a short western page using the active asset band", async () => {
  const h = harness();
  h.state.filter.fillViewport = true;
  h.state.filter.requiredAssets = ["red"];
  h.controller.getAssets = () => [{ asset: "red", band: 1 }];
  const west = makeItem("W", [-120.6, 38.7, -120.1, 39.4]);
  const east = makeItem("E", [-120.1, 38.7, -119.6, 39.4]);
  for (const item of [west, east]) {
    delete item.assets.nir;
    item.assets.red["raster:bands"].push({ scale: 0.01, offset: 0 });
  }
  const pending = h.controller.refresh();
  await flush();
  h.calls[0].respond([west]);
  await flush();
  assert.equal(h.calls.length, 2);
  assert.ok(h.calls[1].body.intersects.coordinates.every(([lon]) => lon > -120.1));
  h.calls[1].respond([east]);
  await pending;
  assert.equal(h.controller.build().footprintCoverage, 1);
  assert.equal(h.catalog.isCovered(VIEW_A, h.controller.stacQuery()), true);
});

describe("filter.dateRange is searched, not only applied to the cache", () => {
  /** A STAC API over `count` monthly scenes, newest first, honouring datetime and limit. */
  function archive() {
    const months = (from, count, cloud) => Array.from({ length: count }, (_, i) => {
      const item = makeItem(`${from}-${i}`, ITEM_A.bbox, cloud);
      item.properties.datetime = new Date(Date.UTC(from, i, 15, 18)).toISOString();
      return item;
    });
    const all = [...months(2021, 12, 5), ...months(2024, 36, 5)].reverse();
    const bodies = [];
    const fetchImpl = async (_url, init) => {
      const body = JSON.parse(init.body);
      bodies.push(body);
      const [from, to] = (body.datetime ?? "../..").split("/").map((s, i) => (s === ".." ? [-Infinity, Infinity][i] : Date.parse(s)));
      const hits = all.filter((f) => { const t = Date.parse(f.properties.datetime); return t >= from && t <= to; });
      return { ok: true, status: 200, statusText: "OK",
        json: async () => ({ features: hits.slice(0, body.limit), numberMatched: hits.length }) };
    };
    return { bodies, fetchImpl };
  }
  const setup = (dateRange, options = {}) => {
    const api = archive();
    const h = harness({ catalog: new LazyStacCatalog({ fetchImpl: api.fetchImpl, limit: 10, maxGapRequests: 0, ...options }) });
    h.state.filter = { maxCloudCover: 25, dedupeByGridCode: false, dateRange };
    return { ...h, bodies: api.bodies };
  };

  for (const fillViewport of [false, true]) {
    test(`a range older than the first page is found and covered (fillViewport: ${fillViewport})`, async () => {
      const h = setup({ start: "2021-06-01T00:00:00Z", end: "2021-08-01T00:00:00Z" });
      h.state.filter.fillViewport = fillViewport;
      await h.controller.refresh();
      assert.equal(h.bodies[0].datetime, "2021-06-01T00:00:00.000Z/2021-08-01T00:00:00.000Z");
      assert.deepEqual(h.renders.at(-1).ids.sort(), ["2021-5", "2021-6"]);
      assert.equal(h.renders.at(-1).phase, "final");
      const posts = h.bodies.length;
      await h.controller.refresh();
      assert.equal(h.bodies.length, posts, "the same range is covered");
      h.state.filter.dateRange = { start: "2021-01-01T00:00:00Z", end: "2021-03-01T00:00:00Z" };
      assert.equal(h.catalog.isCovered(VIEW_A, h.controller.stacQuery()), false, "another range is not");
      await h.controller.refresh();
      assert.deepEqual(h.renders.at(-1).ids.sort(), ["2021-0", "2021-1"]);
    });
  }

  test("open, unparseable, inverted and out-of-calendar ends give a valid RFC 3339 interval or none", () => {
    const h = setup();
    const sent = (dateRange) => { h.state.filter.dateRange = dateRange; return h.controller.stacQuery().datetime; };
    assert.equal(sent({ start: "2021-06-01" }), "2021-06-01T00:00:00.000Z/..");
    assert.equal(sent({ end: new Date("2021-06-01T00:00:00Z") }), "../2021-06-01T00:00:00.000Z");
    assert.equal(sent({ start: "2021-06-01T02:00:00+02:00", end: "2021-06-30" }), "2021-06-01T00:00:00.000Z/2021-07-01T00:00:00.000Z");
    assert.equal(sent({ start: "2021-06-01T10:00:00Z", end: "2021-06-01T10:20:30Z" }), "2021-06-01T10:00:00.000Z/2021-06-01T10:21:00.000Z");
    assert.equal(sent({ start: "soon", end: "2021-06-01T00:00:00Z" }), "../2021-06-01T00:00:00.000Z");
    assert.equal(sent({ start: new Date(-8.64e15), end: "2021-06-01T00:00:00Z" }), "../2021-06-01T00:00:00.000Z");
    for (const none of [undefined, {}, { start: "soon" }, { start: new Date(-8.64e15), end: new Date(8.64e15) },
      { start: "2021-06-02", end: "2021-06-01" }]) {
      assert.equal("datetime" in (sent(none), h.controller.stacQuery()), false);
    }
  });

  test("the range narrows the catalog's own datetime and never widens it", async () => {
    const h = setup({ start: "2021-10-01T00:00:00Z" }, { datetime: "2021-01-01T00:00:00Z/2021-12-31T00:00:00Z" });
    assert.equal(h.controller.stacQuery().datetime, "2021-10-01T00:00:00.000Z/2021-12-31T00:00:00.000Z");
    await h.controller.refresh();
    assert.deepEqual(h.renders.at(-1).ids.sort(), ["2021-10", "2021-11", "2021-9"]);
    for (const dateRange of [{ start: "2020-01-01" }, { start: "2024-01-01" }]) { // wider, disjoint
      h.state.filter.dateRange = dateRange;
      assert.equal(h.controller.stacQuery().datetime, undefined, "the catalog's datetime applies as given");
    }
    await h.controller.refresh();
    assert.equal(h.bodies.at(-1).datetime, "2021-01-01T00:00:00Z/2021-12-31T00:00:00Z");
    assert.deepEqual(h.renders.at(-1).ids, []);
  });

  test("a complete search or seed answers a narrower range without a request, and no wider one", async () => {
    const h = setup(undefined, { limit: 100 });
    await h.controller.refresh();
    assert.equal(h.bodies.length, 1);
    h.state.filter.dateRange = { start: "2021-06-01T00:00:00Z", end: "2021-08-01T00:00:00Z" };
    await h.controller.refresh();
    assert.equal(h.bodies.length, 1, "the undated search returned every scene");
    assert.equal(h.infos.at(-1).phase, "final");
    assert.deepEqual(h.renders.at(-1).ids.sort(), ["2021-5", "2021-6"]);

    const { catalog } = harness();
    const year = "2024-01-01T00:00:00Z/2025-01-01T00:00:00Z";
    const covered = (datetime) => catalog.isCovered(VIEW_A, { maxCloudCover: 25, datetime });
    catalog.addItems([], VIEW_A, { maxCloudCover: 25, datetime: year });
    for (const inside of [year, "2024-01-01T00:00:00Z", "2024-03-01T00:00:00Z/2024-04-01T00:00:00Z"]) {
      assert.equal(covered(inside), true, inside);
    }
    for (const outside of [undefined, "../2024-04-01T00:00:00Z", "2024-03-01T00:00:00Z/..", "2024-12-01T00:00:00Z/2025-02-01T00:00:00Z", "soon"]) {
      assert.equal(covered(outside), false, outside);
    }
  });

  /** A newest-first STAC API over full-view scenes at `times` (or `[time, bbox]`), one per page. */
  function onePerPage(times, dateRange, options = {}) {
    const all = times.map((entry) => {
      const [datetime, bbox = ITEM_A.bbox] = [entry].flat();
      const item = makeItem(datetime.slice(8, 16), bbox);
      item.properties.datetime = datetime;
      return item;
    });
    const bodies = [];
    const fetchImpl = async (_url, init) => {
      const body = JSON.parse(init.body);
      bodies.push(body);
      const [from, to] = (body.datetime ?? "../..").split("/").map((s, i) => (s === ".." ? [-Infinity, Infinity][i] : Date.parse(s)));
      const hits = all.filter((f) => { const t = Date.parse(f.properties.datetime); return t >= from && t <= to; });
      return { ok: true, status: 200, statusText: "OK",
        json: async () => ({ features: hits.slice(0, 1), numberMatched: hits.length }) };
    };
    const h = harness({ catalog: new LazyStacCatalog({ fetchImpl, limit: 1, maxGapRequests: 3, ...options }) });
    h.state.filter = { maxCloudCover: 25, dedupeByGridCode: false, fillViewport: true, dateRange };
    return { ...h, bodies, covered: () => h.catalog.isCovered(VIEW_A, h.controller.stacQuery()) };
  }

  for (const options of [{}, { maxGapRequests: 1 }, { maxGapRequests: 0 }, { datetime: "2026-09-01T00:00:00Z/2026-10-01T00:00:00Z" }]) {
    test(`a scene just outside the exact range cannot stand in for one inside it: ${JSON.stringify(options)}`, async () => {
      const h = onePerPage(["2026-10-01T00:00:00Z", "2026-09-30T22:30:00Z"], { start: "2026-09-01", end: "2026-09-30" }, options);
      await h.controller.refresh();
      assert.deepEqual(h.renders.at(-1), { phase: "final", seq: 1, ids: ["30T22:30"] });
      assert.equal(h.bodies.length, 2, "the widened search, then the exact one");
      assert.equal(h.covered(), options.maxGapRequests !== 0, "without follow-ups a truncated page is never coverage");
    });
  }

  test("a page searched again with exact bounds counts once against maxItems", async () => {
    const [w, s, e, n] = ITEM_A.bbox;
    const scene = (id, datetime, bbox) => ({ ...makeItem(id, bbox), properties: { datetime, "eo:cloud_cover": 5 } });
    const scenes = [scene("late", "2026-10-01T00:00:00Z", [w, s, -120.1, n]),
      ...Array.from({ length: 20 }, (_, i) => scene(`w${i}`, `2026-09-20T10:${59 - i}:00Z`, [w, s, -120.1, n]))];
    const pages = [scenes.slice(0, 20), scenes.slice(1), [scene("east", "2026-09-05T00:00:00Z", [-120.1, s, e, n])]];
    const catalog = new LazyStacCatalog({ limit: 20, maxItems: 40, maxGapRequests: 1,
      fetchImpl: async () => ({ ok: true, json: async () => ({ features: structuredClone(pages.shift()), numberMatched: 30 }) }) });
    const { controller, state } = harness({ catalog });
    state.filter = { maxCloudCover: 25, fillViewport: true, dateRange: { start: "2026-09-01", end: "2026-09-30" } };
    await controller.refresh();
    assert.equal(pages.length, 0, "the eastern hole still gets its follow-up");
    assert.equal(controller.build().footprintCoverage, 1);
  });

  test("coverage found for one exact range answers another in the same hour only where it holds", async () => {
    const [w, s, , n] = ITEM_A.bbox;
    const h = onePerPage(["2026-09-10T10:55:00Z", "2026-09-10T10:40:00Z", ["2026-09-10T10:10:00Z", [w, s, -120.1, n]]],
      { start: "2026-09-01", end: "2026-09-10T10:20:00Z" });
    const shown = async (end) => {
      h.state.filter.dateRange = { start: "2026-09-01", end };
      await h.controller.refresh();
      assert.equal(h.covered(), true, end);
      return h.renders.at(-1).ids.sort();
    };
    assert.deepEqual(await shown("2026-09-10T10:20:00Z"), ["10T10:10"]);
    const posts = h.bodies.length;
    assert.deepEqual(await shown("2026-09-10T10:20:00Z"), ["10T10:10"]);
    assert.equal(h.bodies.length, posts, "the same range is covered");
    h.state.filter.dateRange = { start: "2026-09-01", end: "2026-09-10T10:50:00Z" };
    assert.equal(h.covered(), false, "10:40 was never looked for");
    assert.ok((await shown("2026-09-10T10:50:00Z")).includes("10T10:40"));
    h.state.filter.dateRange = { start: "2026-09-01", end: "2026-09-10T10:20:00Z" };
    assert.equal(h.covered(), false, "10:40 filled the view and is now outside");
    assert.deepEqual(await shown("2026-09-10T10:20:00Z"), ["10T10:10"]);
  });

  test("joining a search made for another exact range still finds this one's scenes", async () => {
    const h = onePerPage(["2026-09-10T10:55:00Z", "2026-09-10T10:40:00Z", "2026-09-10T10:10:00Z"]);
    const query = (end) => ({ datetime: "2026-09-01T00:00:00Z/2026-09-10T11:00:00Z", dateRange: { end } });
    const [late, early] = [query("2026-09-10T11:00:00Z"), query("2026-09-10T10:20:00Z")];
    const [, joined] = await Promise.all([late, early].map((q) => h.catalog.ensureCoverage(VIEW_A, q)));
    assert.equal(joined.shared, true);
    assert.deepEqual(h.catalog.visibleItems(VIEW_A, early).map((i) => i.id), ["10T10:10"]);
    assert.equal(h.catalog.isCovered(VIEW_A, early), true);
  });

  test("a truncated page of a range that follows the clock is searched once", async () => {
    for (const maxGapRequests of [3, 0]) {
      const h = onePerPage(["2026-12-15T10:00:00Z", "2026-12-10T10:00:00Z"], undefined, { maxGapRequests });
      let now = Date.parse("2026-12-20T10:15:00.123Z");
      h.controller.getFilter = () => ({ ...h.state.filter, fillViewport: maxGapRequests > 0,
        dateRange: { start: new Date((now += 1234) - 30 * 86400000), end: new Date(now) } });
      await h.controller.refresh();
      assert.deepEqual(h.renders.at(-1), { phase: "final", seq: 1, ids: ["15T10:00"] });
      assert.equal(h.bodies.length, 1);
      assert.equal(h.covered(), maxGapRequests > 0);
    }
  });

  test("a follow-up keeps the start of the catalog datetime below the millisecond", async () => {
    const start = "2026-09-01T00:00:00.0009Z";
    const [w, s, , n] = ITEM_A.bbox;
    const h = onePerPage([["2026-09-10T00:00:00Z", [w, s, -120.1, n]], "2026-09-05T00:00:00Z"], undefined, { datetime: `${start}/..` });
    await h.controller.refresh();
    assert.deepEqual(h.bodies.map((b) => b.datetime).slice(0, 2), [`${start}/..`, `${start}/2026-09-10T00:00:00.000Z`]);
  });

  /** Whole nanoseconds, to compare as an API with more precision than `Date.parse` does. */
  const nanos = (t) => BigInt(Date.parse(t.replace(/\.\d+/, ""))) * 1000000n + BigInt((/\.(\d+)/.exec(t)?.[1] ?? "").padEnd(9, "0"));

  for (const [west, east] of [[".0009Z", ".0005Z"], [".0000009Z", ".0000005Z"]]) {
    test(`a second scene within the first page's last millisecond is still found (${west}, ${east})`, async () => {
      const [w, s, e, n] = ITEM_A.bbox;
      const second = "2026-09-10T10:00:00";
      const all = [["west", west, [w, s, -120.1, n]], ["east", east, [-120.1, s, e, n]]].map(([id, time, bbox]) => {
        const item = makeItem(id, bbox);
        item.properties.datetime = second + time;
        return item;
      });
      const h = harness({ catalog: new LazyStacCatalog({ limit: 1, maxGapRequests: 3, fetchImpl: async (_url, init) => {
        const { datetime, intersects } = JSON.parse(init.body);
        const [from, to] = datetime.split("/").map(nanos);
        const hits = all.filter(({ bbox: b, properties: { datetime: t } }) => nanos(t) >= from && nanos(t) <= to &&
          (!intersects || intersects.coordinates.some(([x]) => x >= b[0] && x <= b[2])));
        return { ok: true, json: async () => ({ features: hits.slice(0, 1), numberMatched: hits.length }) };
      } }) });
      h.state.filter = { maxCloudCover: 25, fillViewport: true, dateRange: { start: "2026-09-01", end: "2026-09-30" } };
      await h.controller.refresh();
      assert.deepEqual(h.renders.at(-1).ids.sort(), ["east", "west"]);
      assert.equal(h.controller.build().footprintCoverage, 1);
      assert.equal(h.catalog.isCovered(VIEW_A, h.controller.stacQuery()), true);
    });
  }

  test("a range below the millisecond is searched outwards and compared exactly", async () => {
    const h = onePerPage([]);
    const at = "2026-09-10T10:00:00";
    const sent = (dateRange) => { h.state.filter.dateRange = dateRange; return h.controller.stacQuery().datetime; };
    assert.equal(sent({ start: `${at}.0009Z`, end: `${at}.0009Z` }), `${at}.000Z/2026-09-10T10:01:00.000Z`);
    const items = ["0001", "0009"].map((f) => { const i = makeItem(f, ITEM_A.bbox); i.properties.datetime = `${at}.${f}Z`; return i; });
    h.catalog.addItems(items);
    const shown = (query) => h.catalog.visibleItems(VIEW_A, query).map((i) => i.id);
    assert.deepEqual(shown({ dateRange: { end: `${at}.0001Z` } }), ["0001"]);
    assert.deepEqual(shown({ datetime: `${at}.0002Z/..` }), ["0009"]);
  });

  test("a truncated page is searched again up to the range's exact microsecond", async () => {
    const at = "2026-09-10T10:00:00";
    const h = onePerPage([]);
    const bodies = [];
    h.catalog.backend.search = async ({ datetime }) => {
      bodies.push(datetime);
      const [from, to] = datetime.split("/").map((t) => (t === ".." ? 0n : nanos(t)));
      const hits = [`${at}.0009Z`, `${at}.0004Z`].filter((t) => nanos(t) >= from && nanos(t) <= to);
      return { features: hits.slice(0, 1).map((t) => { const i = makeItem(t.slice(-5, -1), ITEM_A.bbox); i.properties.datetime = t; return i; }), numberMatched: hits.length };
    };
    h.state.filter.dateRange = { end: `${at}.0005Z` };
    await h.controller.refresh();
    assert.deepEqual(h.renders.at(-1), { phase: "final", seq: 1, ids: ["0004"] });
    assert.deepEqual(bodies, ["../2026-09-10T11:00:00.000Z", `../${at}.000500Z`]);
  });

  test("ends that differ below the millisecond are never taken for equal", () => {
    const covers = (outer, inner) => {
      const { catalog } = harness();
      catalog.addItems([], VIEW_A, { datetime: outer });
      return catalog.isCovered(VIEW_A, { datetime: inner });
    };
    const day = "2026-09-01T00:00:00";
    assert.equal(covers(`${day}.0001Z`, `${day}.0009Z`), false);
    assert.equal(covers(`${day}.0005Z/..`, `${day}.0001Z/..`), false);
    assert.equal(covers(`../${day}.0001Z`, `../${day}.0005Z`), false);
    assert.equal(covers(`../${day}Z`, `../${day}.0005Z`), false);
    assert.equal(covers(`${day}Z/..`, `${day}.0005Z/..`), true);
    assert.equal(covers(`../${day}.0005Z`, `../${day}Z`), true);
    assert.equal(covers(`${day}.0005Z/..`, `${day}.0005Z/2026-09-02T00:00:00Z`), true);
    // Narrowing a catalog's own datetime keeps the ends it does not move.
    const h = harness({ catalog: new LazyStacCatalog({ datetime: `${day}.0005Z/2026-10-01T00:00:00.0009Z` }) });
    const sent = (dateRange) => { h.state.filter.dateRange = dateRange; return h.controller.stacQuery().datetime; };
    assert.equal(sent({ end: "2026-09-10T00:00:00Z" }), `${day}.0005Z/2026-09-10T00:00:00.000Z`);
    assert.equal(sent({ start: "2026-09-10T00:00:00Z" }), "2026-09-10T00:00:00.000Z/2026-10-01T00:00:00.0009Z");
  });

  for (const maxGapRequests of [3, 0]) {
    test(`an exact range edited during its search is judged by the scenes found (maxGapRequests: ${maxGapRequests})`, async () => {
      const edit = async (times, end, edited) => {
        const [w, s, , n] = ITEM_A.bbox; // 10:10 covers only the west
        const h = onePerPage(times.map((t) => [`2026-09-10T${t}:00Z`, ...(t === "10:10" ? [[w, s, -120.1, n]] : [])]), { start: "2026-09-01", end: `2026-09-10T${end}:00Z` }, { maxGapRequests });
        const pending = h.controller.refresh();
        h.state.filter.dateRange = { start: "2026-09-01", end: `2026-09-10T${edited}:00Z` };
        const { drifted } = await pending;
        return { h, drifted, last: h.renders.at(-1) };
      };
      // Narrowed past the scene found, then widened past the end the search had been cut back to.
      for (const [end, edited, found] of [["10:50", "10:20", "10:10"], ["10:20", "10:50", "10:40"]]) {
        const { h, drifted, last } = await edit(["10:55", "10:40", "10:10"], end, edited);
        assert.deepEqual([drifted, last?.phase ?? "preview", h.discovery.at(-1).covered], [true, "preview", false], edited);
        assert.equal(h.controller.fetching, 0, "an edit is reported, not searched again by itself");
        await h.controller.refresh();
        assert.equal(h.renders.at(-1).phase, "final");
        assert.ok(h.renders.at(-1).ids.includes(`10T${found}`));
      }
      const { drifted, last } = await edit(["10:40", "10:10"], "10:50", "10:45");
      assert.deepEqual([drifted, last], [undefined, { phase: "final", seq: 1, ids: ["10T10:40"] }], "the answer still holds");
    });
  }

  for (const maxGapRequests of [3, 0]) for (const kind of ["string", "Date", "accessor"]) {
    test(`an exact range edited in place during its search is judged the same (maxGapRequests: ${maxGapRequests}, ${kind})`, async () => {
      const at = (time) => `2026-09-10T${time}:00Z`;
      for (const [end, edited] of [["10:50", "10:20"], ["10:20", "10:50"]]) {
        const [w, s, , n] = ITEM_A.bbox;
        const h = onePerPage([at("10:55"), at("10:40"), [at("10:10"), [w, s, -120.1, n]]],
          { start: "2026-09-01", end: kind === "Date" ? new Date(at(end)) : at(end) }, { maxGapRequests });
        if (kind === "accessor") { // as in a class instance, which has no `end` of its own
          let time = at(end);
          h.state.filter.dateRange = Object.create({ start: "2026-09-01", get end() { return time; }, set end(t) { time = t; } });
        }
        const pending = h.controller.refresh();
        const { dateRange } = h.state.filter;
        if (kind === "Date") dateRange.end.setTime(Date.parse(at(edited)));
        else dateRange.end = at(edited);
        assert.equal((await pending).drifted, true, edited);
        assert.equal(h.renders.at(-1)?.phase ?? "preview", "preview");
        assert.equal(h.discovery.at(-1).covered, false);
      }
    });
  }

  test("a failed follow-up holds back no search for another exact range", async () => {
    const [w, s, , n] = ITEM_A.bbox;
    const h = onePerPage([["2026-09-10T10:40:00Z", [w, s, -120.1, n]], "2026-09-10T10:10:00Z"], { end: "2026-09-10T10:50:00Z" });
    const { backend } = h.catalog;
    const search = backend.search;
    backend.search = (req, opts) => (req.intersects ? Promise.reject(new Error("offline")) : search.call(backend, req, opts));
    assert.equal((await h.controller.refresh()).partial, true);
    assert.equal(h.covered(), true, "held back for its own range");
    backend.search = search;
    h.state.filter.dateRange = { end: "2026-09-10T10:20:00Z" };
    assert.equal(h.covered(), false);
    await h.controller.refresh();
    assert.deepEqual(h.renders.at(-1).ids, ["10T10:10"]);
  });

  test("a failed follow-up beside a cached page holds back no search for another exact range", async () => {
    const h = onePerPage(["2026-09-10T10:40:00Z", "2026-09-10T10:33:00Z"], { end: "2026-09-10T10:50:00Z" });
    await h.controller.refresh();
    const { backend } = h.catalog;
    const search = backend.search;
    backend.search = () => Promise.reject(new Error("offline"));
    h.state.filter.dateRange = { end: "2026-09-10T10:30:00Z" };
    assert.equal((await h.controller.refresh()).partial, true);
    assert.equal(h.covered(), true, "held back for its own range");
    backend.search = search;
    h.state.filter.dateRange = { end: "2026-09-10T10:35:00Z" };
    assert.equal(h.covered(), false);
    await h.controller.refresh();
    assert.deepEqual(h.renders.at(-1).ids, ["10T10:33"]);
  });

  test("a range that follows the clock settles, and stays covered within the hour", async () => {
    const h = setup();
    let now = Date.parse("2026-12-20T10:15:00.123Z");
    h.controller.getFilter = () => ({ maxCloudCover: 25, dedupeByGridCode: false,
      dateRange: { start: new Date((now += 1234) - 90 * 86400000), end: new Date(now) } });
    await h.controller.refresh();
    assert.equal(h.bodies[0].datetime, "2026-09-21T10:00:00.000Z/2026-12-20T11:00:00.000Z");
    assert.deepEqual(h.infos.at(-1).phase, "final");
    assert.deepEqual(h.renders.at(-1).ids.sort(), ["2024-33", "2024-34", "2024-35"]);
    await h.controller.refresh();
    assert.equal(h.bodies.length, 1);
  });
});
