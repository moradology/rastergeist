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
