import test from "node:test";
import { sceneLimit } from "../stac/admission.js";
import { wideFixture } from "./stac_wide_fixture.mjs";
import assert from "node:assert/strict";

import {
  LazyStacCatalog,
  MAX_MOSAIC_SCENES as STAC_MAX_MOSAIC_SCENES,
  MAX_SCENE_INPUTS,
  bboxTo3857,
  buildRastergeistMosaic,
  epsg3857ToLonLat,
  filterAndOrderStacItems,
  lonLatTo3857,
  searchStac,
  selectVisibleItems,
} from "../stac/mosaic.js";
import { compileFormula } from "../host/expr.js";
import { MAX_MOSAIC_SCENES, MAX_SOURCES, RastergeistClient, normalizeMosaic } from "../rastergeist.js";

function makeItem({
  id,
  cloud = 5,
  datetime = "2026-10-15T18:50:00Z",
  gridCode = "MGRS-10SGH",
  epsg = 32610,
  bbox = [-120.7, 38.5, -119.9, 39.4],
  redHref = `https://sentinel-cogs.s3.us-west-2.amazonaws.com/${id}/B04.tif`,
  nirHref = `https://sentinel-cogs.s3.us-west-2.amazonaws.com/${id}/B08.tif`,
  redType = "image/tiff; application=geotiff; profile=cloud-optimized",
  nirType = "image/tiff; application=geotiff; profile=cloud-optimized",
  includeNir = true,
  includeCloud = true,
}) {
  const properties = {
    datetime,
    "grid:code": gridCode,
    "proj:epsg": epsg,
  };
  if (includeCloud) properties["eo:cloud_cover"] = cloud;

  const assets = {};
  if (redHref) {
    assets.red = {
      href: redHref,
      type: redType,
      "raster:bands": [{ scale: 0.0001, offset: -0.1, nodata: 0, data_type: "uint16" }],
    };
  }
  if (includeNir && nirHref) {
    assets.nir = {
      href: nirHref,
      type: nirType,
      "raster:bands": [{ scale: 0.0001, offset: -0.1, nodata: 0, data_type: "uint16" }],
    };
  }
  return { id, type: "Feature", bbox, properties, assets };
}

test("filters by maxCloudCover and rejects items missing cloud metadata", () => {
  const items = [
    makeItem({ id: "clear", cloud: 2.5, gridCode: "MGRS-10SGH" }),
    makeItem({ id: "edge", cloud: 20.0, gridCode: "MGRS-10SGJ" }),
    makeItem({ id: "cloudy", cloud: 20.1, gridCode: "MGRS-11SKC" }),
    makeItem({ id: "unknown", includeCloud: false, gridCode: "MGRS-11SKD" }),
  ];

  const out = filterAndOrderStacItems(items, {
    maxCloudCover: 20,
    requiredAssets: ["red", "nir"],
  });

  assert.deepEqual(
    out.map((i) => i.id),
    ["edge", "clear"], // painter's order: worst -> best (clear on top)
  );
});

test("a date-only dateRange end includes that whole UTC day; a full timestamp stays exact", () => {
  const items = ["2026-08-31T23:59:59Z", "2026-09-01T00:00:00Z", "2026-09-30T23:59:59.999Z", "2026-10-01T00:00:00Z"]
    .map((datetime, i) => makeItem({ id: `i${i}`, datetime, gridCode: `G${i}` }));
  const ids = (dateRange) => filterAndOrderStacItems(items, { dateRange }).map((i) => i.id).sort();
  assert.deepEqual(ids({ start: "2026-09-01", end: "2026-09-30" }), ["i1", "i2"]);
  assert.deepEqual(ids({ end: "2026-09-30" }), ["i0", "i1", "i2"]);
  assert.deepEqual(ids({ start: "2026-09-01", end: "2026-09-30T00:00:00Z" }), ["i1"]);
  assert.deepEqual(ids({ start: "2026-09-01", end: new Date("2026-09-30") }), ["i1"]);
});

test("dateRange compares scene times to the microsecond", () => {
  const items = ["10:00:00.0001Z", "10:00:00.0009Z", "23:59:59.9999995Z"]
    .map((time, i) => makeItem({ id: `i${i}`, datetime: `2026-09-10T${time}`, gridCode: `G${i}` }));
  const ids = (dateRange) => filterAndOrderStacItems(items, { dateRange }).map((i) => i.id).sort();
  assert.deepEqual(ids({ end: "2026-09-10T10:00:00.0001Z" }), ["i0"]);
  assert.deepEqual(ids({ start: "2026-09-10T12:00:00.000500+02:00", end: "2026-09-10T10:00:00.0009Z" }), ["i1"]);
  assert.deepEqual(ids({ start: "2026-09-10", end: "2026-09-10" }), ["i0", "i1", "i2"]);
});

test("filters by inclusive dateRange", () => {
  const items = [
    makeItem({ id: "too-old", datetime: "2026-08-31T23:59:59Z", gridCode: "G1" }),
    makeItem({ id: "in-1", datetime: "2026-09-01T00:00:00Z", cloud: 10, gridCode: "G2" }),
    makeItem({ id: "in-2", datetime: "2026-09-30T23:59:59Z", cloud: 4, gridCode: "G3" }),
    makeItem({ id: "too-new", datetime: "2026-10-01T00:00:01Z", gridCode: "G4" }),
  ];

  const out = filterAndOrderStacItems(items, {
    dateRange: { start: "2026-09-01T00:00:00Z", end: "2026-09-30T23:59:59Z" },
    requiredAssets: ["red", "nir"],
  });

  assert.deepEqual(
    out.map((i) => i.id),
    ["in-1", "in-2"],
  );
});

test("deduplicates by grid:code keeping highest-priority item per MGRS tile", () => {
  const items = [
    makeItem({ id: "10SGH-cloudy", gridCode: "MGRS-10SGH", cloud: 18, datetime: "2026-11-20T00:00:00Z" }),
    makeItem({ id: "10SGH-clear", gridCode: "MGRS-10SGH", cloud: 1.2, datetime: "2026-11-01T00:00:00Z" }),
    makeItem({ id: "11SKC-clear", gridCode: "MGRS-11SKC", cloud: 3.4, datetime: "2026-11-10T00:00:00Z", epsg: 32611 }),
    makeItem({ id: "11SKC-cloudy", gridCode: "MGRS-11SKC", cloud: 12.0, datetime: "2026-11-25T00:00:00Z", epsg: 32611 }),
  ];

  const dedupedCloud = filterAndOrderStacItems(items, {
    sortBy: "cloud",
    dedupeByGridCode: true,
  });
  assert.deepEqual(
    dedupedCloud.map((i) => i.id),
    ["11SKC-clear", "10SGH-clear"], // 10SGH-clear (1.2%) on top
  );

  const dedupedNewest = filterAndOrderStacItems(items, {
    sortBy: "newest",
    dedupeByGridCode: true,
  });
  assert.deepEqual(
    dedupedNewest.map((i) => i.id),
    ["10SGH-cloudy", "11SKC-cloudy"], // 11SKC-cloudy (Nov 25) on top
  );

  const notDeduped = filterAndOrderStacItems(items, {
    sortBy: "cloud",
    dedupeByGridCode: false,
    maxScenes: 3,
  });
  assert.equal(notDeduped.length, 3);
  assert.equal(notDeduped[2].id, "10SGH-clear");
});

test("rejects missing required assets, non-HTTPS URLs, and non-COG MIME types", () => {
  const items = [
    makeItem({ id: "ok", gridCode: "G1" }),
    makeItem({ id: "no-nir", includeNir: false, gridCode: "G2" }),
    makeItem({ id: "http-only", redHref: "http://example.com/B04.tif", gridCode: "G3" }),
    makeItem({ id: "jpeg-asset", redType: "image/jpeg", gridCode: "G4" }),
  ];

  const strict = filterAndOrderStacItems(items, {
    requiredAssets: ["red", "nir"],
    requireCogHttps: true,
  });
  assert.deepEqual(
    strict.map((i) => i.id),
    ["ok"],
  );
});

test("buildRastergeistMosaic extracts cross-UTM 32610 + 32611 payload and formulaEnv", () => {
  const tahoeWest = makeItem({
    id: "S2A_10SGH_20261105",
    epsg: 32610,
    gridCode: "MGRS-10SGH",
    cloud: 4.5,
    bbox: [-120.75, 38.7, -119.95, 39.5],
  });
  const tahoeEast = makeItem({
    id: "S2B_11SKC_20261108",
    epsg: 32611,
    gridCode: "MGRS-11SKC",
    cloud: 1.5,
    bbox: [-120.1, 38.7, -119.25, 39.5],
  });

  const mosaic = buildRastergeistMosaic([tahoeWest, tahoeEast], {
    assets: ["red", "nir"],
    filter: { maxCloudCover: 25, sortBy: "cloud", dedupeByGridCode: true },
  });

  assert.equal(mosaic.scenes.length, 2);
  assert.deepEqual(mosaic.epsgCodes, [32610, 32611]);
  // Painter's order: 4.5% cloud at index 0 (bottom), 1.5% cloud at index 1 (top)
  assert.equal(mosaic.scenes[0].id, "S2A_10SGH_20261105");
  assert.equal(mosaic.scenes[0].painterOrder, 0);
  assert.equal(mosaic.scenes[1].id, "S2B_11SKC_20261108");
  assert.equal(mosaic.scenes[1].painterOrder, 1);

  // Verify exact PR #19 nativeMosaic3857 scene contract
  for (const scene of mosaic.scenes) {
    assert.equal(scene.inputs.length, 2);
    assert.equal(scene.inputs[0].band, 0);
    assert.equal(scene.inputs[0].scale, 0.0001);
    assert.equal(scene.inputs[0].addOffset, -1000);
    assert.equal(scene.bounds3857?.length, 4);
    assert.ok(scene.bounds3857[0] < scene.bounds3857[2]);
    assert.ok(scene.bounds3857[1] < scene.bounds3857[3]);
  }

  // Verify union bounds and compileFormula compatibility
  assert.ok(mosaic.bounds3857 !== null);
  const irBytes = compileFormula("(nir - red) / (nir + red)", mosaic.formulaEnv);
  assert.ok(irBytes instanceof Uint8Array && irBytes.byteLength > 0);
});

test("searchStac posts request body and surfaces HTTP errors", async () => {
  let capturedUrl = "";
  let capturedBody = "";
  const mockFetch = async (url, init) => {
    capturedUrl = String(url);
    capturedBody = String(init.body);
    return {
      ok: true,
      status: 200,
      statusText: "OK",
      async json() {
        return { type: "FeatureCollection", features: [makeItem({ id: "fetched-1" })] };
      },
    };
  };

  const fc = await searchStac(
    "https://example.test/v1/search",
    { collections: ["sentinel-2-l2a"], bbox: [-120.5, 38.8, -119.5, 39.4], limit: 5 },
    mockFetch,
  );
  assert.equal(capturedUrl, "https://example.test/v1/search");
  assert.deepEqual(JSON.parse(capturedBody).collections, ["sentinel-2-l2a"]);
  assert.equal(fc.features.length, 1);

  await assert.rejects(
    () =>
      searchStac(
        "https://example.test/v1/search",
        { collections: ["sentinel-2-l2a"] },
        async () => ({
          ok: false,
          status: 503,
          statusText: "Service Unavailable",
          async text() {
            return "upstream busy";
          },
        }),
      ),
    // The status survives; the server's body never reaches the error (#264).
    (error) => error.message === "STAC search failed (HTTP 503)" && !error.message.includes("upstream busy"),
  );
});

test("a malformed HTTP 200 STAC body never reaches the parser error message", async () => {
  const SECRET = "sig=SENTINEL-stac-json";
  await assert.rejects(
    () => searchStac("https://example.test/v1/search", { collections: ["c"] },
      async () => new Response(`{"features": [{"href": "https://x.test/a.tif?${SECRET}"`, { status: 200 })),
    (error) => error.message === "Invalid STAC search response: malformed JSON" &&
      !String(error.stack).includes("SENTINEL") && !String(error.cause ?? "").includes("SENTINEL"),
  );
});

test("LazyStacCatalog avoids duplicate STAC calls on covered pans and culls off-screen items", async () => {
  const tahoeItem = makeItem({
    id: "S2A_TAHOE_10SGH",
    epsg: 32610,
    gridCode: "MGRS-10SGH",
    bbox: [-120.6, 38.7, -119.7, 39.4],
  });
  const alpsItem = makeItem({
    id: "S2B_ALPS_32TLR",
    epsg: 32632,
    gridCode: "MGRS-32TLR",
    bbox: [5.8, 45.9, 6.8, 46.6],
  });

  const requestedBboxes = [];
  const mockFetch = async (_url, init) => {
    const body = JSON.parse(init.body);
    requestedBboxes.push(body.bbox);
    const west = body.bbox[0];
    const features = west < 0 ? [tahoeItem] : [alpsItem];
    return {
      ok: true,
      status: 200,
      statusText: "OK",
      async json() {
        return { type: "FeatureCollection", features };
      },
    };
  };

  const catalog = new LazyStacCatalog({
    endpoint: "https://example.test/v1/search",
    padFraction: 0.3,
    fetchImpl: mockFetch,
  });

  const [tx0, ty0] = lonLatTo3857(-120.3, 38.9);
  const [tx1, ty1] = lonLatTo3857(-119.9, 39.2);
  const tahoeView = [tx0, ty0, tx1, ty1];

  // First query fetches Lake Tahoe from STAC
  const r1 = await catalog.ensureCoverage(tahoeView);
  assert.equal(r1.fetched, true);
  assert.equal(r1.added, 1);
  assert.equal(catalog.stacQueries, 1);
  assert.equal(catalog.cacheHits, 0);

  // Small pan inside the padded region must be a 100% cache hit (0 STAC calls!)
  const smallPan = [tx0 + 5000, ty0 + 5000, tx1 + 5000, ty1 + 5000];
  const r2 = await catalog.ensureCoverage(smallPan);
  assert.equal(r2.fetched, false);
  assert.equal(catalog.stacQueries, 1);
  assert.equal(catalog.cacheHits, 1);

  // Jump to Swiss Alps lazily queries STAC for Europe
  const alpsView = bboxTo3857([6.0, 46.0, 6.5, 46.4]);
  assert.ok(alpsView);
  const r3 = await catalog.ensureCoverage(alpsView);
  assert.equal(r3.fetched, true);
  assert.equal(r3.added, 1);
  assert.equal(catalog.stacQueries, 2);
  assert.equal(catalog.size, 2);

  // Strict bbox culling: viewing Swiss Alps MUST exclude off-screen Lake Tahoe item
  const visibleInAlps = selectVisibleItems(catalog.allItems(), alpsView);
  assert.deepEqual(
    visibleInAlps.map((i) => i.id),
    ["S2B_ALPS_32TLR"],
  );

  const alpsMosaic = catalog.buildVisibleMosaic(alpsView, {
    assets: ["red", "nir"],
    filter: { maxCloudCover: 30 },
  });
  assert.deepEqual(
    alpsMosaic.scenes.map((s) => s.id),
    ["S2B_ALPS_32TLR"],
  );
  assert.deepEqual(alpsMosaic.epsgCodes, [32632]);
  assert.equal(requestedBboxes.length, 2);
});

function tahoePair() {
  return [
    makeItem({ id: "S2A_10SGH_20261105", epsg: 32610, gridCode: "MGRS-10SGH", cloud: 4.5,
      bbox: [-120.75, 38.7, -119.95, 39.5] }),
    makeItem({ id: "S2B_11SKC_20261108", epsg: 32611, gridCode: "MGRS-11SKC", cloud: 1.5,
      bbox: [-120.1, 38.7, -119.25, 39.5] }),
  ];
}

test("builder limits mirror the client's mosaic contract", () => {
  assert.equal(STAC_MAX_MOSAIC_SCENES, MAX_MOSAIC_SCENES);
  assert.equal(MAX_SCENE_INPUTS, MAX_SOURCES);
  assert.throws(
    () => buildRastergeistMosaic([], { assets: Array.from({ length: MAX_SOURCES + 1 }, (_, i) => `a${i}`) }),
    RangeError,
  );
});

test("buildRastergeistMosaic output passes normalizeMosaic unchanged in meaning", () => {
  const built = buildRastergeistMosaic(tahoePair(), { assets: ["red", "nir"], filter: { maxCloudCover: 25 } });
  // `mosaic` is already in the normalized shape: normalizing is the identity.
  const normalized = normalizeMosaic(built.mosaic);
  assert.deepEqual(normalized, built.mosaic);
  // Painter order (bottom first), URLs, bands and envelopes match the scene metadata.
  assert.deepEqual(normalized.map((s) => s.inputs.map((i) => i.url)),
    built.scenes.map((s) => s.inputs.map((i) => i.url)));
  assert.deepEqual(normalized.map((s) => s.bounds3857), built.scenes.map((s) => s.bounds3857));
  assert.ok(normalized.every((s) => s.inputs.every((i) => i.band === 0)));
  // Rich scenes also carry the identity and radiometry consumed by the worker.
  assert.deepEqual(normalizeMosaic(built.scenes), normalized.map((scene, i) => ({
    ...scene,
    id: built.scenes[i].id,
    datetime: built.scenes[i].datetime,
    inputs: scene.inputs.map(input => ({ ...input, scale: 0.0001, addOffset: -1000 })),
  })));

  // End to end through the client: the worker receives exactly these scenes.
  const posted = [];
  const client = new RastergeistClient({ workerFactory: () => ({
    postMessage: (m) => posted.push(m), terminate() {}, onmessage: null, onerror: null,
  }) });
  client.init({});
  client._onMessage({ type: "ready", renderer: "webgl2" });
  client.render({ mosaic: built.mosaic, formula: "(nir - red) / (nir + red)", env: built.formulaEnv,
    bounds: built.bounds3857, width: 64, height: 64, ramp: "ndvi", vmin: -0.25, vmax: 0.75 });
  const msg = posted.find((m) => m.type === "nativeMosaic3857");
  assert.deepEqual(msg.scenes, normalized);
  assert.deepEqual(msg.irBytes, compileFormula("(nir - red) / (nir + red)", built.formulaEnv));
  assert.deepEqual(msg.sources, normalized.flatMap((s) => s.inputs.map((i) => i.url)));
  client.dispose();
});

test("scenes with different raster:bands scaling than the top scene are excluded", () => {
  const [west, east] = tahoePair();
  // Pre-2022 processing baseline: no -0.1 offset. One shared env cannot scale both.
  const old = makeItem({ id: "S2A_10SGJ_20211001", gridCode: "MGRS-10SGJ", cloud: 9 });
  for (const key of ["red", "nir"]) old.assets[key]["raster:bands"][0].offset = 0;
  const built = buildRastergeistMosaic([old, west, east]);
  assert.deepEqual(built.scenes.map((s) => s.id), [west.id, east.id]);
  assert.deepEqual(built.excluded, [{ id: old.id, reason: "band-scaling" }]);
  assert.deepEqual(built.scenes.map((s) => s.painterOrder), [0, 1]);
  assert.equal(built.formulaEnv.red.addOffset, -1000);
});

test("caps at MAX_MOSAIC_SCENES keeping the top-most scenes", () => {
  const items = Array.from({ length: MAX_MOSAIC_SCENES + 4 }, (_, i) =>
    makeItem({ id: `S${String(i).padStart(3, "0")}`, gridCode: `G${i}` }));
  const built = buildRastergeistMosaic(items);
  assert.equal(built.mosaic.length, MAX_MOSAIC_SCENES);
  assert.equal(built.scenes[0].id, "S004");
  assert.equal(built.scenes.at(-1).id, items.at(-1).id);
  assert.deepEqual(built.excluded.map((e) => e.reason), Array(4).fill("scene-cap"));
  assert.doesNotThrow(() => normalizeMosaic(built.mosaic));
});

test("3D bboxes project; unusable bboxes omit bounds3857 but stay valid scenes", () => {
  assert.deepEqual(bboxTo3857([-120, 38, 0, -119, 39, 100]), bboxTo3857([-120, 38, -119, 39]));
  const antimeridian = makeItem({ id: "X", bbox: [179.5, 60, -179.5, 61] });
  const missing = makeItem({ id: "Y", gridCode: "G2" });
  delete missing.bbox;
  const built = buildRastergeistMosaic([antimeridian, missing]);
  assert.equal(built.mosaic.length, 2);
  assert.ok(built.mosaic.every((s) => !("bounds3857" in s)));
  assert.equal(built.bounds3857, null);
  assert.deepEqual(normalizeMosaic(built.mosaic), built.mosaic);
  // Missing assets are reported, not silently dropped.
  const noNir = makeItem({ id: "Z", includeNir: false });
  assert.deepEqual(buildRastergeistMosaic([noNir]).excluded, [{ id: "Z", reason: "missing-asset" }]);
});

// ---------------------------------------------------------------------------------------------
// Footprint-aware scene selection
// ---------------------------------------------------------------------------------------------

const ring = (w, s, e, n) => [[w, s], [e, s], [e, n], [w, n], [w, s]];
const polygon = (...rings) => ({ type: "Polygon", coordinates: rings });
const view = bboxTo3857([0, 0, 2, 1]);

/** An item whose valid data is `geometry` (default: its whole bbox). */
function swath(id, bbox, { geometry = polygon(ring(...bbox)), nodata, ...rest } = {}) {
  const item = makeItem({ id, bbox, ...rest });
  item.geometry = geometry;
  if (nodata !== undefined) item.properties["s2:nodata_pixel_percentage"] = nodata;
  return item;
}

function visibleIds(items, filter = {}) {
  const catalog = new LazyStacCatalog({ fetchImpl: async () => assert.fail("no search expected") });
  catalog.addItems(items);
  return catalog.buildVisibleMosaic(view, { filter }).scenes.map((s) => s.id);
}

test("complementary diagonal swaths of one tile are both kept", () => {
  const box = [0, 0, 2, 1];
  const west = swath("west", box, { geometry: polygon([[0, 0], [2, 1], [0, 1], [0, 0]]), cloud: 1 });
  const east = swath("east", box, { geometry: polygon([[0, 0], [2, 0], [2, 1], [0, 0]]), cloud: 8 });
  const older = swath("east-older", box, { geometry: east.geometry, cloud: 9 });
  assert.deepEqual(visibleIds([older, east, west]), ["east", "west"]);
  // The same without a target area, within the grid cell.
  assert.deepEqual(filterAndOrderStacItems([older, east, west]).map((i) => i.id), ["east", "west"]);
  // Turning redundancy removal off keeps everything.
  assert.equal(visibleIds([older, east, west], { dedupeByGridCode: false }).length, 3);
});

test("a cloud-free sliver does not displace a full clear scene", () => {
  const box = [0, 0, 2, 1];
  const sliver = swath("sliver", box, { geometry: polygon(ring(0, 0, 0.1, 1)), cloud: 0, nodata: 95 });
  const full = swath("full", box, { cloud: 2 });
  for (const sortBy of ["cloud", "newest"]) {
    const ids = visibleIds([sliver, full], { sortBy });
    assert.ok(ids.includes("full"));
    assert.ok(ids.length === 1 || ids.at(-1) === "sliver");
  }
});

test("scenes adding no ground are dropped across grid cells", () => {
  const a = swath("a", [0, 0, 1.2, 1], { gridCode: "A", cloud: 1 });
  const b = swath("b", [0.8, 0, 2, 1], { gridCode: "B", cloud: 2 });
  const inside = swath("inside", [0.8, 0, 1.2, 1], { gridCode: "C", cloud: 3 });
  assert.deepEqual(visibleIds([a, b, inside]), ["b", "a"]);
  // A pick that later picks make redundant is removed again.
  const middle = swath("middle", [0.2, 0, 1.8, 1], { gridCode: "M", cloud: 0 });
  const left = swath("left", [0, 0, 1, 1], { gridCode: "L", cloud: 0 });
  const right = swath("right", [1, 0, 2, 1], { gridCode: "R", cloud: 0 });
  assert.deepEqual(visibleIds([middle, left, right]).sort(), ["left", "right"]);
});

test("holes and MultiPolygons are honoured", () => {
  const box = [0, 0, 2, 1];
  const holed = swath("holed", box, { geometry: polygon(ring(...box), ring(0.5, 0.25, 1.5, 0.75)), cloud: 0, gridCode: "H" });
  const plug = swath("plug", [0.5, 0.25, 1.5, 0.75], { cloud: 9, gridCode: "P" });
  assert.deepEqual(visibleIds([holed, plug]), ["plug", "holed"]);
  const parts = swath("parts", box, {
    gridCode: "X",
    cloud: 0,
    geometry: { type: "MultiPolygon", coordinates: [[ring(0, 0, 0.6, 1)], [ring(1.4, 0, 2, 1)]] },
  });
  const gap = swath("gap", [0.6, 0, 1.4, 1], { cloud: 9, gridCode: "G" });
  assert.deepEqual(visibleIds([parts, gap]), ["gap", "parts"]);
});

test("maxScenes keeps the scenes that cover the most", () => {
  const sliver = swath("sliver", [0, 0, 0.2, 1], { cloud: 0, gridCode: "S" });
  const big = swath("big", [0.1, 0, 2, 1], { cloud: 5, gridCode: "B" });
  assert.deepEqual(visibleIds([sliver, big], { maxScenes: 1 }), ["big"]);
});

test("without geometry, a mostly-nodata scene never outranks a full one", () => {
  const sliver = swath("sliver", [0, 0, 2, 1], { cloud: 0, nodata: 95 });
  const full = swath("full", [0, 0, 2, 1], { cloud: 10, nodata: 0 });
  delete sliver.geometry;
  delete full.geometry;
  assert.deepEqual(visibleIds([sliver, full]), ["full"]);
  // Non-Sentinel items (no nodata figure) and unusable geometry fall back to the bbox.
  const other = swath("other", [0, 0, 2, 1], { geometry: { type: "Point", coordinates: [1, 1] } });
  assert.deepEqual(visibleIds([other]), ["other"]);
});

test("a lone differently-scaled scene cannot empty the mosaic", () => {
  const odd = swath("odd", [0, 0, 2, 1], { cloud: 0, gridCode: "O" });
  for (const key of ["red", "nir"]) odd.assets[key]["raster:bands"][0].offset = 0;
  const a = swath("a", [0, 0, 1, 1], { cloud: 3, gridCode: "A" });
  const b = swath("b", [1, 0, 2, 1], { cloud: 4, gridCode: "B" });
  const catalog = new LazyStacCatalog();
  catalog.addItems([odd, a, b]);
  const built = catalog.buildVisibleMosaic(view, { filter: {} });
  assert.deepEqual(built.scenes.map((s) => s.id), ["b", "a"]);
  assert.deepEqual(built.excluded, [{ id: "odd", reason: "band-scaling" }]);
});

test("a split antimeridian MultiPolygon covers its parts only; an unsplit ring falls back to the bbox", () => {
  const split = swath("split", [-180, 0, 180, 1], {
    geometry: { type: "MultiPolygon", coordinates: [[ring(179, 0, 180, 1)], [ring(-180, 0, -179, 1)]] },
  });
  const ids = (items, bbox) =>
    filterAndOrderStacItems(items, { coverageBounds3857: bboxTo3857(bbox) }).map((i) => i.id);
  assert.deepEqual(ids([split], [179.2, 0.2, 179.8, 0.8]), ["split"]);
  assert.deepEqual(ids([split], [-179.8, 0.2, -179.2, 0.8]), ["split"]);
  assert.deepEqual(ids([split], [-1, 0.2, 1, 0.8]), [], "the bbox spans the world; the geometry does not");
  // Read literally, this ring would cover everything *except* the antimeridian.
  const unsplit = swath("unsplit", [179, 0, 180, 1], {
    geometry: polygon([[179, 0], [-179, 0], [-179, 1], [179, 1], [179, 0]]),
  });
  assert.deepEqual(ids([unsplit], [179.2, 0.2, 179.8, 0.8]), ["unsplit"]);
});

test("non-numeric coordinates and zero-area polygons fall back to the bbox", () => {
  const box = [0, 0, 2, 1];
  const bad = {
    nulls: polygon([[null, null], [null, 1], [0.1, 1], [0.1, null], [null, null]]),
    strings: polygon([["0", "0"], ["0.1", "0"], ["0.1", "1"], ["0", "0"]]),
    line: polygon([[0, 0], [1, 0.5], [2, 1], [0, 0]]),
    point: polygon([[1, 0.5], [1, 0.5], [1, 0.5], [1, 0.5]]),
  };
  for (const [name, geometry] of Object.entries(bad)) {
    assert.deepEqual(visibleIds([swath(name, box, { geometry })]), [name], name);
  }
  // As a bbox fallback it cannot make an exact scene of the same cell redundant, or the reverse.
  const real = swath("real", [0, 0, 1, 1], { gridCode: "R" });
  const degenerate = swath("degenerate", box, { geometry: bad.line, gridCode: "D" });
  assert.deepEqual(visibleIds([real, degenerate]).sort(), ["degenerate", "real"]);
});

test("a bbox fallback is dropped only when exact scenes cover its whole bbox", () => {
  const west = swath("west", [0, 0, 1.2, 1], { gridCode: "W", cloud: 1 });
  const east = swath("east", [1.2, 0, 1.6, 1], { gridCode: "E", cloud: 2 });
  const boxed = (id, bbox, gridCode) => {
    const item = swath(id, bbox, { gridCode, cloud: 0 });
    delete item.geometry;
    return item;
  };
  // Straddles two exact scenes of other grid cells: no ground of its own.
  assert.deepEqual(visibleIds([west, east, boxed("hidden", [0.8, 0.2, 1.4, 0.8], "H")]), ["east", "west"]);
  // Reaches past them, in a new cell or in one an exact scene already has.
  for (const code of ["R", "E"]) {
    const ids = visibleIds([west, east, boxed("reaching", [1.4, 0, 2, 1], code)]);
    assert.deepEqual(ids.sort(), ["east", "reaching", "west"], code);
  }
});

test("under cloud sorting, equally clear scenes prefer the recent one", () => {
  const old = swath("old", [0, 0, 1.1, 1], { cloud: 1, gridCode: "A", datetime: "2026-05-01T00:00:00Z" });
  const recent = swath("recent", [0, 0, 1, 1], { cloud: 1, gridCode: "B", datetime: "2026-10-01T00:00:00Z" });
  const rest = swath("rest", [1, 0, 2, 1], { cloud: 1, gridCode: "C", datetime: "2026-10-01T00:00:00Z" });
  // One slot: the older scene's extra ground (10%) outweighs the slight age penalty ...
  assert.deepEqual(visibleIds([old, recent], { maxScenes: 1 }), ["old"]);
  // ... but between equal footprints the recent scene is taken.
  const twin = swath("twin", [0, 0, 1, 1], { cloud: 1, gridCode: "T", datetime: "2026-05-01T00:00:00Z" });
  assert.deepEqual(visibleIds([twin, recent, rest]).sort(), ["recent", "rest"]);
});

/** A view of 100 x 70 sample cells (1 km each), and items given as cell rectangles. */
const CELL = 1000;
const cellView = [0, 0, 100 * CELL, 70 * CELL];
function cellItem(id, x0, y0, x1, y1, cloud = 5) {
  const [w, s] = epsg3857ToLonLat(x0 * CELL, y0 * CELL);
  const [e, n] = epsg3857ToLonLat(x1 * CELL, y1 * CELL);
  return swath(id, [w, s, e, n], { cloud, gridCode: id });
}

test("scenes narrower than a sample cell are kept when they alone cover their ground", () => {
  // 120 disjoint scenes, each 1% of the viewport wide or less, at arbitrary offsets.
  const tiny = Array.from({ length: 120 }, (_, i) => {
    const x = (i % 12) * 8 + 0.6 + (i % 5) * 0.17;
    const y = Math.floor(i / 12) * 6 + 0.6 + (i % 7) * 0.11;
    const size = [1, 0.7, 0.3][i % 3];
    return cellItem(`t${i}`, x, y, x + size, y + size);
  });
  const options = { coverageBounds3857: cellView };
  assert.equal(filterAndOrderStacItems(tiny, options).length, 120);
  // Under a scene that covers the same ground they add nothing and are dropped.
  const all = cellItem("all", 0, 0, 100, 70, 1);
  assert.deepEqual(filterAndOrderStacItems([...tiny, all], options).map((i) => i.id), ["all"]);
  // A tiny scene outside the view is not snapped into it.
  assert.deepEqual(filterAndOrderStacItems([cellItem("off", 100.2, 3, 100.5, 3.5)], options), []);
});

/** Greedy weighted set cover with the same rules as the library, recomputing every gain. */
function bruteForceCover(rects) {
  const MIN_GAIN = 4;
  const ranked = [...rects].sort((a, b) => a.cloud - b.cloud || a.id.localeCompare(b.id));
  const cells = ranked.map((r) => {
    const out = [];
    for (let y = r.y0; y < r.y1; y++) for (let x = r.x0; x < r.x1; x++) out.push(y * 100 + x);
    return out;
  });
  const covered = new Set();
  const picks = [];
  for (;;) {
    const gain = cells.map((c, i) => (picks.includes(i) ? 0 : c.filter((v) => !covered.has(v)).length));
    const score = (i) => gain[i] / (1 + ranked[i].cloud / 8);
    let best = -1;
    gain.forEach((g, i) => {
      if (g >= MIN_GAIN && (best < 0 || score(i) > score(best))) best = i;
    });
    if (best < 0) break;
    const better = gain.findIndex((g, i) => i < best && g >= MIN_GAIN && g >= gain[best] * 0.98);
    const pick = better < 0 ? best : better;
    picks.push(pick);
    for (const v of cells[pick]) covered.add(v);
  }
  // Drop picks the others make redundant, lowest priority first.
  let kept = picks.sort((a, b) => a - b);
  for (const i of [...kept].reverse()) {
    const others = new Set(kept.filter((j) => j !== i).flatMap((j) => cells[j]));
    if (cells[i].filter((v) => !others.has(v)).length < MIN_GAIN) kept = kept.filter((j) => j !== i);
  }
  return kept.map((i) => ranked[i].id).reverse(); // painter's order
}

test("lazy-heap selection equals brute-force greedy on random footprints", () => {
  let seed = 12345;
  const random = (n) => {
    seed = (seed * 48271) % 2147483647;
    return seed % n;
  };
  const differing = [];
  // Many similar, heavily overlapping footprints: near-ties exercise the equivalence rule,
  // where a heap key changed in place used to derail later picks.
  for (let trial = 0; trial < 8; trial++) {
    const rects = Array.from({ length: 40 + random(80) }, (_, i) => {
      const w = 20 + random(10);
      const h = 20 + random(10);
      const x0 = random(101 - w);
      const y0 = random(71 - h);
      return { id: `r${String(i).padStart(3, "0")}`, x0, y0, x1: x0 + w, y1: y0 + h, cloud: random(2) };
    });
    const items = rects.map((r) => cellItem(r.id, r.x0, r.y0, r.x1, r.y1, r.cloud));
    const actual = filterAndOrderStacItems(items, { coverageBounds3857: cellView }).map((i) => i.id);
    if (actual.join() !== bruteForceCover(rects).join()) differing.push(trial);
  }
  assert.deepEqual(differing, []);
});

test("fillViewport keeps a narrow UTM-seam sliver between coarse 7000-sample columns", () => {
  // cellView is 100x70 units (coarse VIEW_SAMPLES=7000 has nx=100 with column centers at i+0.5).
  // A 0.6-unit vertical sliver at [49.7, 50.3] falls strictly between coarse centers 49.5 and 50.5,
  // but is caught by VIEW_SAMPLES_FILL=28000 (~2x finer per axis).
  const items = [
    cellItem("west", 0, 0, 49.7, 70, 1),
    cellItem("east", 50.3, 0, 100, 70, 1),
    cellItem("sliver", 49.7, 0, 50.3, 70, 1),
  ];
  const kept = filterAndOrderStacItems(items, {
    coverageBounds3857: cellView,
    fillViewport: true,
    maxScenes: 10,
  }).map((i) => i.id);
  assert.deepEqual([...kept].sort(), ["east", "sliver", "west"]);
});

test("multi-band STAC asset specs bind bands 0..2 of one COG with per-band scaling and names", () => {
  const type = "image/tiff; application=geotiff; profile=cloud-optimized";
  const makeRgbItem = (id, cloud, bands) => ({
    id,
    type: "Feature",
    bbox: [-120.5, 38.8, -119.5, 39.4],
    properties: {
      datetime: "2026-08-01T18:50:00Z",
      "eo:cloud_cover": cloud,
      "grid:code": `MGRS-${id}`,
      "proj:epsg": 32610,
    },
    assets: {
      visual: { href: `https://example.test/${id}/TCI.tif`, type, "raster:bands": bands },
    },
  });

  const stdBands = [
    { scale: 1, offset: 0, nodata: 0 },
    { scale: 1, offset: 0, nodata: 0 },
    { scale: 1, offset: 0, nodata: 0 },
  ];
  const oddBand2 = [
    { scale: 1, offset: 0, nodata: 0 },
    { scale: 1, offset: 0, nodata: 0 },
    { scale: 0.5, offset: 0, nodata: 0 },
  ];

  const assets = [
    { asset: "visual", band: 0, name: "r" },
    { asset: "visual", band: 1, name: "g" },
    { asset: "visual", band: 2, name: "b" },
  ];
  const built = buildRastergeistMosaic(
    [makeRgbItem("A", 5, stdBands), makeRgbItem("B", 10, oddBand2)],
    { assets, filter: { maxCloudCover: 25 } },
  );

  assert.equal(built.scenes.length, 1);
  assert.equal(built.scenes[0].id, "A");
  assert.deepEqual(built.excluded, [{ id: "B", reason: "band-scaling" }]);
  assert.deepEqual(built.mosaic[0].inputs, [
    { url: "https://example.test/A/TCI.tif", band: 0 },
    { url: "https://example.test/A/TCI.tif", band: 1 },
    { url: "https://example.test/A/TCI.tif", band: 2 },
  ]);
  assert.equal(built.formulaEnv.r.idx, 0);
  assert.equal(built.formulaEnv.g.idx, 1);
  assert.equal(built.formulaEnv.b.idx, 2);
  assert.equal(built.formulaEnv.b0.idx, 0);
  assert.equal(built.formulaEnv.b1.idx, 1);
  assert.equal(built.formulaEnv.b2.idx, 2);
  assert.deepEqual(normalizeMosaic(built.mosaic)[0].inputs, built.mosaic[0].inputs);

  // Without explicit names, bands > 0 get `<asset>_<band>` rather than overwriting `<asset>`.
  const unnamed = buildRastergeistMosaic([makeRgbItem("A", 5, stdBands)], {
    assets: [{ asset: "visual", band: 0 }, { asset: "visual", band: 1 }, { asset: "visual", band: 2 }],
  });
  assert.equal(unnamed.formulaEnv.visual.idx, 0);
  assert.equal(unnamed.formulaEnv.visual_1.idx, 1);
  assert.equal(unnamed.formulaEnv.visual_2.idx, 2);

  // Validation rejects empty asset names and invalid band numbers.
  assert.throws(() => buildRastergeistMosaic([], { assets: [""] }), TypeError);
  assert.throws(() => buildRastergeistMosaic([], { assets: [{ asset: "visual", band: -1 }] }), RangeError);
  assert.throws(() => buildRastergeistMosaic([], { assets: [{ asset: "visual", band: 1.5 }] }), RangeError);
});

test("fillViewport retains both 2.86 px seam fillers and reports missing strips before they arrive", () => {
  const bounds = bboxTo3857([0, 0, 1.008, 1]);
  const catalog = new LazyStacCatalog();
  const strip = (id, w, e) => swath(id, [w, 0, e, 1], { gridCode: id });
  const plan = () => catalog.buildVisibleMosaic(bounds, { filter: { fillViewport: true, maxScenes: 5 } });
  // At 1440 px each 0.002° strip spans 2.857 px. Neither contains a sample center.
  catalog.addItems([strip("west", 0, 0.419), strip("middle", 0.421, 0.587), strip("east", 0.589, 1.008)]);
  const partial = plan();
  catalog.addItems([strip("a", 0.419, 0.421), strip("b", 0.587, 0.589)]);
  const full = plan();
  assert.deepEqual(full.scenes.map(s => s.id).sort(), ["a", "b", "east", "middle", "west"]);
  assert.ok(partial.footprintCoverage < 1);
  assert.equal(full.footprintCoverage, 1);
});

const wideResources = { budget: 32 << 20, width: 1440, height: 900 };
test("Auto checks drawable space independently of source residency", () => {
  assert.equal(sceneLimit(wideResources, STAC_MAX_MOSAIC_SCENES), 1024);
  assert.equal(sceneLimit({ ...wideResources, width: 4096, height: 1024 }, STAC_MAX_MOSAIC_SCENES), 0);
});

test("Auto reserves scratch but can evict a warm Overview on 32 MiB", () => {
  assert.equal(sceneLimit({ ...wideResources, height: 1146 }, 1024), 1024);
  assert.equal(sceneLimit({ ...wideResources, height: 1300 }, 1024), 0);
});

test("Auto rejects a high-DPR Overview claim that cannot coexist with the drawable", () => {
  const view = { width: 2304, height: 1440 };
  assert.equal(sceneLimit({ ...view, budget: 32 << 20 }, STAC_MAX_MOSAIC_SCENES), 0);
  assert.equal(sceneLimit({ ...view, budget: 64 << 20 }, STAC_MAX_MOSAIC_SCENES), 1024);
});

for (const count of [170, 256, 1000, 1024]) {
  test(`fillViewport covers all four UTM zones with ${count} indispensable scenes`, () => {
    const { items, bbox, options } = wideFixture(count);
    assert.equal(items.length, count);
    options.filter.maxScenes = sceneLimit(wideResources, STAC_MAX_MOSAIC_SCENES);
    const catalog = new LazyStacCatalog();
    catalog.addItems(items);
    const built = catalog.buildVisibleMosaic(bboxTo3857(bbox), options);
    assert.equal(built.scenes.length, count);
    assert.deepEqual(new Set(built.scenes.map(s => s.id)), new Set(items.map(i => i.id)));
    assert.deepEqual(new Set(built.scenes.map(s => s.epsg)), new Set([32611, 32612, 32613, 32614]));
    assert.equal(built.footprintCoverage, 1);
  });
}

// ---- aggregate binding limit (issue #271) ----
import { MOSAIC_LIMITS, mosaicSceneBudget, checkMosaicCounts } from "../stac/mosaic_limits.js";

function wideItem(i, width) {
  const item = makeItem({ id: `W${String(i).padStart(4, "0")}`, gridCode: `G${i}` });
  item.assets = {};
  for (let b = 0; b < width; b++) {
    item.assets[`a${b}`] = {
      href: `https://example.com/W${i}/a${b}.tif`,
      type: "image/tiff; application=geotiff; profile=cloud-optimized",
      "raster:bands": [{ scale: 1, offset: 0 }],
    };
  }
  return item;
}
const wideAssets = (n) => Array.from({ length: n }, (_, b) => `a${b}`);
const total = (built) => built.mosaic.reduce((n, s) => n + s.inputs.length, 0);

for (const [scenes, width, expected] of [[1024, 4, 1024], [512, 8, 512], [513, 8, 512], [257, 16, 256]]) {
  test(`${scenes} scenes x ${width} bands keep ${expected} (unfiltered)`, () => {
    const items = Array.from({ length: scenes }, (_, i) => wideItem(i, width));
    const built = buildRastergeistMosaic(items, { assets: wideAssets(width) });
    assert.equal(built.mosaic.length, expected);
    assert.ok(total(built) <= MOSAIC_LIMITS.maxMosaicInputs);
    assert.doesNotThrow(() => normalizeMosaic(built.mosaic));
    // Top-priority scenes stay, in bottom-to-top painter order.
    assert.deepEqual(built.scenes.map((s) => s.id), items.slice(scenes - expected).map((s) => s.id));
    assert.deepEqual(built.scenes.map((s) => s.painterOrder), built.scenes.map((_, i) => i));
    assert.equal(built.excluded.length, scenes - expected);
    if (scenes > expected) {
      assert.ok(built.excluded.every((e) => e.reason === (width === 4 ? "scene-cap" : "binding-budget")));
    }
    assert.ok(built.bounds3857 !== null);
  });
}

test("filtered mosaics pass the binding budget into selection; a caller cap only lowers it", () => {
  const items = Array.from({ length: 513 }, (_, i) => wideItem(i, 8));
  const filtered = buildRastergeistMosaic(items, {
    assets: wideAssets(8), filter: { dedupeByGridCode: false, sortBy: "datetime" },
  });
  assert.equal(filtered.mosaic.length, 512);
  const lowered = buildRastergeistMosaic(items, { assets: wideAssets(8), filter: { dedupeByGridCode: false, maxScenes: 10 } });
  assert.equal(lowered.mosaic.length, 10);
  const raised = buildRastergeistMosaic(items, { assets: wideAssets(8), filter: { dedupeByGridCode: false, maxScenes: 5000 } });
  assert.equal(raised.mosaic.length, 512);
});

test("over-wide scenes are rejected and the pure budget helper matches the ceilings", () => {
  assert.throws(() => buildRastergeistMosaic([], { assets: wideAssets(MAX_SCENE_INPUTS + 1) }), RangeError);
  assert.equal(mosaicSceneBudget(4), 1024);
  assert.equal(mosaicSceneBudget(8), 512);
  assert.equal(mosaicSceneBudget(16), 256);
  assert.equal(mosaicSceneBudget(8, 100), 100);
  assert.equal(mosaicSceneBudget(257), 0);
});

test("normalizeMosaic sums real inputs: mixed widths, repeated URLs, custom limit", () => {
  const scene = (n, url = "https://e.com/a.tif") => ({ inputs: Array.from({ length: n }, (_, b) => ({ url, band: b })) });
  const stack = (n, w) => Array.from({ length: n }, () => scene(w));
  assert.doesNotThrow(() => normalizeMosaic(stack(1024, 4)));
  assert.doesNotThrow(() => normalizeMosaic(stack(512, 8)));
  assert.throws(() => normalizeMosaic(stack(513, 8)), /Too many mosaic inputs \(4104 > 4096\)/);
  assert.throws(() => normalizeMosaic(stack(257, 16)), /4112 > 4096/);
  // 4096 + 1 via mixed widths, same URL repeated.
  assert.throws(() => normalizeMosaic([...stack(255, 16), scene(15), scene(2)]), /4097 > 4096/);
  assert.doesNotThrow(() => normalizeMosaic([...stack(255, 16), scene(15), scene(1)]));
  assert.throws(() => normalizeMosaic([scene(17)]), TypeError);
  assert.throws(() => normalizeMosaic(stack(11, 1), 10), /1\.\.10 scenes/);
  assert.throws(() => normalizeMosaic(stack(1025, 1), 5000), /1\.\.1024 scenes/);
  assert.throws(() => checkMosaicCounts([257]), /more than 256/);
});

test("filtered multiband build replaces band-scaling drops and reports binding-budget", () => {
  const width = 16; // budget: 4096 / 16 = 256 scenes
  const items = [];
  for (let i = 0; i < 260; i++) {
    const item = wideItem(i, width);
    item.properties["eo:cloud_cover"] = 10 + i * 0.01;
    items.push(item);
  }
  // Mis-scaled scenes rank inside the top 256 by cloud cover.
  const bad = [];
  for (let i = 0; i < 10; i++) {
    const item = wideItem(1000 + i, width);
    item.properties["eo:cloud_cover"] = 10.005 + i * 0.01;
    item.assets.a0["raster:bands"] = [{ scale: 2, offset: 0 }];
    bad.push(item);
  }
  const built = buildRastergeistMosaic([...items, ...bad], {
    assets: wideAssets(width),
    filter: { maxCloudCover: 50, dedupeByGridCode: false },
  });
  assert.equal(built.mosaic.length, 256);
  assert.ok(total(built) <= MOSAIC_LIMITS.maxMosaicInputs);
  assert.ok(built.scenes.every((s) => !s.id.startsWith("W1")));
  const reasons = (r) => built.excluded.filter((e) => e.reason === r).length;
  assert.equal(reasons("band-scaling"), 10);
  assert.equal(reasons("binding-budget"), 4);
});

test("STAC raster:bands scale/offset calibrate as (raw + addOffset) * scale", () => {
  // Sentinel-2 L2A: reflectance = raw * 0.0001 - 0.1, i.e. STAC offset -0.1 / scale 0.0001.
  const built = buildRastergeistMosaic([makeItem({ id: "cal" })], { assets: ["red", "nir"] });
  const { scale, addOffset } = built.formulaEnv.red;
  assert.equal(scale, 0.0001);
  assert.equal(addOffset, -1000, "addOffset = offset / scale");
  const raw = 2000;
  assert.ok(Math.abs((raw + addOffset) * scale - 0.1) < 1e-12);
  assert.ok(Math.abs((raw * scale + addOffset) - (-999.8)) < 1e-9, "the retired value*scale+addOffset reading would give -999.8");
  assert.equal(built.scenes[0].inputs[0].offset, -0.1, "rich scene fields keep the STAC offset");
});
