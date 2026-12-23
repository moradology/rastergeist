// RastergeistLayer across MapLibre's style lifecycle: map.remove() and style rebuilds.
// `FakeMap` follows the event order of MapLibre 4.7 and 5.24.
// Run: node --test js/tests/style_lifecycle.test.mjs

import { test, describe } from "node:test";
import assert from "node:assert/strict";

import { RastergeistLayer } from "../maplibre/rastergeist-layer.js";
import { FakeMap, FakeWorker, MockWebGL2 } from "./maplibre_harness.mjs";

const BASEMAP = ["background", "labels"];

function setup(t, options = {}, map = new FakeMap()) {
  map.gl = new MockWebGL2({});
  map.layers = [...BASEMAP];
  const workers = [], states = [];
  const create = () => {
    const layer = new RastergeistLayer({
      id: "cog", url: "https://example.test/dem.tif", range: [0, 4000],
      workerFactory: (url) => { const w = new FakeWorker(url); workers.push(w); return w; }, ...options,
    });
    layer.on("context", (e) => states.push(e.state));
    t.after(() => { if (layer.map) layer.onRemove(layer.map, map.gl); });
    return layer;
  };
  const layer = create();
  map.addLayer(layer, "labels");
  workers[0].emit({ type: "ready", renderer: "relay" });
  return { map, layer, create, workers, states };
}
// Compare maps and renderers with `===`: a failing `assert.equal` prints their whole object graph.
const live = (h) => h.workers.filter((w) => !w.terminated).length;
const microtasks = () => new Promise((resolve) => setImmediate(resolve));

describe("map.remove() and styles replaced without a diff, which skip onRemove", () => {
  test("map.remove() terminates the worker, drops every listener and frees the instance", (t) => {
    const h = setup(t);
    h.map.remove();
    assert.equal(live(h), 0);
    assert.equal(h.map.listenerCount(), 0, "the dead map holds no reference to the layer");
    assert.ok(h.layer.map === null);
    assert.deepEqual(h.states, ["removed"]);
    assert.equal(h.layer.getTelemetry().state, "removed");
    // The instance can join another map.
    const next = new FakeMap();
    next.gl = new MockWebGL2({});
    next.addLayer(h.layer);
    assert.equal(live(h), 1);
    assert.ok(h.layer.map === next);
  });

  test("map.remove() also frees a layer that failed at startup", (t) => {
    const h = setup(t);
    h.workers[0].emit({ type: "error", message: "WASM trap", fatal: true });
    h.map.remove();
    assert.ok(h.layer.map === null);
    assert.equal(h.map.listenerCount(), 0);
  });

  for (const how of ["on", "once"]) {
    test(`re-adding the same instance from map.${how}("style.load") keeps its worker and does not throw`, async (t) => {
      const h = setup(t);
      const gpu = h.layer._renderer;
      h.map.setStyle(BASEMAP);
      h.map[how]("style.load", () => h.map.addLayer(h.layer, "labels"));
      h.map.loadStyle();
      await microtasks();
      assert.deepEqual(h.map.layers, ["background", "cog", "labels"]);
      assert.equal(h.workers.length, 1);
      assert.equal(live(h), 1);
      assert.ok(h.layer._renderer === gpu, "resident tiles survive the style swap");
      assert.deepEqual(h.states, []);
      h.map.removeLayer("cog");
      assert.equal(live(h), 0);
      assert.equal(h.map.listenerCount(), how === "on" ? 1 : 0, "only the app's own listener is left");
    });
  }

  test("a failed layer re-added after a style swap starts over", (t) => {
    const h = setup(t);
    h.workers[0].emit({ type: "error", message: "WASM trap", fatal: true });
    h.map.setStyle(BASEMAP);
    h.map.on("style.load", () => h.map.addLayer(h.layer, "labels"));
    h.map.loadStyle();
    assert.equal(h.layer.getTelemetry().state, "starting");
    assert.equal(live(h), 1);
  });

  test("a style swap that leaves the layer out, or replaces it by another instance, stops its worker", async (t) => {
    const h = setup(t);
    h.map.setStyle(BASEMAP);
    const second = h.create();
    h.map.once("style.load", () => h.map.addLayer(second, "labels"));
    h.map.loadStyle();
    await microtasks();
    assert.ok(h.layer.map === null);
    assert.deepEqual(h.workers.map((w) => w.terminated), [true, false]);
    h.map.setStyle(BASEMAP);
    h.map.loadStyle();
    await microtasks();
    assert.equal(live(h), 0);
    // A removed instance still starts over when the app adds it later.
    h.map.addLayer(second, "labels");
    assert.equal(live(h), 1);
  });

  test("a replacement style that fails to load stops the worker, and its error is still logged", async (t) => {
    const logged = t.mock.method(console, "error", () => {});
    const h = setup(t);
    h.map.fire("error", { error: new Error("a tile") }); // the layer's own style is fine
    await microtasks();
    assert.equal(live(h), 1);
    logged.mock.resetCalls();
    h.map.setStyle(BASEMAP);
    await microtasks();
    assert.equal(live(h), 1, "kept while the style may still load");
    h.map.failStyle("Not Found (404)");
    await microtasks();
    assert.equal(live(h), 0);
    assert.ok(h.layer.map === null);
    assert.equal(h.map.listenerCount(), 0);
    assert.deepEqual(logged.mock.calls.map((c) => c.arguments[0].message), ["Not Found (404)"],
      "listening for the failure does not hide it from the console");
    // The layer joins the next style that loads.
    h.map.setStyle(BASEMAP);
    h.map.loadStyle();
    h.map.addLayer(h.layer, "labels");
    assert.equal(live(h), 1);
  });

  test("an app that answers a failed style with another one can still keep the worker", async (t) => {
    const logged = t.mock.method(console, "error", () => {});
    const h = setup(t);
    h.map.on("error", () => h.map.setStyle(BASEMAP));
    h.map.on("style.load", () => h.map.addLayer(h.layer, "labels"));
    h.map.setStyle(BASEMAP);
    h.map.failStyle();
    await microtasks();
    h.map.loadStyle();
    await microtasks();
    assert.equal(h.workers.length, 1);
    assert.equal(live(h), 1);
    assert.equal(logged.mock.callCount(), 0, "the app heard the error");
  });

  test("the verdict on an earlier attachment does not remove a layer added again since", async (t) => {
    const h = setup(t);
    h.map.setStyle(BASEMAP);
    h.map.once("style.load", () => {
      h.workers[0].emit({ type: "error", message: "WASM trap", fatal: true });
      h.map.addLayer(h.layer, "labels"); // failed: it starts over
      h.map.setStyle(BASEMAP);
    });
    h.map.loadStyle();
    await microtasks();
    assert.equal(live(h), 1, "kept while the second style loads");
    h.map.once("style.load", () => h.map.addLayer(h.layer, "labels"));
    h.map.loadStyle();
    await microtasks();
    assert.ok(h.layer.map === h.map);
    assert.equal(h.workers.length, 2);
  });

  test("after setStyle(null), which fires no event, onRemove() frees the layer and another map can take it", (t) => {
    const h = setup(t), next = new FakeMap();
    next.gl = new MockWebGL2({});
    h.map.setStyle(null);
    next.addLayer(h.layer);
    assert.ok(h.layer.map === next);
    assert.equal(live(h), 1, "the old worker is stopped");
    assert.equal(h.map.listenerCount(), 0);
    next.setStyle(null);
    h.layer.onRemove(next, next.gl);
    assert.ok(h.layer.map === null);
    assert.equal(live(h), 0);
    assert.equal(next.listenerCount(), 0);
  });

  test("a listener that takes the layer back while it moves to another map leaves one worker", (t) => {
    const h = setup(t), next = new FakeMap();
    next.gl = new MockWebGL2({});
    h.map.setStyle(BASEMAP);
    h.map.loadStyle();
    let back = true;
    h.layer.on("context", () => { if (back) { back = false; h.map.addLayer(h.layer); } });
    assert.throws(() => next.addLayer(h.layer), /already added to a map/);
    assert.ok(h.layer.map === h.map);
    assert.equal(live(h), 1);
  });

  test("an app listener that moves the layer to another map from the `remove` event keeps it there", (t) => {
    const map = new FakeMap(), next = new FakeMap();
    next.gl = new MockWebGL2({});
    let layer;
    map.on("remove", () => next.addLayer(layer)); // called before the layer's own listener
    const h = setup(t, {}, map);
    layer = h.layer;
    map.remove();
    assert.ok(layer.map === next);
    assert.deepEqual(h.states, ["removed"]);
    assert.equal(live(h), 1);
    next.removeLayer("cog");
    assert.equal(live(h), 0);
    assert.equal(next.listenerCount(), 0);
  });

  test("a layer removed while a new style starts leaves no listener", (t) => {
    const map = new FakeMap();
    let layer;
    map.on("styledataloading", () => layer.onRemove(map, map.gl));
    const h = setup(t, {}, map);
    layer = h.layer;
    map.setStyle(BASEMAP);
    assert.equal(live(h), 0);
    assert.equal(map.listenerCount(), 1, "only the app's own listener is left");
  });

  test("style.load of a diffed style leaves the layer alone; a second map is still refused", async (t) => {
    const h = setup(t);
    h.map.fire("style.load"); // MapLibre v5 fires it for diffs too, and a diff keeps custom layers
    await microtasks();
    assert.equal(live(h), 1);
    assert.ok(h.layer.map === h.map);
    assert.throws(() => h.layer.onAdd(new FakeMap(), h.map.gl), /already added to a map/);
  });
});
