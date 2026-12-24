// RastergeistLayer across MapLibre's style lifecycle: map.remove(), style rebuilds and context loss.
// `FakeMap` follows the event order of MapLibre 4.7 and 5.24.
// Run: node --test js/tests/style_lifecycle.test.mjs

import { test, describe } from "node:test";
import assert from "node:assert/strict";
import { setFlagsFromString } from "node:v8";
import { runInNewContext } from "node:vm";

import { RastergeistLayer } from "../maplibre/rastergeist-layer.js";
import { createRequestContext } from "../rastergeist.js";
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

describe("setStyle(null), for which MapLibre fires no event", () => {
  function timed(t, options) {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const warned = t.mock.method(console, "warn", () => {});
    return { ...setup(t, options), warned, seconds: (n) => { for (let i = 0; i < n; i++) t.mock.timers.tick(1000); } };
  }

  test("the worker stops within two seconds, nothing is left behind and the instance can be added again", (t) => {
    const h = timed(t);
    h.seconds(60);
    assert.equal(live(h), 1, "a map with its style is left alone");
    h.map.setStyle(null);
    h.seconds(1);
    assert.equal(live(h), 1, "another style may follow");
    h.seconds(1);
    assert.equal(live(h), 0);
    assert.ok(h.layer.map === null);
    assert.equal(h.layer.getTelemetry().state, "removed");
    assert.deepEqual(h.states, ["removed"]);
    assert.equal(h.map.listenerCount(), 0);
    assert.equal(h.warned.mock.callCount(), 0);
    const looked = t.mock.method(h.map, "getLayer");
    h.seconds(10);
    assert.equal(looked.mock.callCount(), 0, "the check ends with the layer");
    h.map.addLayer(h.layer);
    assert.equal(live(h), 1);
    h.map.setStyle(null);
    h.seconds(2);
    assert.equal(live(h), 0);
  });

  test("a style set within a second keeps the worker, however slowly it loads", async (t) => {
    const h = timed(t);
    h.map.on("style.load", () => h.map.addLayer(h.layer, "labels"));
    for (let i = 0; i < 3; i++) { // each time one look falls between the two calls
      h.map.setStyle(null);
      h.seconds(1);
      h.map.setStyle(BASEMAP);
    }
    h.map.setStyle(null);
    h.seconds(1);
    assert.equal(live(h), 1, "a style came in between: this is the first look at the new gap");
    h.map.setStyle(BASEMAP);
    h.seconds(120);
    h.map.loadStyle();
    await microtasks();
    h.seconds(5);
    assert.equal(h.workers.length, 1);
    assert.equal(live(h), 1);
    assert.deepEqual(h.states, []);
  });

  test("a layer added back to the cleared map keeps its worker", async (t) => {
    const h = timed(t);
    h.map.setStyle(null);
    h.seconds(1);
    h.map.addLayer(h.layer);
    await microtasks();
    h.seconds(5);
    assert.equal(h.workers.length, 1);
    assert.equal(live(h), 1);
  });

  test("a lost context alone never counts, and a cleared style is noticed while it is lost", (t) => {
    const v4 = timed(t);
    v4.map.gl.loseContext();
    v4.map.fire("webglcontextlost"); // v4 keeps the style
    v4.seconds(60);
    assert.equal(live(v4), 1);
    v4.map.setStyle(null);
    v4.seconds(2);
    assert.equal(live(v4), 0);
    assert.equal(v4.map.listenerCount(), 0, "no re-add is pending");

    const v5 = setup(t);
    v5.map.setStyle(null);
    v5.map.loseContext();
    v5.map.restoreContext();
    v4.seconds(2);
    assert.equal(live(v5), 0);
    assert.equal(v5.map.listenerCount(), 0);

    const kept = setup(t);
    kept.map.loseContext();
    v4.seconds(60);
    kept.map.restoreContext();
    v4.seconds(60);
    kept.map.loadStyle();
    assert.equal(live(kept), 1, "the restore after a loss is not disturbed");
    assert.ok(kept.layer.map === kept.map);
  });

  test("the pending check does not keep an abandoned layer alive", async () => {
    setFlagsFromString("--expose-gc");
    const gc = runInNewContext("gc");
    const abandoned = (() => {
      const map = new FakeMap();
      map.gl = new MockWebGL2({});
      const layer = new RastergeistLayer({ url: "https://example.test/dem.tif", workerFactory: (url) => new FakeWorker(url) });
      map.addLayer(layer);
      return new WeakRef(layer);
    })();
    for (let i = 0; i < 5 && abandoned.deref(); i++) {
      await microtasks();
      gc();
    }
    assert.ok(abandoned.deref() === undefined);
  });
});

describe("MapLibre v5 context loss: the style is destroyed, then reloaded from JSON", () => {
  test("the layer returns on style.load, below the labels, while the sources are still loading", (t) => {
    const h = setup(t);
    h.map.loseContext();
    assert.equal(live(h), 0);
    h.map.restoreContext();
    assert.equal(live(h), 0, "the style JSON is not loaded yet");
    h.map.loadStyle();
    assert.equal(h.map.isStyleLoaded(), false);
    assert.deepEqual(h.map.layers, ["background", "cog", "labels"]);
    assert.equal(live(h), 1);
    assert.equal(h.layer.getTelemetry().contextRestores, 1);
    h.map.loadSources();
    h.map.fire("styledata");
    assert.equal(h.workers.length, 2, "added once");
    // The same holds for the next loss.
    h.map.loseContext();
    h.map.restoreContext();
    h.map.loadStyle();
    assert.deepEqual(h.map.layers, ["background", "cog", "labels"]);
    assert.equal(h.workers.length, 3);
  });

  for (const how of ["on", "once"]) {
    test(`an app that re-adds the layer from ${how}("style.load") gets no second add, and its removal is final`, (t) => {
      const h = setup(t);
      const errors = [];
      h.map.on("error", (e) => errors.push(e));
      h.layer.on("error", (e) => errors.push(e));
      h.map[how]("style.load", () => { if (!h.map.getLayer("cog")) h.map.addLayer(h.layer, "labels"); });
      h.map.loseContext();
      h.map.restoreContext();
      h.map.loadStyle();
      assert.deepEqual(h.map.layers, ["background", "cog", "labels"]);
      assert.equal(h.workers.length, 2);
      h.map.removeLayer("cog");
      h.map.loadSources();
      h.map.fire("styledata");
      assert.deepEqual(h.map.layers, BASEMAP, "nothing brings the removed layer back");
      assert.equal(live(h), 0);
      assert.equal(errors.length, 0);
    });
  }

  test("another layer under the same id, another map, or onRemove() cancels the pending re-add", (t) => {
    const replaced = setup(t);
    const other = replaced.create();
    replaced.map.on("style.load", () => replaced.map.addLayer(other, "labels"));
    const errors = [];
    replaced.map.on("error", (e) => errors.push(e));
    const moved = setup(t), next = new FakeMap();
    next.gl = new MockWebGL2({});
    const cancelled = setup(t);
    for (const h of [replaced, moved, cancelled]) h.map.loseContext();
    next.addLayer(moved.layer);
    next.removeLayer("cog");
    cancelled.layer.onRemove(cancelled.map, cancelled.map.gl);
    for (const h of [replaced, moved, cancelled]) {
      h.map.restoreContext();
      h.map.loadStyle();
      h.map.loadSources();
      assert.ok(h.layer.map === null);
    }
    assert.deepEqual(replaced.map.layers, ["background", "cog", "labels"]);
    assert.equal(live(replaced), 1);
    assert.equal(errors.length, 0);
    for (const h of [moved, cancelled]) {
      assert.deepEqual(h.map.layers, BASEMAP);
      assert.equal(live(h), 0);
      assert.equal(h.map.listenerCount(), 0);
    }
  });

  for (const first of ["cog", "top"]) {
    test(`adjacent custom layers keep their order when "${first}" returns first`, (t) => {
      const map = new FakeMap();
      map.gl = new MockWebGL2({});
      map.layers = [...BASEMAP];
      const make = (id) => new RastergeistLayer({ id, url: "https://example.test/dem.tif", workerFactory: (url) => new FakeWorker(url) });
      const cog = make("cog"), top = make("top");
      // MapLibre removes, and so restores, layers in the order they were added.
      if (first === "cog") { map.addLayer(cog, "labels"); map.addLayer(top, "labels"); }
      else { map.addLayer(top, "labels"); map.addLayer(cog, "top"); }
      const order = ["background", "cog", "top", "labels"];
      assert.deepEqual(map.layers, order);
      for (let loss = 0; loss < 2; loss++) {
        map.loseContext();
        map.restoreContext();
        map.loadStyle();
        assert.deepEqual(map.layers, order);
      }
      map.remove();
      assert.equal(map.listenerCount(), 0);
    });
  }

  test("map.remove() before the restore, or before the restored style loads, leaves no listener", (t) => {
    for (const restored of [false, true]) {
      const h = setup(t);
      h.map.loseContext();
      if (restored) h.map.restoreContext();
      h.map.remove();
      assert.equal(h.map.listenerCount(), 0, "the dead map is not held by a pending re-add");
      assert.ok(h.layer.map === null);
    }
  });

  test("an ordinary layer that has taken the id, or a refused add, is not counted as a restore", (t) => {
    const taken = setup(t), refused = setup(t), mapErrors = [], layerErrors = [];
    taken.map.on("error", (e) => mapErrors.push(e));
    taken.map.on("style.load", () => taken.map.layers.push("cog"));
    refused.map.on("error", () => {});
    refused.layer.on("error", (e) => layerErrors.push(e));
    refused.map.on("style.load", () => {
      refused.map.addLayer = () => refused.map.fire("error", { error: new Error("invalid layer") });
    });
    for (const h of [taken, refused]) {
      h.map.loseContext();
      h.map.restoreContext();
      h.map.loadStyle();
      assert.ok(h.layer.map === null);
      assert.equal(live(h), 0);
      assert.equal(h.layer.getTelemetry().contextRestores, 0);
    }
    assert.equal(mapErrors.length, 0, "no duplicate id is attempted");
    assert.deepEqual(layerErrors.map((e) => [e.fatal, e.message]),
      [[true, "Re-adding after context restore failed: the map refused the layer"]]);
  });

  test("a re-add that fails its self-test reports that error alone, also when the app then removes the layer", (t) => {
    const h = setup(t), errors = [];
    h.layer.on("error", (e) => { errors.push(e.message); h.map.removeLayer("cog"); });
    h.map.loseContext();
    h.layer._probe = () => { throw new Error("no driver"); };
    h.map.restoreContext();
    h.map.loadStyle();
    assert.deepEqual(errors, ["no driver"]);
    assert.deepEqual(h.map.layers, BASEMAP);
    assert.equal(h.layer.getTelemetry().contextRestores, 0);
    assert.equal(h.map.listenerCount(), 0);
  });

  test("MapLibre v4: a layer removed while the context is lost stays removed", (t) => {
    const h = setup(t);
    h.map.gl.loseContext();
    h.map.fire("webglcontextlost"); // v4 keeps the style
    h.map.removeLayer("cog");
    h.map.gl.restoreContext();
    h.map.fire("webglcontextrestored");
    h.map.fire("styledata");
    assert.deepEqual(h.map.layers, BASEMAP);
    assert.equal(live(h), 0);
  });
});

describe("what a removed layer leaves behind", () => {
  function scoped() {
    const context = createRequestContext(), held = new Set();
    const requests = Object.create(context, { onClose: { value(fn) {
      const off = context.onClose(fn);
      held.add(fn);
      return () => { held.delete(fn); off(); };
    } } });
    return { requests, held };
  }

  test("an open request context holds a layer only while it is added", async (t) => {
    const { requests, held } = scoped();
    const h = setup(t, { requests });
    h.create();
    assert.equal(held.size, 1, "a layer that was never added is not held");
    h.map.removeLayer("cog");
    assert.equal(held.size, 0);
    h.map.addLayer(h.layer, "labels");
    assert.equal(held.size, 1);
    await requests.close();
    assert.equal(h.layer.getTelemetry().state, "failed", "the scope still reaches a re-added layer");
    assert.equal(live(h), 0);
  });

  test("closing the request context cancels a pending re-add", async (t) => {
    const { requests, held } = scoped();
    const h = setup(t, { requests });
    h.map.loseContext();
    assert.equal(held.size, 1);
    await requests.close();
    assert.equal(h.map.listenerCount(), 0);
    assert.equal(h.layer.getTelemetry().state, "failed");
  });

  test("a listener that adds the layer back from its removal keeps exactly one subscription", async (t) => {
    const { requests, held } = scoped();
    const h = setup(t, { requests });
    let again = true;
    h.layer.on("context", (e) => {
      if (e.state === "removed" && again) { again = false; h.map.addLayer(h.layer, "labels"); }
    });
    h.map.removeLayer("cog");
    assert.ok(h.layer.map === h.map);
    assert.equal(held.size, 1);
    assert.equal(live(h), 1);
    h.map.removeLayer("cog");
    assert.equal(held.size, 0, "the first subscription is not left behind");
    h.map.addLayer(h.layer, "labels");
    await requests.close();
    assert.equal(h.layer.getTelemetry().state, "failed", "the scope still reaches the layer");
  });

  test("a listener that moves the layer to another map on a context loss cancels the re-add", (t) => {
    const { requests, held } = scoped();
    const h = setup(t, { requests }), next = new FakeMap();
    next.gl = new MockWebGL2({});
    h.layer.on("context", (e) => { if (e.state === "removed" && h.layer.map === null && !next.added) next.addLayer(h.layer); });
    h.map.loseContext();
    assert.ok(h.layer.map === next);
    assert.equal(h.map.listenerCount(), 0);
    assert.equal(held.size, 1);
    next.removeLayer("cog");
    assert.equal(held.size, 0);
  });

  test("a listener that moves the layer to another map as its map is removed keeps the new subscription", async (t) => {
    const { requests, held } = scoped();
    const h = setup(t, { requests }), next = new FakeMap();
    next.gl = new MockWebGL2({});
    h.map.once("remove", () => next.addLayer(h.layer));
    h.map.loseContext(); // the pending re-add listens for the removal too, after the app
    h.map.remove();
    assert.ok(h.layer.map === next);
    assert.equal(h.map.listenerCount(), 0);
    assert.equal(held.size, 1);
    assert.equal(live(h), 1);
    await requests.close();
    assert.equal(live(h), 0, "the scope still reaches the layer");
  });

  test("a layer that an earlier subscriber removes as the request context closes stays removed", async (t) => {
    const { requests, held } = scoped(), errors = [];
    let h;
    requests.onClose(() => h.map.removeLayer("cog"));
    h = setup(t, { requests });
    h.layer.on("error", (e) => errors.push(e.message));
    await requests.close();
    assert.equal(held.size, 1, "the subscriber above");
    assert.equal(h.layer.getTelemetry().state, "removed");
    assert.deepEqual(errors, []);
    assert.equal(live(h), 0);
  });

  test("a context lost after the request context closed schedules no re-add", async (t) => {
    const { requests } = scoped();
    const h = setup(t, { requests });
    await requests.close();
    h.map.loseContext();
    assert.equal(h.map.listenerCount(), 0);
  });

  test("the GL context is let go, the state-hygiene counters stay", (t) => {
    const h = setup(t);
    const { checks } = h.layer.getTelemetry().stateHygiene;
    assert.ok(checks > 0);
    h.map.removeLayer("cog");
    assert.equal(h.layer.getTelemetry().stateHygiene.checks, checks);
    assert.ok(!Object.values(h.layer).some((v) => v === h.map.gl || v?.gl === h.map.gl));
  });
});
