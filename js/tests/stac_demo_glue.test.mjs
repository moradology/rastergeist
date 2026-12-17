// Runs the real inline glue script of js/demo/stac-mosaic.html in Node: a minimal fake DOM
// built from the page's own markup, a fake animation-frame queue, a fake STAC `fetch`, and the
// real RastergeistClient / LazyStacCatalog / StacViewportController over a fake worker.
// Run: node --test js/tests/stac_demo_glue.test.mjs

import { wideFixture } from "./stac_wide_fixture.mjs";
import { test, describe, before, after, afterEach } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const HTML_URL = new URL("../demo/stac-mosaic.html", import.meta.url);
const HTML = readFileSync(HTML_URL, "utf8");
const real = (rel) => new URL(rel, import.meta.url).href;
const flush = async (n = 4) => { for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r)); };

// ---------------------------------------------------------------------------------------------
// The page script, with its imports pointed at test doubles / the real modules
// ---------------------------------------------------------------------------------------------

const SCRIPT = (() => {
  const m = /<script type="module">([\s\S]*?)<\/script>/.exec(HTML);
  assert.ok(m, "stac-mosaic.html has an inline module script");
  return m[1];
})();

const DIR = mkdtempSync(join(tmpdir(), "rg-stac-glue-"));
process.on("exit", () => rmSync(DIR, { recursive: true, force: true }));
// Real client with an injected worker: dedup, coalescing and cancel run for real.
writeFileSync(join(DIR, "rastergeist-double.mjs"), `
export * from ${JSON.stringify(real("../rastergeist.js"))};
import { RastergeistClient as Real } from ${JSON.stringify(real("../rastergeist.js"))};
export class RastergeistClient extends Real {
  constructor(options = {}) {
    super({ ...options, workerFactory: () => globalThis.__rgGlue.createWorker() });
    globalThis.__rgGlue.client = this;
  }
}
`);

let runs = 0;
function glueModuleUrl() {
  const imports = {
    "./rastergeist.js": pathToFileURL(join(DIR, "rastergeist-double.mjs")).href,
    "./stac/admission.js": real("../stac/admission.js"),
    "./stac/mosaic.js": real("../stac/mosaic.js"),
    "./stac/viewport-controller.js": real("../stac/viewport-controller.js"),
  };
  let src = SCRIPT;
  for (const [spec, url] of Object.entries(imports)) {
    assert.ok(src.includes(`from "${spec}"`), `page imports ${spec}`);
    src = src.replaceAll(`from "${spec}"`, `from ${JSON.stringify(url)}`);
  }
  assert.ok(!/from\s+["']\.\//.test(src), "every relative import is mapped");
  const file = join(DIR, `glue-${++runs}.mjs`);
  writeFileSync(file, src);
  return pathToFileURL(file).href;
}

// ---------------------------------------------------------------------------------------------
// Minimal DOM built from the page's own elements
// ---------------------------------------------------------------------------------------------

class ClassList {
  constructor(initial = "") { this.set = new Set(initial.split(/\s+/).filter(Boolean)); }
  add(c) { this.set.add(c); }
  remove(c) { this.set.delete(c); }
  contains(c) { return this.set.has(c); }
  toggle(c, force) {
    const on = force === undefined ? !this.set.has(c) : Boolean(force);
    if (on) this.set.add(c); else this.set.delete(c);
    return on;
  }
}

function fakeContext() {
  return {
    font: "", fillStyle: "", texts: [], clears: 0,
    clearRect() { this.clears++; this.texts = []; },
    fillRect() {},
    fillText(text) { this.texts.push(text); },
    measureText(text) { return { width: String(text).length * 6.6 }; },
  };
}

class FakeElement {
  constructor(tag, attrs) {
    this.tagName = tag.toUpperCase();
    this.attrs = new Map(Object.entries(attrs));
    this.id = attrs.id;
    this.type = attrs.type ?? "";
    this.value = attrs.value ?? "";
    this.checked = "checked" in attrs;
    this.disabled = "disabled" in attrs;
    this.hidden = "hidden" in attrs;
    this.title = attrs.title ?? "";
    this.textContent = "";
    this.innerHTML = "";
    this.style = {};
    this.classList = new ClassList(attrs.class);
    this.listeners = new Map();
    this.children = [];
    this.namespaceURI = "http://www.w3.org/2000/svg";
    this.ctx = null;
    this.width = 300;
    this.height = 150;
    this.rect = { left: 0, top: 0, width: 1024, height: 768 };
  }
  get valueAsNumber() {
    if (this.type !== "number" && this.type !== "range") return NaN;
    return this.value.trim() === "" ? NaN : Number(this.value);
  }
  get childElementCount() { return (this.innerHTML.match(/<div class="(?:scene-item|empty-stack)"/g) ?? []).length; }
  getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
  setAttribute(k, v) { this.attrs.set(k, String(v)); if (k === "title") this.title = String(v); }
  removeAttribute(k) { this.attrs.delete(k); if (k === "title") this.title = ""; }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatch(type, init = {}) {
    const ev = { type, target: this, currentTarget: this, preventDefault() {}, ...init };
    this["on" + type]?.(ev);
    for (const fn of this.listeners.get(type) ?? []) fn(ev);
  }
  closest() { return null; }
  setPointerCapture() {}
  replaceChildren(...nodes) { this.children = nodes; }
  append(...nodes) { this.children.push(...nodes); }
  getContext(kind) { assert.equal(kind, "2d"); return (this.ctx ??= fakeContext()); }
  transferControlToOffscreen() { return { offscreen: this.id }; }
  getBoundingClientRect() { return this.rect; }
}

/** One FakeElement per `id` in the page, with initial value/checked/selected from the markup. */
function buildDom() {
  const byId = new Map();
  const tagRe = /<(\w+)\s([^>]*\bid="([^"]+)"[^>]*)>/g;
  for (const [, tag, attrSrc] of HTML.matchAll(tagRe)) {
    const attrs = {};
    for (const m of attrSrc.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) attrs[m[1]] = m[2] ?? "";
    const el = new FakeElement(tag, attrs);
    if (tag === "select") {
      const body = HTML.slice(HTML.indexOf(`id="${attrs.id}"`)).split("</select>")[0];
      const options = [...body.matchAll(/<option value="([^"]*)"([^>]*)>/g)];
      el.options = options.map((o) => o[1]);
      el.value = (options.find((o) => /\bselected\b/.test(o[2])) ?? options[0])[1];
    }
    byId.set(attrs.id, el);
  }
  return byId;
}

// ---------------------------------------------------------------------------------------------
// Fakes: worker, STAC fetch, animation frames
// ---------------------------------------------------------------------------------------------

class FakeWorker {
  constructor(initError = null) { this.initError = initError; this.posted = []; this.onmessage = null; this.onerror = null; }
  postMessage(msg) {
    this.posted.push(msg);
    if (msg.type === "init") {
      queueMicrotask(() => this.emit(this.initError
        ? { type: "error", message: this.initError }
        : { type: "ready", renderer: "webgl2", gpuBudgetBytes: this.gpuBudgetBytes }));
    }
  }
  terminate() { this.terminated = true; }
  emit(data) { this.onmessage?.({ data }); }
  of(type) { return this.posted.filter((m) => m.type === type); }
  renders() { return this.of("nativeMosaic3857"); }
}

function item(id, bbox, cloud) {
  const band = [{ scale: 0.0001, offset: -0.1, nodata: 0 }];
  const type = "image/tiff; application=geotiff; profile=cloud-optimized";
  return {
    id, type: "Feature", bbox,
    properties: { datetime: "2026-08-01T18:50:00Z", "eo:cloud_cover": cloud, "grid:code": `MGRS-${id}`, "proj:epsg": 32610 },
    assets: {
      red: { href: `https://e.test/${id}/B04.tif`, type, "raster:bands": band },
      green: { href: `https://e.test/${id}/B03.tif`, type, "raster:bands": band },
      blue: { href: `https://e.test/${id}/B02.tif`, type, "raster:bands": band },
      nir: { href: `https://e.test/${id}/B08.tif`, type, "raster:bands": band },
      visual: { href: `https://e.test/${id}/TCI.tif`, type },
    },
  };
}
const TAHOE_BOX = [-122, 37.5, -118, 40.6];
const ALPS_BOX = [4.5, 45.0, 8.0, 47.4];
const TAHOE_ITEMS = [item("T5", TAHOE_BOX, 5), item("T20", TAHOE_BOX, 20), item("T40", TAHOE_BOX, 40)];
const ALPS_ITEMS = [item("A3", ALPS_BOX, 3), item("A12", ALPS_BOX, 12)];

function stacFetch() {
  const calls = [];
  const fetchImpl = (url, init) => new Promise((resolve, reject) => {
    calls.push({
      url, body: JSON.parse(init.body), signal: init.signal,
      respond: (features, numberMatched) => resolve({ ok: true, status: 200, statusText: "OK", json: async () => ({ features, numberMatched }) }),
      fail: reject,
    });
  });
  return { calls, fetchImpl };
}

const GLOBALS = ["document", "window", "location", "ResizeObserver", "requestAnimationFrame", "cancelAnimationFrame", "fetch", "__rgGlue"];
let saved = null;
let page = null;

/** Boot the real page script against fresh fakes. */
async function mount(search = "", { initError = null, gpuBudgetBytes, size } = {}) {
  saved = Object.fromEntries(GLOBALS.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  const dom = buildDom();
  if (size) Object.assign(dom.get("mapWrap").rect, size);
  dom.get("jumpPreset").selectedOptions = [{}];
  const frames = [];
  const resizeObservers = [];
  const net = stacFetch();
  const workers = [];
  Object.assign(globalThis, {
    document: {
      hidden: false,
      getElementById: (id) => dom.get(id) ?? null,
      createElementNS: (_ns, tag) => new FakeElement(tag, {}),
      addEventListener() {},
      removeEventListener() {},
    },
    window: { addEventListener() {} },
    location: { search },
    ResizeObserver: class {
      constructor(cb) { this.cb = cb; }
      observe() { resizeObservers.push(this.cb); }
      disconnect() {}
    },
    requestAnimationFrame: (cb) => frames.push(cb),
    cancelAnimationFrame: (id) => { frames[id - 1] = null; },
    fetch: net.fetchImpl,
    __rgGlue: { createWorker: () => { const w = new FakeWorker(initError); w.gpuBudgetBytes = gpuBudgetBytes; workers.push(w); return w; }, client: null },
  });
  await import(glueModuleUrl());
  await flush();
  const $ = (id) => dom.get(id);
  page = {
    $, dom, net, get worker() { return workers[0]; }, get client() { return globalThis.__rgGlue.client; },
    /** Run every animation-frame callback queued so far (callbacks may queue the next frame). */
    frame() {
      const batch = frames.splice(0);
      for (const cb of batch) cb?.(performance.now());
    },
    resize(width, height) {
      $("mapWrap").rect = { left: 0, top: 0, width, height };
      for (const cb of resizeObservers) cb();
    },
    status: () => $("status").textContent,
    el: $,
    overlayTexts: () => $("gridOverlay").ctx?.texts ?? [],
    set(id, value, event = "input") { $(id).value = String(value); $(id).dispatch(event); },
  };
  return page;
}

/** Mount and let Tahoe discovery finish: one 2-scene render (cloud <= 25%). */
async function boot() {
  const p = await mount();
  assert.equal(p.net.calls.length, 1, "initial refresh queries STAC once");
  p.net.calls[0].respond(TAHOE_ITEMS);
  await flush();
  return p;
}

const sceneUrls = (msg) => msg.scenes.map((s) => s.inputs[0].url.split("/")[3]);

const realSetTimeout = globalThis.setTimeout;
const realClearTimeout = globalThis.clearTimeout;
const activeTimers = new Set();

before(() => {
  globalThis.setTimeout = (fn, delay, ...args) => {
    const id = realSetTimeout((...cbArgs) => {
      activeTimers.delete(id);
      return fn(...cbArgs);
    }, delay, ...args);
    activeTimers.add(id);
    return id;
  };
  globalThis.clearTimeout = (id) => {
    activeTimers.delete(id);
    realClearTimeout(id);
  };
});

after(() => {
  for (const id of activeTimers) realClearTimeout(id);
  activeTimers.clear();
  globalThis.setTimeout = realSetTimeout;
  globalThis.clearTimeout = realClearTimeout;
});

afterEach(async () => {
  if (page) {
    for (const c of page.net.calls) c.respond([]); // settle every search so no timers linger
    await flush();
    page.client?.dispose();
    page = null;
  }
  for (const id of activeTimers) realClearTimeout(id);
  activeTimers.clear();
  for (const [k, d] of Object.entries(saved ?? {})) {
    if (d) Object.defineProperty(globalThis, k, d);
    else delete globalThis[k];
  }
  saved = null;
});

// ---------------------------------------------------------------------------------------------

describe("stac-mosaic.html glue (real page script)", () => {
  test("markup: Max Scenes defaults to viewport fill with explicit caps 2..64; no CSS visibility hack", () => {
    const dom = buildDom();
    assert.deepEqual(dom.get("maxScenes").options, ["auto", "2", "3", "4", "5", "6", "8", "12", "16", "24", "32", "48", "64"]);
    assert.equal(dom.get("maxScenes").value, "auto");
    assert.ok(!SCRIPT.includes("style.visibility"));
  });

  for (const count of [170, 256, 1024]) {
    test(`wide Auto retains ${count} four-zone scenes regardless of last batch cost`, async () => {
      // The fixture extends 24 degrees east of the wide Tahoe camera.
      const p = await mount("?preset=wide", { gpuBudgetBytes: 512 << 20, size: { width: 5600, height: 2200 } });
      const { items } = wideFixture(count);
      for (const call of p.net.calls) call.respond(items);
      await flush();
      assert.equal(p.worker.renders().at(-1).scenes.length, count);
      assert.equal(p.$("crsBadge").textContent.split(" + ").length, 4);
      p.worker.emit({ type: "done", viewportId: p.client.renderId,
        proof: { gpuBytes: 511 << 20, paged: { mappedBytes: 400 << 20 }, pagedLedger: { mapped: 1600 } },
        stats: { bytesBlocks: 0 }, httpGets: 0, headerGets: 0 });
      p.set("maxCloud", 24);
      p.frame();
      await flush();
      assert.equal(p.worker.renders().at(-1).scenes.length, count);
    });
  }

  test("mutating the submitted bounds before setCamera cancels the stale sample", async () => {
    const p = await boot();
    const bounds = [0, 0, 10, 10];
    p.client.render({ ...p.client.lastRenderOpts, bounds });
    const viewportId = p.client.renderId;
    p.worker.emit({ type: "done", viewportId, qid: 1, stats: {} });
    bounds[0] = 1;
    p.client.setCamera(bounds, 512, 384);
    p.worker.emit({ type: "viewportSample", viewportId, qid: 1, sketch: { valid: 2, p2: 1, p98: 2, bins: [] } });
    assert.equal(p.client.sketch, null);
    assert.equal(p.worker.of("cancelViewportStats").at(-1)?.viewportId, viewportId);
  });

  test("instant scalar Overview Auto preserves sampled HUD, precision and timing", async () => {
    const p = await boot();
    const emit = m => p.worker.emit({ viewportId: p.client.renderId, qid: 1, ...m });
    emit({ type: "done", stats: {}, firstPaintMs: 12, elapsedMs: 80 });
    const sketch = { sampleWidth: 2, sampleHeight: 1, valid: 2, invalid: 0, min: 0, max: 1,
      p2: .12345678, p50: .5, p98: .98765432, bins: [] };
    emit({ type: "viewportSample", sketch });
    p.$("autoStretchBtn").onclick();
    const bins = Array(64).fill(0);
    bins[0] = bins[63] = 1;
    emit({ type: "nativeStyled", applied: true, styleMs: .02, gets: 0, uploads: 0, rows: 0, bins });
    assert.deepEqual(p.client.sketch.bins, bins);
    assert.equal(Number(p.$("vmin").value), sketch.p2);
    assert.equal(Number(p.$("vmax").value), sketch.p98);
    assert.equal(p.$("mTime").textContent, "12 / 80 ms");
    assert.match(p.$("statsLine").textContent, /P50 0.5/);
    assert.equal(p.$("autoStretchBtn").disabled, false);
  });

  test("Overview style ack never fabricates counters and failed replay clears the HUD", async () => {
    const p = await boot();
    const viewportId = p.client.renderId;
    const emit = m => p.worker.emit({ viewportId, ...m });
    emit({ type: "done", qid: 1, stats: {}, firstPaintMs: 12, elapsedMs: 80,
      sketch: { valid: 2, p2: 1, p98: 3, bins: [] } });
    assert.equal(p.$("autoStretchBtn").disabled, false);
    let styled = 0;
    p.client.on("styled", () => styled++);
    emit({ type: "nativeStyled", applied: true, replaying: true });
    assert.equal(styled, 0);
    assert.doesNotMatch(p.status(), /undefined|Style updated/);
    emit({ type: "replayStarted" });
    assert.equal(p.$("mTime").textContent, "… / … ms");
    assert.equal(p.client.sketch, null);
    assert.equal(p.$("autoStretchBtn").disabled, true);
    emit({ type: "error", qid: 2, message: "failed replay" });
    assert.match(p.$("statsLine").textContent, /Waiting/);
    assert.equal(p.client.sketch, null);
    assert.equal(p.$("autoStretchBtn").disabled, true);
    emit({ type: "replayStarted" });
    emit({ type: "firstPaint", qid: 3, firstPaintMs: 5 });
    assert.equal(p.$("mTime").textContent, "5 / 0 ms");
  });

  test("same-ID replay clears the sampled HUD and disables Auto until the replacement sample", async () => {
    const p = await boot();
    const viewportId = p.client.renderId;
    const done = { type: "done", viewportId, qid: 1, stats: {} };
    const sample = { type: "viewportSample", viewportId, qid: 1,
      sketch: { sampleWidth: 2, sampleHeight: 1, valid: 2, invalid: 0, min: 1, max: 3, p2: 1, p50: 2, p98: 3, bins: [] } };
    p.worker.emit(done);
    p.worker.emit(sample);
    assert.match(p.$("statsLine").textContent, /P50 2/);
    assert.equal(p.$("autoStretchBtn").disabled, false);
    p.worker.emit({ ...done, qid: 2 });
    p.worker.emit(sample);
    assert.equal(p.client.sketch, null);
    assert.match(p.$("statsLine").textContent, /Waiting/);
    assert.equal(p.$("autoStretchBtn").disabled, true);
    p.worker.emit({ ...sample, qid: 2, sketch: { ...sample.sketch, p50: 2.5 } });
    assert.match(p.$("statsLine").textContent, /P50 2\.5/);
    assert.equal(p.$("autoStretchBtn").disabled, false);
  });

  test("sampled HUD and Auto reject late results during gestures and after replacement", async (t) => {
    const p = await boot();
    fakeTimers(t);
    assert.equal(p.worker.renders().at(-1).viewportStats, "sampled");
    const viewportId = p.client.renderId;
    const done = { type: "done", viewportId, qid: 3, stats: { bytesBlocks: 0 }, httpGets: 0, headerGets: 0 };
    const sample = { type: "viewportSample", viewportId, qid: 3, sketch: {
      sampleWidth: 256, sampleHeight: 128, valid: 100, invalid: 4, min: -1, max: 1,
      p2: -0.25, p50: 0.125, p98: 0.75, bins: [],
    } };
    p.worker.emit(done);
    p.worker.emit({ ...sample, qid: 2 });
    assert.equal(p.client.sketch, null);
    p.worker.emit(sample);
    assert.match(p.$("statsLine").textContent, /Sampled 256×128 · 100 valid .*P50 0.125/);
    assert.equal(p.$("autoStretchBtn").disabled, false);
    p.$("autoStretchBtn").onclick();
    assert.equal(Number(p.$("vmin").value), -0.25);
    assert.equal(Number(p.$("vmax").value), 0.75);

    p.$("mapWrap").dispatch("wheel", { deltaY: -100, clientX: 256, clientY: 192 });
    assert.equal(p.worker.of("cancelViewportStats").length, 1);
    p.worker.emit(sample); // still the same render ID before the camera frame
    assert.equal(p.client.autoStretch(), null);
    assert.equal(p.$("autoStretchBtn").disabled, true);
    assert.match(p.$("statsLine").textContent, /Waiting/);
    p.set("maxCloud", 0);
    p.frame();
    await flush();
    assert.ok(p.client.renderId !== viewportId || p.worker.of("cancel").length);
    p.worker.emit(sample);
    assert.equal(p.client.sketch, null);
  });

  test("paged HUD uses the submitted stack when the mesh plan has no tiles", async () => {
    const p = await boot();
    for (const [type, mapped] of [["progress", 134], ["done", 2322]]) {
      p.worker.emit({ type, viewportId: p.client.renderId, stats: {},
        proof: { visible: 0, pagedLedger: { mapped, resident: mapped + 1 } } });
      p.frame();
      assert.ok(p.$("mTiles").textContent.startsWith(`2 active scenes · ${mapped} mapped pages · ${mapped + 1} resident pages`));
    }
  });

  test("Auto explains when the drawable alone exhausts the GPU budget", async () => {
    const p = await mount("", { gpuBudgetBytes: 32 << 20, size: { width: 4096, height: 1024 } });
    for (const call of p.net.calls) {
      call.respond(TAHOE_ITEMS);
      await flush();
    }
    assert.equal(p.worker.renders().length, 0);
    assert.match(p.status(), /GPU budget too small/);
  });

  test("Auto surfaces budget errors without dropping scenes or retrying", async () => {
    const p = await boot();
    const fail = () => p.worker.emit({ type: "error", viewportId: p.client.renderId,
      message: "Native mosaic unavailable: plan error: no common IFD fits the native GPU budget" });
    fail();
    assert.equal(p.worker.renders().length, 1);
    assert.equal(p.worker.renders().at(-1).scenes.length, 2);
    assert.match(p.$("alert").textContent, /no common IFD/);
  });

  test("HUD separates planned tiles, page occupancy, allocation and actual foreground traffic", async () => {
    const p = await boot();
    const viewportId = p.client.renderId;
    const proof = {
      visible: 646, paged: { usedPages: 0, residentBytes: 3 << 20, mappedBytes: 2 << 20 },
      pagedLedger: { resident: 12, mapped: 8 }, gpuBytes: 511 << 20, gpuBudgetBytes: 512 << 20,
      l2Hits: 9, l2BytesServed: 4096,
    };
    p.worker.emit({ type: "progress", viewportId, proof, httpGets: 5, headerGets: 2, bytesIn: 0 });
    p.frame();
    assert.equal(p.$("mTiles").textContent, "646 planned tiles · 8 mapped pages · 12 resident pages (3.00 MiB) · 511.00 MiB allocated / 512.00 MiB budget");
    assert.equal(p.$("mGets").textContent, "5 GETs · 2 header · 3 payload · session L2: 9 hits (4.0 KiB)");
    assert.equal(p.$("buildInfo").textContent, `Build local · render ${viewportId}`);
    p.worker.emit({ type: "done", viewportId, proof, httpGets: 2, headerGets: 2,
      stats: { bytesMeta: 512, bytesBlocks: 0, httpBlockFetches: 0 } });
    assert.match(p.status(), /512 B metadata · 2 foreground GETs/);
    assert.match(p.$("mGets").textContent, /^2 GETs · 2 header · 0 payload/);
    assert.doesNotMatch(p.status(), /warm|resident/i);
  });

  test("initial refresh renders once; stale done is ignored; done updates the HUD", async () => {
    const p = await mount();
    assert.equal(p.$("queryBtn").disabled, true);
    assert.match(p.$("sceneList").innerHTML, /Searching Earth Search/);
    assert.equal(p.worker.of("init").length, 1);
    assert.equal(p.worker.renders().length, 0, "nothing renders before discovery");
    assert.equal(p.worker.of("cancel").length, 0, "the pre-init blank posts nothing");
    assert.equal(p.net.calls[0].body.query["eo:cloud_cover"].lte, 25, "Auto pushes the slider cap to the first page");
    p.net.calls[0].respond(TAHOE_ITEMS);
    await flush();

    const renders = p.worker.renders();
    assert.equal(renders.length, 1, "the ready-time refresh joined the search; one render");
    assert.deepEqual(sceneUrls(renders[0]), ["T20", "T5"]); // painter order: best on top
    assert.equal(renders[0].mesh, false);
    assert.equal(renders[0].viewportId, p.client.renderId);
    assert.equal(p.$("queryBtn").disabled, false);
    assert.match(p.status(), /^Streaming 2-scene mosaic \(EPSG:32610\)/);
    assert.equal((p.$("sceneList").innerHTML.match(/scene-item/g) ?? []).length, 2);
    assert.equal(p.$("sceneList").classList.contains("stale"), false);
    assert.equal(p.$("mStac").textContent, "1 req · 0 hit · 1 shared", "the ready-time refresh joined the search");

    const stats = { httpBlockFetches: 7, bytesBlocks: 4096, blocksFetched: 9, unitsEmitted: 3 };
    p.worker.emit({ type: "done", viewportId: p.client.renderId - 1, stats, firstEmitMs: 1, elapsedMs: 2 });
    assert.match(p.status(), /^Streaming/, "a superseded viewport's done is ignored");
    p.worker.emit({ type: "done", viewportId: p.client.renderId, stats, httpGets: 4, headerGets: 2, firstEmitMs: 5, firstPaintMs: 12, elapsedMs: 80 });
    assert.equal(p.status(), "Done — 4.0 KiB block data · — metadata · 4 foreground GETs");
    assert.equal(p.$("mTime").textContent, "12 / 80 ms");
  });

  test("sticky holds the cleaner scene below across two pans and Re-rank applies the sort locally", async () => {
    const p = await boot();
    const status = p.$("stackStatus"), button = p.$("rerankBtn"), list = p.$("sceneList");
    assert.equal(p.$("stickyStack").checked, true);
    assert.equal(button.disabled, true, "the current order already matches the sort");
    assert.equal(status.getAttribute("aria-live"), "polite");
    assert.equal(button.getAttribute("aria-describedby"), status.id);
    p.$("queryBtn").dispatch("click");
    const matches = [...TAHOE_ITEMS, item("T4.9", TAHOE_BOX, 4.9)];
    p.net.calls[1].respond(matches, matches.length);
    await flush();
    assert.deepEqual(sceneUrls(p.worker.renders().at(-1)), ["T4.9", "T20", "T5"]);
    assert.equal(status.textContent, "Sticky · 2 kept · 1 new beneath · 1 better-ranked held below");
    assert.equal(button.disabled, false);
    assert.ok(button.classList.contains("suggested"));
    assert.equal((list.innerHTML.match(/>pinned</g) ?? []).length, 2);
    assert.match(list.innerHTML, />new</);

    const wrap = p.$("mapWrap");
    for (let i = 0; i < 2; i++) {
      const before = p.client.lastRenderOpts.bounds;
      wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 650, clientY: 270 });
      wrap.dispatch("pointermove", { pointerId: 1, clientX: 646, clientY: 270 });
      wrap.dispatch("pointerup", { pointerId: 1 });
      p.frame();
      await new Promise(resolve => setTimeout(resolve, 5));
      await flush();
      assert.notDeepEqual(p.client.lastRenderOpts.bounds, before);
      assert.equal(status.textContent, "Sticky · 3 kept · 1 better-ranked held below");
      assert.equal((list.innerHTML.match(/>pinned</g) ?? []).length, 3);
      assert.equal(button.disabled, false);
      assert.ok(button.classList.contains("suggested"));
    }
    button.dispatch("click");
    await flush();
    assert.deepEqual(sceneUrls(p.worker.renders().at(-1)), ["T20", "T5", "T4.9"]);
    assert.equal(status.textContent, "Ranked");
    assert.equal(button.disabled, true);
    assert.equal(button.classList.contains("suggested"), false);
    assert.equal(p.net.calls.length, 2);
    assert.match(p.$("mCells").textContent, /^[1-9]\d* reused · 0 queried$/);
    assert.match(p.$("mCellsTotal").textContent, /^Session · [1-9]\d* saved$/);
  });

  test("switching sticky off releases the stack and disables Re-rank", async () => {
    const p = await boot();
    const toggle = p.$("stickyStack"), button = p.$("rerankBtn");
    p.$("queryBtn").dispatch("click");
    p.net.calls[1].respond([...TAHOE_ITEMS, item("T4", TAHOE_BOX, 4)]);
    await flush();
    assert.equal(button.disabled, false);
    toggle.checked = false;
    toggle.dispatch("change");
    await flush();
    assert.deepEqual(sceneUrls(p.worker.renders().at(-1)), ["T20", "T5", "T4"]);
    assert.equal(button.disabled, true);
    assert.equal(p.$("stackStatus").textContent, "Ranked");
    assert.doesNotMatch(p.$("sceneList").innerHTML, /stack-marker/);
    toggle.checked = true;
    toggle.dispatch("change");
    await flush();
    assert.equal(button.disabled, true, "turning sticky back on preserves the freshly ranked order");
    p.set("maxCloud", 4);
    p.frame();
    await flush();
    assert.equal(button.disabled, true, "one scene has no alternative order");
  });

  test("tile cards distinguish exact reuse from hidden tiles and count each viewport once", async () => {
    const p = await boot();
    const proof = { visible: 9, resident: 12, gpuBytes: 1024, residentCoveredTilesSkipped: 6, residentHiddenTiles: 2 };
    const view = (viewportId, counts) => p.worker.emit({ type: "nativeView", viewportId, proof: counts });
    view(p.client.renderId, proof);
    p.worker.emit({ type: "done", viewportId: p.client.renderId, proof, stats: {
      httpBlockFetches: 0, bytesBlocks: 0, blocksFetched: 0, unitsEmitted: 0 }, elapsedMs: 12 });
    view(p.client.renderId - 1, { ...proof, residentCoveredTilesSkipped: 20 });
    assert.equal(p.$("mSkipped").textContent, "4 reused · 2 hidden");
    assert.equal(p.$("mSkippedTotal").textContent, "Session · 6 skipped");
    p.set("maxCloud", 10);
    p.frame();
    await flush();
    view(p.client.renderId, { ...proof, residentCoveredTilesSkipped: 5, residentHiddenTiles: 1 });
    assert.equal(p.$("mSkipped").textContent, "4 reused · 1 hidden");
    assert.equal(p.$("mSkippedTotal").textContent, "Session · 11 skipped");
  });

  test("slider changes coalesce to one render per frame, latest wins", async () => {
    const p = await boot();
    for (const v of [10, 30, 8]) p.set("maxCloud", v);
    assert.equal(p.$("maxCloudVal").textContent, "8%");
    assert.equal(p.worker.renders().length, 1, "nothing posts before the frame");
    p.frame();
    await flush();
    assert.equal(p.worker.renders().length, 2);
    assert.deepEqual(sceneUrls(p.worker.renders()[1]), ["T5"]);
    assert.equal(p.net.calls.length, 1, "the slider filters the cache without re-querying");
    // Back to the original value: a real change again, but repeating it is deduplicated.
    p.set("maxCloud", 25);
    p.frame();
    p.set("maxCloud", 25);
    p.frame();
    await flush();
    assert.equal(p.worker.renders().length, 3);
  });

  test("a zero-scene result blanks the frame via cancel({ clear: true }) and clears labels", async () => {
    const p = await boot();
    p.$("showMesh").checked = true;
    p.$("showMesh").dispatch("change");
    p.worker.emit({ type: "manifestLabels", labels: [{ key: "T5/0/0", x: p.client.lastRenderOpts.bounds[0] + 2000, y: p.client.lastRenderOpts.bounds[3] - 2000, rows: 4, h: 8 }] });
    p.frame();
    assert.equal(p.overlayTexts().length, 1);

    p.set("maxCloud", 0);
    p.frame();
    await flush();
    assert.deepEqual(p.worker.of("cancel"), [{ type: "cancel", clear: true }]);
    assert.equal(p.worker.renders().length, 1);
    assert.match(p.status(), /^0 visible scenes match/);
    assert.match(p.$("sceneList").innerHTML, /No matching Sentinel-2 scenes/);
    p.frame();
    assert.deepEqual(p.overlayTexts(), [], "label overlay cleared");
    assert.equal(p.$("mGets").textContent, "—");
    assert.equal(p.$("mapCanvas").style.visibility, undefined);

    // The worker's reply and late events of the blanked render change nothing.
    p.worker.emit({ type: "manifestLabels", labels: [] });
    p.worker.emit({ type: "cancelled", cleared: true });
    p.worker.emit({ type: "progress", fragsEmitted: 3, bytesIn: 10, httpGets: 1, firstEmitMs: 1, elapsedMs: 2 });
    p.worker.emit({ type: "done", viewportId: p.client.renderId, stats: { httpBlockFetches: 1, bytesBlocks: 1, blocksFetched: 1 }, firstEmitMs: 1, elapsedMs: 2 });
    p.frame();
    assert.match(p.status(), /^0 visible scenes match/);
    // A style edit on a blank frame posts nothing.
    p.set("vmax", 0.9);
    assert.equal(p.worker.of("nativeStyle").length, 0);

    // Matching scenes again: the same mosaic re-posts (the blank dropped the dedup key).
    p.set("maxCloud", 25);
    p.frame();
    await flush();
    assert.equal(p.worker.renders().length, 2);
    assert.match(p.status(), /^Streaming 2-scene mosaic/);
    assert.equal(p.worker.of("cancel").length, 1);
  });

  test("invalid vmin/vmax post no style and show an invalid cue", async () => {
    const p = await boot();
    const vmin = p.$("vmin"), vmax = p.$("vmax");
    p.set("vmin", "");
    assert.equal(p.worker.of("nativeStyle").length, 0);
    assert.equal(vmin.getAttribute("aria-invalid"), "true");
    assert.ok(vmin.classList.contains("invalid"));
    assert.match(p.el("styleError").textContent, /Enter numbers for vmin and vmax/);
    assert.equal(p.el("styleError").hidden, false, "visible text, not just a tooltip");
    assert.equal(vmin.getAttribute("aria-describedby"), "styleError");
    assert.equal(vmax.getAttribute("aria-invalid"), null, "only the empty field is flagged");

    p.set("vmin", 2); // > vmax
    assert.equal(p.worker.of("nativeStyle").length, 0);
    assert.equal(vmin.getAttribute("aria-invalid"), "true");
    assert.equal(vmax.getAttribute("aria-invalid"), "true");
    assert.match(p.el("styleError").textContent, /vmax must be greater than vmin/);

    // A ramp change is real even while the stretch is invalid: it keeps the last valid stretch.
    p.set("ramp", 2, "change");
    assert.deepEqual(p.worker.of("nativeStyle").map((m) => [m.style.rampKind, m.style.vmin, m.style.vmax]), [[2, -0.25, 0.75]]);

    p.set("vmin", 0.1);
    assert.equal(p.worker.of("nativeStyle").length, 2);
    assert.equal(p.worker.of("nativeStyle")[1].style.vmin, 0.1);
    assert.equal(vmin.getAttribute("aria-invalid"), null);
    assert.equal(vmin.title, "");
    assert.ok(!vmax.classList.contains("invalid"));
    p.set("vmin", 0.1); // unchanged: no restyle
    assert.equal(p.worker.of("nativeStyle").length, 2);
  });

  test("query button ends enabled after an A/B/A preset race; late answers are ignored", async () => {
    const p = await boot();
    const jump = (key) => p.set("jumpPreset", key, "change");
    jump("alps");
    assert.equal(p.$("queryBtn").disabled, true);
    assert.match(p.$("sceneList").innerHTML, /Searching Earth Search/, "the Tahoe list is not shown for the Alps");
    assert.deepEqual(p.worker.of("cancel"), [{ type: "cancel", clear: true }], "the off-screen render is blanked");
    jump("fuji");
    jump("alps");
    await flush();
    assert.equal(p.net.calls.length, 4);
    assert.equal(p.net.calls[1].signal.aborted, true, "first Alps search abandoned");
    assert.equal(p.net.calls[2].signal.aborted, true, "Fuji search abandoned");
    assert.equal(p.$("queryBtn").disabled, true);

    p.net.calls[3].respond(ALPS_ITEMS);
    await flush();
    assert.equal(p.$("queryBtn").disabled, false);
    const last = p.worker.renders().at(-1);
    assert.deepEqual(sceneUrls(last), ["A12", "A3"]);
    assert.match(p.status(), /^Streaming 2-scene mosaic/);
    assert.match(p.$("sceneList").innerHTML, /A3/);
    assert.equal(p.$("sceneList").classList.contains("stale"), false);

    // The abandoned searches answer late: nothing renders, the button stays enabled.
    p.net.calls[1].respond(ALPS_ITEMS);
    p.net.calls[2].respond([]);
    await flush();
    assert.equal(p.worker.renders().at(-1), last);
    assert.equal(p.$("queryBtn").disabled, false);
  });

  test("a search that finds nothing new still settles the status and the stale list", async () => {
    const p = await boot();
    p.$("queryBtn").dispatch("click");
    assert.equal(p.$("queryBtn").disabled, true);
    assert.match(p.status(), /Showing 2 cached scene\(s\) · querying STAC/);
    assert.ok(p.$("sceneList").classList.contains("stale"), "list marked stale while searching");
    assert.match(p.$("stackSummary").textContent, /updating…/);
    p.net.calls[1].respond(TAHOE_ITEMS);
    await flush();
    assert.equal(p.worker.renders().length, 1, "identical result: render deduplicated");
    assert.match(p.status(), /STAC search done: no new scenes for this view/);
    assert.doesNotMatch(p.status(), /querying/);
    assert.equal(p.$("sceneList").classList.contains("stale"), false);
    assert.doesNotMatch(p.$("stackSummary").textContent, /updating/);
    assert.equal(p.$("queryBtn").disabled, false);
  });

  test("mesh toggle keeps the render key; dense tile labels are decluttered", async () => {
    const p = await boot();
    p.$("showMesh").checked = false;
    p.$("showMesh").dispatch("change");
    assert.deepEqual(p.worker.of("mesh"), [{ type: "mesh", enabled: false }]);
    p.$("exprInput").dispatch("keydown", { key: "Enter" });
    assert.equal(p.worker.renders().length, 1, "same view with the live mesh state is deduplicated");

    p.$("showMesh").checked = true;
    p.$("showMesh").dispatch("change");
    const [x0, , , y1] = p.client.lastRenderOpts.bounds;
    const labels = [];
    for (let i = 0; i < 2000; i++) labels.push({ key: `t${i}`, x: x0 + (i % 50) * 2000, y: y1 - Math.floor(i / 50) * 1000, rows: 1, h: 8 });
    p.worker.emit({ type: "manifestLabels", labels });
    p.frame();
    const texts = p.overlayTexts();
    assert.ok(texts.length > 5 && texts.length <= 81, `${texts.length} labels drawn`);
    assert.match(texts.at(-1), /more tile labels hidden/);
  });

  function fakeTimers(t) {
    let nextId = 1;
    const pending = new Map();
    t.mock.method(globalThis, "setTimeout", (fn, delay = 0) => {
      const id = nextId++;
      pending.set(id, { fn, delay });
      return id;
    });
    t.mock.method(globalThis, "clearTimeout", (id) => {
      pending.delete(id);
    });
    return {
      get count() { return pending.size; },
      delays: () => [...pending.values()].map((e) => e.delay),
      runAll() {
        const batch = [...pending.entries()];
        pending.clear();
        for (const [, { fn }] of batch) fn();
      },
    };
  }

  async function bootSingle() {
    const p = await mount("?frames=single");
    p.net.calls[0].respond(TAHOE_ITEMS);
    await flush();
    const bounds = p.worker.renders()[0].bounds;
    const painted = (b) => p.worker.emit({ type: "manifestLabels", bounds: b, labels: [] });
    painted(bounds);
    p.frame();
    return { p, bounds, painted, canvas: p.$("mapCanvas"), wrap: p.$("mapWrap"), cameras: () => p.worker.of("camera") };
  }

  test("single viewport moves the painted canvas, refills exposed edges, and synchronizes re-anchoring to rAF", async (t) => {
    const { p, painted, canvas, wrap, cameras } = await bootSingle();
    assert.equal(p.worker.of("init")[0].singleViewport, true);
    const before = cameras().length;
    fakeTimers(t);
    wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 600, clientY: 300 });
    const drag = (clientX) => {
      wrap.dispatch("pointermove", { pointerId: 1, clientX, clientY: 300 });
      p.frame();
    };
    drag(536);
    assert.equal(canvas.style.transform, "translate(-6.25%, 0%) scale(1, 1)");
    drag(472);
    assert.equal(canvas.style.transform, "translate(-12.5%, 0%) scale(1, 1)");
    assert.equal(cameras().length, before);
    drag(344);
    assert.equal(cameras().length, before + 1);
    const refill = cameras().at(-1).bounds;
    drag(280);
    const beforeFrameTransform = canvas.style.transform;
    painted(refill);
    assert.equal(canvas.style.transform, beforeFrameTransform, "re-anchoring waits for rAF");
    p.frame();
    assert.equal(canvas.style.transform, "translate(-6.25%, 0%) scale(1, 1)");
    painted(cameras().at(-1).bounds);
    assert.equal(canvas.style.transform, "translate(-6.25%, 0%) scale(1, 1)", "clearing transform waits for rAF");
    p.frame();
    assert.equal(canvas.style.transform, "");
  });

  test("single viewport gesture settlement re-syncs camera, including returning to original bounds during pending refill", async (t) => {
    const { p, bounds: initialBounds, painted, canvas, wrap, cameras } = await bootSingle();
    const timers = fakeTimers(t);

    // Short drag within CSS budget (< 15%): no camera posted during drag, settlement syncs camera.
    const beforeShort = cameras().length;
    wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 600, clientY: 300 });
    wrap.dispatch("pointermove", { pointerId: 1, clientX: 536, clientY: 300 });
    p.frame();
    assert.equal(cameras().length, beforeShort);
    assert.equal(canvas.style.transform, "translate(-6.25%, 0%) scale(1, 1)");
    wrap.dispatch("pointerup", { pointerId: 1 });
    p.frame();
    assert.equal(cameras().length, beforeShort, "pointerup schedules 0ms settle before sending camera");
    assert.deepEqual(timers.delays(), [0]);
    timers.runAll();
    await flush();
    assert.equal(cameras().length, beforeShort + 1, "settlement sends final camera to worker");
    const settledBounds = cameras().at(-1).bounds;
    assert.notDeepEqual(settledBounds, initialBounds);
    painted(settledBounds);
    p.frame();
    assert.equal(canvas.style.transform, "");

    // Drag past 15% to trigger a refill, then drag back to settledBounds BEFORE the refill paints.
    const beforeReturn = cameras().length;
    wrap.dispatch("pointerdown", { pointerId: 2, button: 0, clientX: 600, clientY: 300 });
    wrap.dispatch("pointermove", { pointerId: 2, clientX: 344, clientY: 300 });
    p.frame();
    assert.equal(cameras().length, beforeReturn + 1, "large drag triggers refill camera");
    const pendingRefill = cameras().at(-1).bounds;
    // Return to exact starting point before pendingRefill arrives.
    wrap.dispatch("pointermove", { pointerId: 2, clientX: 600, clientY: 300 });
    p.frame();
    assert.equal(canvas.style.transform, "", "returned to currently painted bounds");
    assert.equal(cameras().length, beforeReturn + 1, "CSS budget suppresses immediate camera on return");
    wrap.dispatch("pointerup", { pointerId: 2 });
    p.frame();
    timers.runAll();
    await flush();
    assert.equal(cameras().length, beforeReturn + 2, "settlement re-syncs original bounds over pending refill");
    assert.deepEqual(cameras().at(-1).bounds, settledBounds);

    // Worker paints intermediate refill, then paints the settled original bounds.
    painted(pendingRefill);
    p.frame();
    assert.notEqual(canvas.style.transform, "", "intermediate refill shifts relative to returned camera");
    painted(settledBounds);
    p.frame();
    assert.equal(canvas.style.transform, "", "settled paint re-anchors to identity");
  });

  test("single viewport handles pointer-anchored wheel zoom and zoom buttons", async (t) => {
    const { p, painted, canvas, wrap, cameras } = await bootSingle();
    const timers = fakeTimers(t);

    // Small wheel zoom-in anchored at (256, 192) (top-left quadrant, off-center): within CSS budget.
    const beforeWheel = cameras().length;
    wrap.dispatch("wheel", { deltaY: -100, clientX: 256, clientY: 192 });
    p.frame();
    assert.equal(cameras().length, beforeWheel, "small wheel zoom stays within CSS budget");
    assert.equal(p.worker.of("cancelViewportStats").length, 1, "CSS-only camera movement cancels analytics");
    const m = /^translate\(([-\d.]+)%, ([-\d.]+)%\) scale\(([-\d.]+), ([-\d.]+)\)$/.exec(canvas.style.transform);
    assert.ok(m, `expected translate+scale transform, got ${canvas.style.transform}`);
    const [, dx, dy, sx, sy] = m.map(Number);
    assert.ok(sx > 1 && sx < 2 && Math.abs(sx - sy) < 1e-6, "uniform zoom-in scale");
    // Pointer at (25% width, 25% height): dx = 25% * (1 - sx), dy = 25% * (1 - sy).
    assert.ok(Math.abs(dx - 25 * (1 - sx)) < 1e-4, `pointer-anchored dx=${dx}, expected ${25 * (1 - sx)}`);
    assert.ok(Math.abs(dy - 25 * (1 - sy)) < 1e-4, `pointer-anchored dy=${dy}, expected ${25 * (1 - sy)}`);

    // Settlement timer re-syncs wheel zoom.
    assert.deepEqual(timers.delays(), [140]);
    timers.runAll();
    await flush();
    assert.equal(cameras().length, beforeWheel + 1);
    painted(cameras().at(-1).bounds);
    p.frame();
    assert.equal(canvas.style.transform, "");

    // Single zoomIn button click: scale 1.6 (< 2), centered (-30%, -30%), no immediate camera.
    const beforeBtn = cameras().length;
    p.$("zoomIn").dispatch("click");
    p.frame();
    assert.equal(cameras().length, beforeBtn);
    const mIn = /^translate\(([-\d.]+)%, ([-\d.]+)%\) scale\(([-\d.]+), ([-\d.]+)\)$/.exec(canvas.style.transform);
    assert.ok(mIn);
    assert.ok(Math.abs(Number(mIn[1]) - -30) < 1e-4);
    assert.ok(Math.abs(Number(mIn[3]) - 1.6) < 1e-4);
    assert.deepEqual(timers.delays(), [0]);

    // Second rapid zoomIn click pushes scale to 2.56 (>= 2), triggering an immediate camera refill.
    p.$("zoomIn").dispatch("click");
    p.frame();
    assert.equal(cameras().length, beforeBtn + 1, "scale >= 2 triggers immediate refill");
    painted(cameras().at(-1).bounds);
    p.frame();
    assert.equal(canvas.style.transform, "");

    // zoomOut shrinks to 0.625 (exposes 18.75% >= 15% per edge), triggering an immediate camera refill.
    const beforeOut = cameras().length;
    p.$("zoomOut").dispatch("click");
    p.frame();
    assert.equal(cameras().length, beforeOut + 1, "zoomOut exposing >= 15% triggers immediate refill");
    painted(cameras().at(-1).bounds);
    p.frame();
    assert.equal(canvas.style.transform, "");
  });

  test("rapid zoomIn click cancels pending 0 ms refresh timer before next rAF", async (t) => {
    const { p, cameras } = await bootSingle();
    const timers = fakeTimers(t);

    const before = cameras().length;
    const rendersBefore = p.worker.renders().length;
    p.$("zoomIn").dispatch("click");
    p.frame();
    assert.deepEqual(timers.delays(), [0], "first click schedules a 0 ms refresh timer");

    // Second click arrives before the 0 ms timer fires: must cancel the stale timer immediately.
    p.$("zoomIn").dispatch("click");
    assert.deepEqual(timers.delays(), [], "second click clears pending timer before next rAF");
    timers.runAll();
    await flush();
    assert.equal(cameras().length, before, "cancelled timer must not push a premature camera");
    assert.equal(p.worker.renders().length, rendersBefore, "cancelled timer must not trigger a premature render");

    // Next rAF pushes the double-zoomed camera (scale 2.56 >= 2) and schedules a fresh 0 ms refresh.
    p.frame();
    assert.equal(cameras().length, before + 1);
    assert.deepEqual(timers.delays(), [0]);
    timers.runAll();
    await flush();
    assert.ok(p.worker.renders().length > rendersBefore, "settled double-zoom renders once");
  });

  test("single viewport transforms on small resize, refills on large resize, and re-anchors on paint", async (t) => {
    const { p, painted, canvas, cameras } = await bootSingle();
    const timers = fakeTimers(t);

    // Small width increase (1024 -> 1100): exposes ~3.45% per side (< 15%), CSS-only until settle.
    const beforeSmall = cameras().length;
    p.resize(1100, 768);
    p.frame();
    assert.equal(cameras().length, beforeSmall, "small resize stays within CSS budget");
    assert.match(canvas.style.transform, /^translate\(/);
    assert.deepEqual(timers.delays(), [140]);
    timers.runAll();
    await flush();
    assert.equal(cameras().length, beforeSmall + 1);
    assert.equal(cameras().at(-1).width, 1100);
    assert.equal(cameras().at(-1).height, 768);
    painted(cameras().at(-1).bounds);
    p.frame();
    assert.equal(canvas.style.transform, "");

    // Large vertical shrink (768 -> 384): sy = 2 (>= 2) triggers immediate camera refill.
    const beforeShrink = cameras().length;
    p.resize(1100, 384);
    p.frame();
    assert.equal(cameras().length, beforeShrink + 1, "vertical scale >= 2 triggers immediate refill");
    assert.equal(cameras().at(-1).width, 1100);
    assert.equal(cameras().at(-1).height, 384);
    painted(cameras().at(-1).bounds);
    p.frame();
    assert.equal(canvas.style.transform, "");
  });

  test("single viewport holds transform across preset jumps and clearFrame until replacement or cleared pixels paint", async (t) => {
    const { p, bounds: tahoePresetBounds, painted, canvas, wrap, cameras } = await bootSingle();
    fakeTimers(t);

    // 1. Same-region Reset after a refill: transform re-projects instead of clearing prematurely.
    wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 600, clientY: 300 });
    wrap.dispatch("pointermove", { pointerId: 1, clientX: 344, clientY: 300 });
    p.frame();
    const refillBounds = cameras().at(-1).bounds;
    wrap.dispatch("pointerup", { pointerId: 1 });
    p.frame();
    painted(refillBounds);
    p.frame();
    assert.equal(canvas.style.transform, "");

    const beforeReset = cameras().length;
    p.$("resetBtn").dispatch("click");
    assert.equal(cameras().length, beforeReset + 1);
    assert.deepEqual(cameras().at(-1).bounds, tahoePresetBounds);
    assert.equal(canvas.style.transform, "translate(25%, 0%) scale(1, 1)", "Reset holds re-projected transform until new frame paints");
    painted(tahoePresetBounds);
    assert.equal(canvas.style.transform, "translate(25%, 0%) scale(1, 1)", "transform waits for rAF");
    p.frame();
    assert.equal(canvas.style.transform, "");

    // 2. Cross-region jump to uncached Alps: old canvas moves off-screen and clears only after worker blank paints.
    p.set("jumpPreset", "alps", "change");
    assert.deepEqual(p.worker.of("cancel"), [{ type: "cancel", clear: true }]);
    assert.notEqual(canvas.style.transform, "", "old Tahoe canvas does not snap to (0,0) before worker clears");
    p.worker.emit({ type: "manifestLabels", labels: [], cleared: true });
    assert.notEqual(canvas.style.transform, "", "clear transform waits for rAF");
    p.frame();
    assert.equal(canvas.style.transform, "", "cleared frame resets transform on rAF");

    // Alps STAC resolves and renders.
    p.net.calls.at(-1).respond(ALPS_ITEMS);
    await flush();
    const alpsBounds = p.worker.renders().at(-1).bounds;
    painted(alpsBounds);
    p.frame();
    assert.equal(canvas.style.transform, "");

    // 3. Zero-scene clearFrame() after dragging Alps, then re-render cycle.
    wrap.dispatch("pointerdown", { pointerId: 2, button: 0, clientX: 600, clientY: 300 });
    wrap.dispatch("pointermove", { pointerId: 2, clientX: 536, clientY: 300 });
    p.frame();
    assert.equal(canvas.style.transform, "translate(-6.25%, 0%) scale(1, 1)");
    wrap.dispatch("pointerup", { pointerId: 2 });
    p.frame();

    p.set("maxCloud", 0);
    p.frame();
    await flush();
    assert.equal(p.worker.of("cancel").length, 2);
    assert.equal(canvas.style.transform, "translate(-6.25%, 0%) scale(1, 1)", "clearFrame holds transform until worker clears");
    p.worker.emit({ type: "manifestLabels", labels: [], cleared: true });
    p.frame();
    assert.equal(canvas.style.transform, "");

    // Re-enable scenes and re-render: new painted bounds restore single-viewport dragging.
    p.set("maxCloud", 25);
    p.frame();
    await flush();
    const rerenderBounds = p.worker.renders().at(-1).bounds;
    painted(rerenderBounds);
    p.frame();
    assert.equal(canvas.style.transform, "");
    wrap.dispatch("pointerdown", { pointerId: 3, button: 0, clientX: 600, clientY: 300 });
    wrap.dispatch("pointermove", { pointerId: 3, clientX: 536, clientY: 300 });
    p.frame();
    assert.equal(canvas.style.transform, "translate(-6.25%, 0%) scale(1, 1)");
  });

  test("single viewport processes late cleared acknowledgement even after replacement render submits", async (t) => {
    const { p, painted, canvas, cameras } = await bootSingle();
    fakeTimers(t);

    // Jump to uncached Alps: sends cancel({ clear: true }) and moves Tahoe off-screen.
    p.set("jumpPreset", "alps", "change");
    assert.deepEqual(p.worker.of("cancel"), [{ type: "cancel", clear: true }]);
    assert.notEqual(canvas.style.transform, "");

    // STAC resolves and submits the Alps replacement render BEFORE the worker's cleared: true arrives.
    p.net.calls.at(-1).respond(ALPS_ITEMS);
    await flush();
    const alpsBounds = p.worker.renders().at(-1).bounds;
    assert.notEqual(canvas.style.transform, "", "stale transform still present before worker blank paints");

    // Worker's cleared: true arrives after frameCleared became false: must still clear on rAF.
    p.worker.emit({ type: "manifestLabels", labels: [], cleared: true });
    assert.notEqual(canvas.style.transform, "", "clear transform waits for rAF");
    p.frame();
    assert.equal(canvas.style.transform, "", "late cleared acknowledgement resets stale transform on rAF");

    // Replacement Alps paint arrives and re-anchors cleanly.
    painted(alpsBounds);
    p.frame();
    assert.equal(canvas.style.transform, "");
    assert.deepEqual(cameras().at(-1).bounds, alpsBounds);
  });

  test("single viewport jumpToPreset does not consume pending refill bounds before rAF", async (t) => {
    const { p, bounds: tahoePresetBounds, painted, canvas, wrap, cameras } = await bootSingle();
    fakeTimers(t);

    // Drag past 15% to trigger a refill; worker posts refill bounds, pending next rAF.
    wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 600, clientY: 300 });
    wrap.dispatch("pointermove", { pointerId: 1, clientX: 344, clientY: 300 });
    p.frame();
    const refillBounds = cameras().at(-1).bounds;
    wrap.dispatch("pointerup", { pointerId: 1 });
    p.frame();
    painted(refillBounds); // queued in pendingPaintedBounds; rAF has not run yet

    // Click Reset synchronously before rAF: must project against currently presented tahoePresetBounds,
    // leaving pendingPaintedBounds (refillBounds) unconsumed until rAF.
    p.$("resetBtn").dispatch("click");
    assert.equal(canvas.style.transform, "", "synchronous Reset uses currently presented bounds, not pending refill");

    // Next rAF consumes the pending refill bounds and aligns the refill frame to the Reset camera.
    p.frame();
    assert.equal(canvas.style.transform, "translate(25%, 0%) scale(1, 1)", "pending refill is consumed on rAF");

    // Replacement Reset frame paints and clears transform on rAF.
    painted(tahoePresetBounds);
    p.frame();
    assert.equal(canvas.style.transform, "");
  });

  test("issue #125: uncached STAC search keeps the rendered frame when camera bounds overlap", async () => {
    const p = await boot();
    assert.equal(p.worker.renders().length, 1, "initial render posted");
    const clearsBefore = p.worker.of("cancel").filter((m) => m.clear).length;

    // Click zoomOut once: new bounds overlap the previous rendered bounds even if STAC isn't cached.
    p.$("zoomOut").dispatch("click");
    await flush(6);
    const clearsAfterOverlap = p.worker.of("cancel").filter((m) => m.clear).length;
    assert.equal(clearsAfterOverlap, clearsBefore, "overlapping uncached search must not blank the frame");

    // Jump to Alps preset (zero overlap with Lake Tahoe): MUST blank the frame.
    p.$("jumpPreset").value = "alps";
    p.$("jumpPreset").dispatch("change");
    await flush(6);
    const clearsAfterDisjoint = p.worker.of("cancel").filter((m) => m.clear).length;
    assert.ok(clearsAfterDisjoint > clearsBefore, "disjoint uncached search must blank the frame");
  });

  test("rejected formula leaves pixel-series mosaic snapshot bound to previously accepted render", async () => {
    const p = await mount();
    const datedItems = [
      { ...item("S1", TAHOE_BOX, 5), properties: { ...item("S1", TAHOE_BOX, 5).properties, datetime: "2026-07-01T18:50:00Z" } },
      { ...item("S2", TAHOE_BOX, 20), properties: { ...item("S2", TAHOE_BOX, 20).properties, datetime: "2026-07-15T18:50:00Z" } },
      { ...item("S3", TAHOE_BOX, 40), properties: { ...item("S3", TAHOE_BOX, 40).properties, datetime: "2026-08-10T18:50:00Z" } },
    ];
    p.net.calls[0].respond(datedItems);
    await flush(6);
    assert.equal(p.worker.renders().length, 1, "initial 2-scene Tahoe render accepted (cloud <= 25%)");
    const acceptedRender = p.worker.renders()[0];
    assert.equal(acceptedRender.scenes.length, 2);

    // Enter a broken formula and change maxCloud so a 3-scene mosaic is built on BOTH scheduled
    // (slider) and direct (Enter) paths — both must fail formula validation without overwriting
    // the accepted mosaic snapshot.
    p.$("exprInput").value = "unknown_band + 1";
    p.set("maxCloud", 50, "input");
    p.frame();
    await flush();
    assert.equal(p.worker.renders().length, 1, "scheduled render with invalid formula did not post");
    assert.match(p.status(), /Formula error/);

    // Direct submit via Enter on the broken formula.
    p.$("exprInput").dispatch("keydown", { key: "Enter" });
    await flush();
    assert.equal(p.worker.renders().length, 1, "direct render with invalid formula did not post");

    // Click the map to trigger inspectTimeline: must use the previously accepted 2-scene mosaic's
    // acquisition dates (2026-07-01 and 2026-07-15), NOT the rejected 3-scene mosaic (2026-08-10).
    const wrap = p.$("mapWrap");
    wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 512, clientY: 384 });
    wrap.dispatch("pointerup", { pointerId: 1, button: 0, clientX: 512, clientY: 384 });
    await flush();
    const req = p.worker.of("inspectSeries").at(-1);
    assert.ok(req, "inspectSeries posted for the retained render");
    p.worker.emit({
      type: "inspectedSeries",
      seq: req.seq,
      result: {
        samples: [
          { scene: 0, valid: true, value: 0.25 },
          { scene: 1, valid: true, value: 0.75 },
        ],
        httpGets: 0,
        bytesFetched: 0,
        ms: 2,
      },
    });
    await flush();
    assert.match(p.$("seriesSummary").textContent, /2026-07-01 – 2026-07-15/,
      "series summary uses accepted render's acquisition dates, not the rejected 3-scene mosaic");
    const titles = p.$("seriesPlot").children
      .filter((c) => c.tagName === "CIRCLE")
      .map((c) => c.children[0]?.textContent ?? "");
    assert.equal(titles.length, 2);
    assert.ok(titles.some((t) => t.startsWith("2026-07-01T18:50:00Z")));
    assert.ok(titles.some((t) => t.startsWith("2026-07-15T18:50:00Z")));
    assert.ok(!titles.some((t) => t.includes("2026-08-10")), "rejected scene date must not leak into tooltips");
  });

  test("switching Band Mode to visual streams 3-band RGB from cached items with zero new STAC requests", async () => {
    const p = await boot();
    assert.equal(p.net.calls.length, 1);
    assert.equal(p.$("maxScenes").value, "auto", "Auto · fill viewport stays default");

    p.$("renderMode").value = "visual";
    p.$("renderMode").dispatch("change");
    p.frame();
    await flush();

    assert.equal(p.net.calls.length, 1, "switching to visual reuses cached STAC items");
    assert.equal(p.$("ramp").disabled, true);
    assert.equal(p.$("autoStretchBtn").disabled, true);
    assert.equal(p.$("vmin").value, "0");
    assert.equal(p.$("vmax").value, "255");

    const rgbRender = p.worker.renders().at(-1);
    assert.equal(rgbRender.rgbIrBytes?.length, 3, "compiled 3-channel RGB IR");
    assert.equal(rgbRender.irBytes, null);
    assert.equal(rgbRender.vmin, 0);
    assert.equal(rgbRender.vmax, 255);
    assert.equal(rgbRender.gamma, 1);
    assert.deepEqual(rgbRender.scenes[0].inputs, [
      { url: "https://e.test/T20/TCI.tif", band: 0 },
      { url: "https://e.test/T20/TCI.tif", band: 1 },
      { url: "https://e.test/T20/TCI.tif", band: 2 },
    ]);

    // rgb(...) wrapper syntax compiles identically and deduplicates.
    p.$("exprInput").value = "rgb(r, g, b)";
    p.$("exprInput").dispatch("keydown", { key: "Enter" });
    assert.equal(p.worker.renders().length, 2, "rgb(r, g, b) matches r, g, b");

    // Switching back to NDVI restores scalar mode and ramp controls.
    p.$("renderMode").value = "ndvi";
    p.$("renderMode").dispatch("change");
    p.frame();
    await flush();
    assert.equal(p.$("ramp").disabled, false);
    const ndviRender = p.worker.renders().at(-1);
    assert.ok(ndviRender.irBytes instanceof Uint8Array);
    assert.equal(ndviRender.rgbIrBytes, undefined);
  });

  test("RGB stretch edit updates acceptedMosaic.renderId so click-to-inspect keeps working", async () => {
    const p = await boot();
    p.$("renderMode").value = "visual";
    p.$("renderMode").dispatch("change");
    p.frame();
    await flush();
    const beforeId = p.client.renderId;
    const rendersBefore = p.worker.renders().length;

    // Invalid stretch posts nothing.
    p.set("vmax", "");
    assert.equal(p.worker.renders().length, rendersBefore);

    // Valid RGB restretch with an unfinished expression in #exprInput restretches the accepted
    // expression (without submitting the unsubmitted text) and keeps renderId in lockstep.
    p.$("exprInput").value = "r, g, ";
    p.set("vmax", 200);
    assert.equal(p.worker.renders().length, rendersBefore + 1);
    assert.equal(p.worker.renders().at(-1).vmax, 200);
    assert.equal(p.client.renderId, beforeId + 1);
    assert.equal(p.$("alert").hidden, true, "unfinished exprInput text was not submitted by RGB restretch");

    // Clicking the map must still inspect the RGB pixel instead of silently returning.
    const wrap = p.$("mapWrap");
    wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 512, clientY: 384 });
    wrap.dispatch("pointerup", { pointerId: 1, button: 0, clientX: 512, clientY: 384 });
    await flush();
    const req = p.worker.of("inspect").at(-1);
    assert.ok(req, "RGB inspect posted after vmin/vmax edit");
    p.worker.emit({
      type: "inspected",
      seq: req.seq,
      gpu: { valid: true, rgb: [120, 140, 160], rgba: [120, 140, 160, 255], scene: 1 },
    });
    await flush();
    assert.match(p.$("seriesSummary").textContent, /R 120 · G 140 · B 160/);

    // RGB stretch while a local filter rebuild is pending coalesces with it instead of dropping it.
    p.$("exprInput").value = "r, g, b";
    const rendersBeforeCoalesce = p.worker.renders().length;
    p.set("maxCloud", 10); // schedules localPending rebuild (only T5 matches cloud <= 10)
    p.set("vmax", 180);    // must coalesce with pending rebuild, not cancel it
    assert.equal(p.worker.renders().length, rendersBeforeCoalesce, "coalesced into pending frame");
    p.frame();
    await flush();
    assert.equal(p.worker.renders().length, rendersBeforeCoalesce + 1);
    assert.equal(p.worker.renders().at(-1).vmax, 180);
    assert.deepEqual(sceneUrls(p.worker.renders().at(-1)), ["T5"], "pending cloud filter survived RGB restretch");
  });

  test("mode switch invalidates in-flight NDVI series and inspects using the rendered mode until replacement submits", async () => {
    const p = await boot();
    const wrap = p.$("mapWrap");

    // Start an in-flight NDVI pixel series.
    wrap.dispatch("pointerdown", { pointerId: 1, button: 0, clientX: 512, clientY: 384 });
    wrap.dispatch("pointerup", { pointerId: 1, button: 0, clientX: 512, clientY: 384 });
    await flush();
    const staleSeriesReq = p.worker.of("inspectSeries").at(-1);
    assert.ok(staleSeriesReq, "NDVI inspectSeries started");

    // Switch dropdown to True Color (visual), but do NOT run p.frame() yet.
    p.$("renderMode").value = "visual";
    p.$("renderMode").dispatch("change");
    assert.match(p.$("seriesSummary").textContent, /inspect its RGB values/);

    // Late NDVI series response from before the mode switch must be ignored (seriesGeneration bumped).
    p.worker.emit({
      type: "inspectedSeries",
      seq: staleSeriesReq.seq,
      result: { samples: [{ scene: 0, valid: true, value: 0.42 }], httpGets: 1, bytesFetched: 128, ms: 5 },
    });
    await flush();
    assert.equal(p.$("seriesPlot").style.display, "none", "stale NDVI series must not pop back up");
    assert.match(p.$("seriesSummary").textContent, /inspect its RGB values/);

    // A done/sketch event for the still-rendered NDVI frame displays NDVI stats,
    // but keeps Auto-stretch disabled so it cannot overwrite the incoming RGB preset vmin/vmax.
    p.worker.emit({
      type: "done",
      viewportId: p.client.renderId,
      stats: { httpBlockFetches: 1, bytesBlocks: 1024, blocksFetched: 1, unitsEmitted: 1 },
      firstEmitMs: 5,
      elapsedMs: 10,
      sketch: { valid: 100, invalid: 5, min: -0.1, p2: 0.0, p50: 0.3, p98: 0.7, max: 0.8, bins: [] },
    });
    assert.match(p.$("statsLine").textContent, /100 valid/);
    assert.equal(p.$("autoStretchBtn").disabled, true, "late scalar sketch must not re-enable auto-stretch for RGB mode");

    // Clicking the map before the visual render posts must inspect the rendered mode (NDVI), not RGB.
    const seriesCountBefore = p.worker.of("inspectSeries").length;
    const rgbInspectCountBefore = p.worker.of("inspect").length;
    wrap.dispatch("pointerdown", { pointerId: 2, button: 0, clientX: 512, clientY: 384 });
    wrap.dispatch("pointerup", { pointerId: 2, button: 0, clientX: 512, clientY: 384 });
    await flush();
    assert.equal(p.worker.of("inspectSeries").length, seriesCountBefore + 1, "inspects rendered scalar mode");
    assert.equal(p.worker.of("inspect").length, rgbInspectCountBefore, "does not call RGB inspect on scalar render");

    // Once the frame runs and visual submits, statsLine reflects True color.
    p.frame();
    await flush();
    assert.equal(p.$("statsLine").textContent, "True color · RGBA8 (γ 1)");
  });

  test("STAC discovery error does not commit sticky pins and keeps canvas and stack consistent", async () => {
    const p = await mount();
    // Initial Tahoe search fails with 0 cached scenes: shows retry prompt without posting a render.
    p.net.calls[0].fail(new Error("HTTP 503"));
    await flush();
    assert.equal(p.$("alert").hidden, false);
    assert.match(p.$("alert").textContent, /STAC error: HTTP 503/);
    assert.match(p.$("sceneList").innerHTML, /No cached scenes for this viewport — press Query STAC to retry/);

    // Retry Tahoe and include a partial Alps scene (A20) in the response so Alps has a cached
    // preview (footprintCoverage < 1) that was never committed into the controller's sticky stack.
    const ALPS_WEST = [4.5, 45.0, 6.15, 47.4];
    p.$("queryBtn").dispatch("click");
    p.net.calls[1].respond([item("T20", TAHOE_BOX, 20), item("A20", ALPS_WEST, 20)]);
    await flush();
    assert.equal(p.$("alert").hidden, true, "successful STAC search clears stac alert");
    assert.deepEqual(sceneUrls(p.worker.renders().at(-1)), ["T20"]);

    // Jump to uncovered Alps: A20 renders as a provisional preview, then the Alps STAC search fails.
    p.set("jumpPreset", "alps", "change");
    await flush();
    assert.equal(p.net.calls.length, 3, "uncovered partial Alps viewport starts a STAC search");
    assert.deepEqual(sceneUrls(p.worker.renders().at(-1)), ["A20"], "cached Alps scene previewed");
    const rendersBeforeFail = p.worker.renders().length;
    p.net.calls[2].fail(new Error("HTTP 502"));
    await flush();
    assert.equal(p.worker.renders().length, rendersBeforeFail, "already-previewed cached mosaic deduplicates on error");
    assert.equal(p.$("sceneList").classList.contains("stale"), false, "scene list unmarked after error");
    assert.match(p.$("alert").textContent, /STAC error: HTTP 502/);

    // Retry Alps and succeed with a cleaner full-coverage scene (A3): because the failed search
    // used preview() instead of build(), A20 was NOT pinned and A3 ranks cleanly on top.
    p.$("queryBtn").dispatch("click");
    p.net.calls[3].respond([item("A20", ALPS_WEST, 20), item("A3", ALPS_BOX, 3)]);
    await flush();
    assert.deepEqual(sceneUrls(p.worker.renders().at(-1)), ["A20", "A3"]);
    assert.equal(p.$("stackStatus").textContent, "Ranked");
    assert.equal(p.$("rerankBtn").disabled, true, "A20 was not pinned by the failed search");
  });

  test("per-kind alerts respect priority, restore lower alerts, and clear formula error on deduped revert", async () => {
    const p = await boot();

    // 1. STAC error followed by formula error: formula wins; reverting formula (deduped) restores STAC alert.
    p.$("queryBtn").dispatch("click");
    p.net.calls.at(-1).fail(new Error("HTTP 503"));
    await flush();
    assert.equal(p.$("alert").hidden, false);
    assert.match(p.$("alert").textContent, /STAC error: HTTP 503/);

    const goodExpr = p.$("exprInput").value;
    p.$("exprInput").value = "bad_band + 1";
    p.$("exprInput").dispatch("keydown", { key: "Enter" });
    assert.match(p.$("alert").textContent, /Formula error:/, "formula alert takes priority over stac");

    // Revert to the last good expression -> deduped render clears formula alert and restores stac alert.
    p.$("exprInput").value = goodExpr;
    p.$("exprInput").dispatch("keydown", { key: "Enter" });
    assert.equal(p.$("alert").hidden, false);
    assert.match(p.$("alert").textContent, /STAC error: HTTP 503/, "clearing formula restores underlying stac alert");
    assert.doesNotMatch(p.status(), /Formula error/, "status no longer shows cleared formula error");

    // 2. Terminal context-loss alert cannot be clobbered by STAC errors or cleared by STAC recovery.
    p.worker.emit({ type: "context", state: "failed", reason: "GPU reset" });
    assert.match(p.$("alert").textContent, /WebGL context could not be restored: GPU reset/);

    p.$("queryBtn").dispatch("click");
    p.net.calls.at(-1).fail(new Error("HTTP 504"));
    await flush();
    assert.match(p.$("alert").textContent, /WebGL context could not be restored/, "stac error cannot clobber context alert");

    p.$("queryBtn").dispatch("click");
    p.net.calls.at(-1).respond(TAHOE_ITEMS);
    await flush();
    assert.match(p.$("alert").textContent, /WebGL context could not be restored/, "clearing stac keeps context alert visible");
  });

  test("client init failure is not mislabelled as a Formula error on subsequent renders", async () => {
    const p = await mount("", { initError: "WebGL2 unavailable" });
    assert.equal(p.client.failed, true);
    assert.equal(p.$("alert").hidden, false);
    assert.match(p.$("alert").textContent, /Initialization failed: WebGL2 unavailable/);
    assert.equal(p.status(), "Renderer unavailable.");

    // STAC discovery resolves and attempts to submit a mosaic against the failed client:
    // must NOT overwrite the init alert or status with "Formula error".
    p.net.calls[0].respond(TAHOE_ITEMS);
    await flush();
    assert.match(p.$("alert").textContent, /Initialization failed: WebGL2 unavailable/);
    assert.doesNotMatch(p.$("alert").textContent, /Formula error/);
    assert.equal(p.status(), "Renderer unavailable.");
  });

  // ---- Sweep #5: render alerts are scoped to their render; cache-only refreshes settle STAC alerts ----
  const DONE_STATS = { httpBlockFetches: 1, bytesBlocks: 1, blocksFetched: 1 };

  test("a render alert belongs to its render: the next submit clears it", async () => {
    const p = await boot();
    const failed = p.client.renderId;
    p.worker.emit({ type: "error", viewportId: failed, qid: 3, message: "Native mosaic unavailable: GPU budget" });
    assert.equal(p.$("alert").hidden, false);
    assert.match(p.$("alert").textContent, /Error: Native mosaic unavailable: GPU budget/);

    // A different stack is submitted: the failure was about the render it replaces.
    p.set("maxCloud", 10);
    p.frame();
    await flush();
    assert.equal(p.worker.renders().length, 2);
    assert.notEqual(p.client.renderId, failed);
    assert.equal(p.$("alert").hidden, true, "the new submit ends the old render's alert");
    // The old render's late failure must not come back over the new one.
    p.worker.emit({ type: "error", viewportId: failed, qid: 3, message: "late failure of the old render" });
    assert.equal(p.$("alert").hidden, true);
  });

  test("a render alert is cleared with the frame, and a blanked render cannot raise one", async () => {
    const p = await boot();
    const id = p.client.renderId;
    p.worker.emit({ type: "error", viewportId: id, qid: 3, message: "Engine returned failure state" });
    assert.equal(p.$("alert").hidden, false);
    p.set("maxCloud", 0); // nothing matches: clearFrame()
    p.frame();
    await flush();
    assert.deepEqual(p.worker.of("cancel"), [{ type: "cancel", clear: true }]);
    assert.equal(p.$("alert").hidden, true, "clearFrame() ends the blanked render's alert");
    // The worker reports the abort of the render that was just blanked.
    p.worker.emit({ type: "error", viewportId: id, qid: 3, message: "aborted mid-install" });
    p.worker.emit({ type: "renderError", message: "draw failed" });
    assert.equal(p.$("alert").hidden, true);
    assert.match(p.status(), /^0 visible scenes match/);
  });

  test("a worker-wide failure is not render-scoped: it survives a new submit until a render completes", async () => {
    const p = await boot();
    p.worker.emit({ type: "error", message: "WASM trap" }); // no viewportId
    assert.match(p.$("alert").textContent, /Error: WASM trap/);
    // A subsequent render-scoped failure must neither clobber the worker alert nor make it clear on submit.
    p.worker.emit({ type: "error", viewportId: p.client.renderId, message: "render failed" });
    assert.match(p.$("alert").textContent, /Error: WASM trap/, "worker slot takes priority over render slot");
    p.set("maxCloud", 10);
    p.frame();
    await flush();
    assert.equal(p.worker.renders().length, 2);
    assert.match(p.$("alert").textContent, /Error: WASM trap/, "nothing proved the worker recovered");
    p.worker.emit({ type: "done", viewportId: p.client.renderId, stats: DONE_STATS, firstEmitMs: 1, elapsedMs: 2 });
    assert.equal(p.$("alert").hidden, true);
  });

  test("a frame-draw failure is scoped to the render on screen", async () => {
    const p = await boot();
    p.worker.emit({ type: "renderError", message: "INVALID_OPERATION" });
    assert.match(p.$("alert").textContent, /Frame draw failed.*INVALID_OPERATION/);
    p.set("maxCloud", 10);
    p.frame();
    await flush();
    assert.equal(p.$("alert").hidden, true);
  });

  test("a settled cache-only refresh clears the STAC alert of an earlier failed search", async () => {
    const p = await boot();
    p.$("queryBtn").dispatch("click");
    p.net.calls.at(-1).fail(new Error("HTTP 503"));
    await flush();
    assert.match(p.$("alert").textContent, /STAC error: HTTP 503/);
    const searches = p.net.calls.length;

    // The viewport is already covered: this refresh settles from the cache, with no search and
    // therefore no discovery event to clear the alert.
    const toggle = p.$("stickyStack");
    toggle.checked = false;
    toggle.dispatch("change");
    await flush();
    assert.equal(p.net.calls.length, searches, "cache-only: no new search");
    assert.equal(p.$("alert").hidden, true, "the stale STAC error is gone");
  });

  test("a preview while a search is still running does not clear the STAC alert", async () => {
    const p = await boot();
    p.$("queryBtn").dispatch("click");
    p.net.calls.at(-1).fail(new Error("HTTP 503"));
    await flush();
    assert.match(p.$("alert").textContent, /STAC error: HTTP 503/);
    // A forced search previews cached scenes first: only its own outcome may settle the alert.
    p.$("queryBtn").dispatch("click");
    await flush();
    assert.match(p.$("alert").textContent, /STAC error: HTTP 503/);
    p.net.calls.at(-1).respond(TAHOE_ITEMS);
    await flush();
    assert.equal(p.$("alert").hidden, true);
  });
});
