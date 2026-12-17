// Bundler-discoverable workers and WASM (#259). Vite, Webpack 5 and Next.js/Turbopack only emit a
// worker or asset when the source spells it as a static literal:
//   new Worker(new URL("<literal>", import.meta.url), { type: "module" })
//   new URL("<literal>", import.meta.url)
// A URL split from its Worker emits an unbundled copy, and a ternary inside `new URL` emits
// nothing. These tests pin that syntax and check the override paths still work.
// Run: node --test js/tests/bundler_syntax.test.mjs

import { test, describe, afterEach } from "node:test";
import assert from "node:assert/strict";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { RastergeistClient } from "../rastergeist.js";
import { RastergeistLayer } from "../maplibre/rastergeist-layer.js";
import { DecodeWorkerBridge } from "../host/decode_pool.js";
import { copyRastergeistAssets } from "../scripts/copy-assets.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const pkg = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8"));
const read = (f) => readFileSync(join(ROOT, f), "utf8");
const staticWorker = (spec) => `new Worker(new URL("${spec}", import.meta.url), { type: "module" })`;
const count = (s, needle) => s.split(needle).length - 1;

describe("static syntax", () => {
  const DEFAULT_WORKERS = [
    ["rastergeist.js", "./host/worker.js"],
    ["maplibre/rastergeist-layer.js", "../host/worker.js"],
    ["host/worker.js", "./decode_worker.js"],
    ["host/decode_pool.js", "./decode_worker.js"],
  ];

  for (const [file, spec] of DEFAULT_WORKERS) {
    test(`${file} spawns ${spec} with one static new Worker(new URL(...))`, () => {
      const src = read(file);
      assert.equal(count(src, staticWorker(spec)), 1, `${file} must contain ${staticWorker(spec)} once`);
      // Any other `new URL(spec, import.meta.url)` would make bundlers emit an unbundled copy.
      assert.equal(count(src, `new URL("${spec}", import.meta.url)`), 1, `${file}: stray new URL("${spec}", import.meta.url)`);
    });
  }

  test("host/worker.js resolves each WASM variant with its own literal URL", () => {
    const src = read("host/worker.js");
    for (const wasm of ["../wasm/rg_wasm.wasm", "../wasm/rg_analysis.wasm"]) {
      assert.equal(count(src, `new URL("${wasm}", import.meta.url)`), 1, wasm);
    }
    assert.doesNotMatch(src, /new URL\(\s*[^,()]*\?[^,()]*:[^,()]*,\s*import\.meta\.url/, "no ternary inside new URL");
  });

  test("every shipped new URL(..., import.meta.url) is a literal; .js targets are inside new Worker", () => {
    const files = pkg.files.filter((f) => /\.m?js$/.test(f));
    assert.ok(files.length > 10);
    let seen = 0;
    for (const f of files) {
      const src = read(f);
      for (const m of src.matchAll(/new URL\(([^()]*?),\s*import\.meta\.url\s*\)/g)) {
        seen++;
        const [spec] = m.slice(1);
        assert.match(spec.trim(), /^"[^"]+"$/, `${f}: new URL(${spec}, import.meta.url) must use a string literal`);
        if (/\.m?js"$/.test(spec.trim())) {
          const before = src.slice(Math.max(0, m.index - "new Worker(".length), m.index);
          assert.equal(before, "new Worker(", `${f}: ${m[0]} must be the direct argument of new Worker(...)`);
        }
      }
    }
    assert.ok(seen >= 6, `expected the default worker and WASM URLs, saw ${seen}`);
  });
});

// ------------------------------------------------------------------------------------------
// Runtime: defaults go through the global Worker; overrides keep their old contracts.
// ------------------------------------------------------------------------------------------

const realWorker = globalThis.Worker;
let spawned;
class FakeWorker {
  constructor(url, options) {
    this.url = url;
    this.options = options;
    this.posted = [];
    spawned.push(this);
  }
  postMessage(m) { this.posted.push(m); }
  terminate() { this.terminated = true; }
}
function installWorker() {
  spawned = [];
  globalThis.Worker = FakeWorker;
}
afterEach(() => {
  if (realWorker === undefined) delete globalThis.Worker;
  else globalThis.Worker = realWorker;
});

for (const [name, make, suffix] of [
  ["RastergeistClient", (o) => new RastergeistClient(o), "/host/worker.js"],
  ["RastergeistLayer", (o) => new RastergeistLayer(o), "/host/worker.js"],
]) {
  describe(`${name} worker spawning`, () => {
    test("default: module Worker on the package worker", () => {
      installWorker();
      const w = make({})._spawnWorker();
      assert.equal(spawned.length, 1);
      assert.equal(w, spawned[0]);
      assert.ok(w.url instanceof URL && w.url.href.endsWith(suffix), String(w.url));
      assert.deepEqual(w.options, { type: "module" });
    });

    test("workerUrl override is passed to the module Worker unchanged", () => {
      installWorker();
      const w = make({ workerUrl: "/assets/rg/1.2.3/host/worker.js" })._spawnWorker();
      assert.equal(w.url, "/assets/rg/1.2.3/host/worker.js");
      assert.deepEqual(w.options, { type: "module" });
    });

    test("workerFactory receives the default URL, or workerUrl, and never touches Worker", () => {
      installWorker();
      const urls = [];
      const factory = (url) => { urls.push(url); return { url }; };
      make({ workerFactory: factory })._spawnWorker();
      make({ workerFactory: factory, workerUrl: "https://cdn.test/w.js" })._spawnWorker();
      assert.equal(spawned.length, 0);
      assert.ok(urls[0] instanceof URL && urls[0].href.endsWith(suffix), String(urls[0]));
      assert.equal(urls[1], "https://cdn.test/w.js");
    });
  });
}

describe("DecodeWorkerBridge", () => {
  const planner = () => ({ sent: [], postMessage(m) { this.sent.push(m); m.ports?.forEach((p) => p.close()); } });

  test("default: planner sends no URL and the bridge spawns the static decoder", () => {
    installWorker();
    const bridge = new DecodeWorkerBridge({});
    assert.equal(bridge.options.decodeWorkerUrl, undefined);
    assert.equal(bridge.options.mainDecodeWorkers, undefined);
    const p = planner();
    bridge.handle({ type: "requestDecodePort", token: 1 }, p);
    assert.equal(spawned.length, 1);
    assert.ok(spawned[0].url.href.endsWith("/host/decode_worker.js"), String(spawned[0].url));
    assert.deepEqual(spawned[0].options, { type: "module" });
    assert.equal(p.sent[0].type, "decodePorts");
    assert.equal(p.sent[0].ports.length, 1);
    spawned[0].posted[0].port.close();
    bridge.close();
    assert.ok(spawned[0].terminated);
  });

  test("decodeWorkerUrl is resolved, forwarded to the planner and used for the Worker", () => {
    installWorker();
    const bridge = new DecodeWorkerBridge({ decodeWorkerUrl: "https://cdn.test/rg/decode_worker.js" });
    assert.equal(bridge.options.decodeWorkerUrl, "https://cdn.test/rg/decode_worker.js");
    bridge.handle({ type: "requestDecodePort", token: 1, url: bridge.options.decodeWorkerUrl }, planner());
    assert.equal(spawned[0].url, "https://cdn.test/rg/decode_worker.js");
    assert.deepEqual(spawned[0].options, { type: "module" });
    spawned[0].posted[0].port.close();
    bridge.close();
  });

  test("decodeWorkerFactory gets the default decoder URL when none is configured", () => {
    installWorker();
    const urls = [];
    const bridge = new DecodeWorkerBridge({
      decodeWorkerFactory: (url) => { urls.push(url); return new FakeWorker(url); },
    });
    assert.equal(bridge.options.mainDecodeWorkers, true);
    bridge.handle({ type: "requestDecodePort", token: 1 }, planner());
    bridge.handle({ type: "requestDecodePort", token: 2, url: "file:///custom.js" }, planner());
    assert.equal(typeof urls[0], "string");
    assert.ok(urls[0].endsWith("/host/decode_worker.js"), urls[0]);
    assert.equal(urls[1], "file:///custom.js");
    for (const w of spawned) w.posted[0].port.close();
    bridge.close();
  });
});

describe("copy-assets helper (esbuild and other non-worker-aware bundlers)", () => {
  test("copies host/, geo/, stac/ and wasm/ under a versioned prefix and returns worker URLs", (t) => {
    const tmp = mkdtempSync(join(tmpdir(), "rg-copy-assets-"));
    t.after(() => rmSync(tmp, { recursive: true, force: true }));
    // A package-shaped tree: the real sources plus placeholder WASM (a build output).
    const from = join(tmp, "pkg");
    for (const dir of ["host", "geo", "stac"]) cpSync(join(ROOT, dir), join(from, dir), { recursive: true });
    cpSync(join(ROOT, "package.json"), join(from, "package.json"));
    mkdirSync(join(from, "wasm"));
    for (const w of ["rg_wasm.wasm", "rg_analysis.wasm", "rg_full.wasm"]) writeFileSync(join(from, "wasm", w), "");

    const out = join(tmp, "public");
    const r = copyRastergeistAssets({ out, base: "/static", from });
    const at = `/static/rastergeist/${pkg.version}`;
    assert.equal(r.workerUrl, `${at}/host/worker.js`);
    assert.equal(r.decodeWorkerUrl, `${at}/host/decode_worker.js`);
    for (const f of ["host/worker.js", "host/decode_worker.js", "host/gl/programs.js", "geo/mercator.js",
                     "stac/admission.js", "wasm/rg_wasm.wasm", "wasm/rg_analysis.wasm"]) {
      assert.ok(existsSync(join(r.dir, f)), f);
    }
    assert.ok(!existsSync(join(r.dir, "host/decode_pool.test.mjs")), "tests are not copied");
    assert.ok(!existsSync(join(r.dir, "geo/mercator.d.ts")), "declarations are not copied");

    // Every relative import of the copied worker graph resolves inside the copy.
    const seen = new Set();
    const visit = (file) => {
      if (seen.has(file)) return;
      seen.add(file);
      assert.ok(existsSync(file), `missing ${file}`);
      for (const [, spec] of readFileSync(file, "utf8").matchAll(/\bfrom\s*"(\.{1,2}\/[^"]+)"/g)) {
        visit(fileURLToPath(new URL(spec, pathToFileURL(file))));
      }
    };
    visit(join(r.dir, "host/worker.js"));
    visit(join(r.dir, "host/decode_worker.js"));
    assert.ok(seen.size > 20);

    rmSync(join(from, "wasm", "rg_analysis.wasm"));
    assert.throws(() => copyRastergeistAssets({ out, from, version: "x" }), /rg_analysis\.wasm/);
  });

  const fixture = (t) => {
    const tmp = mkdtempSync(join(tmpdir(), "rg-copy-assets-"));
    t.after(() => rmSync(tmp, { recursive: true, force: true }));
    const from = join(tmp, "pkg");
    for (const dir of ["host", "geo", "stac"]) cpSync(join(ROOT, dir), join(from, dir), { recursive: true });
    cpSync(join(ROOT, "package.json"), join(from, "package.json"));
    mkdirSync(join(from, "wasm"));
    for (const w of ["rg_wasm.wasm", "rg_analysis.wasm", "rg_full.wasm"]) writeFileSync(join(from, "wasm", w), "");
    const out = join(tmp, "site", "public");
    mkdirSync(out, { recursive: true });
    const victim = join(tmp, "site", "keep.txt");
    writeFileSync(victim, "keep");
    writeFileSync(join(out, "own.txt"), "own");
    return { tmp, from, out, victim };
  };

  test("rejects traversal, absolute, empty and control-character prefix/version without touching files", (t) => {
    const { from, out, victim, tmp } = fixture(t);
    const bad = [
      { prefix: ".." }, { prefix: "../.." }, { prefix: "a/../.." }, { prefix: "/etc" }, { prefix: "" },
      { prefix: "." }, { prefix: "a//b" }, { prefix: "a\\b" }, { prefix: "a\u0000b" }, { prefix: "a\nb" },
      { version: ".." }, { version: "../../site" }, { version: "/abs" }, { version: "" }, { version: "." },
      { version: "a/b" }, { version: "v\u0001" },
    ];
    for (const o of bad) {
      assert.throws(() => copyRastergeistAssets({ out, from, version: "1.0.0", ...o }), /rastergeist: invalid/, JSON.stringify(o));
    }
    assert.equal(readFileSync(victim, "utf8"), "keep");
    assert.equal(readFileSync(join(out, "own.txt"), "utf8"), "own");
    assert.ok(existsSync(join(tmp, "site")));
    assert.deepEqual(readdirSync(out), ["own.txt"], "nothing created in out");
  });

  test("rejects source/output overlap", (t) => {
    const { from } = fixture(t);
    assert.throws(() => copyRastergeistAssets({ out: join(from, "host"), from, version: "1" }), /overlap/);
    assert.throws(() => copyRastergeistAssets({ out: from, from, prefix: "host", version: "1" }), /overlap/);
    assert.ok(existsSync(join(from, "host", "worker.js")));
  });

  test("a failed copy keeps the previous deployment and leaves no staging directory", (t) => {
    const { from, out } = fixture(t);
    const r = copyRastergeistAssets({ out, from, version: "1" });
    writeFileSync(join(r.dir, "marker.txt"), "old");
    rmSync(join(from, "stac"), { recursive: true });
    assert.throws(() => copyRastergeistAssets({ out, from, version: "1" }));
    assert.equal(readFileSync(join(r.dir, "marker.txt"), "utf8"), "old");
    assert.deepEqual(readdirSync(join(out, "rastergeist")), ["1"]);
  });

  test("redeploy replaces the previous version folder", (t) => {
    const { from, out } = fixture(t);
    const r = copyRastergeistAssets({ out, from, version: "1" });
    writeFileSync(join(r.dir, "stale.txt"), "x");
    copyRastergeistAssets({ out, from, version: "1" });
    assert.ok(!existsSync(join(r.dir, "stale.txt")));
    assert.ok(existsSync(join(r.dir, "host/worker.js")));
    assert.deepEqual(readdirSync(join(out, "rastergeist")), ["1"]);
  });
});
