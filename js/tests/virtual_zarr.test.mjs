// Build with scripts/build-wasm.sh /tmp/virtual.wasm format-virtual-zarr,
// then set RG_VIRTUAL_WASM to that artifact for the optional worker witness.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { gzipSync } from "node:zlib";
import { compileFormula } from "../host/expr.js";

const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), "fixtures", "virtual-zarr");

function chunk(base) {
  // Blosc v1 memcpy frame, 16 little-endian unsigned shorts.
  const buf = Buffer.alloc(48);
  buf.set([2, 1, 2, 2, 32, 0, 0, 0, 32, 0, 0, 0, 48]);
  for (let i = 0; i < 16; i++) buf.writeUInt16LE(base + i, 16 + 2 * i);
  return buf;
}
const manifest = JSON.stringify({version: 1, refs: {
  ".zgroup": '{"zarr_format":2}',
  "temp/.zarray": JSON.stringify({zarr_format: 2, shape: [8, 8], chunks: [4, 4], dtype: "<u2",
    order: "C", filters: null, compressor: {id: "blosc", cname: "lz4", clevel: 5, shuffle: 1}, fill_value: 201}),
  "temp/.zattrs": '{"_ARRAY_DIMENSIONS":["y","x"]}',
  "temp/0.0": ["a.bin", 128, 48],
  "temp/0.1": ["b.bin"],
  "temp/1.0": "base64:" + chunk(100).toString("base64"),
}});

const url = "https://tiles.test/data/manifest.json?sig=abc";
const render = {type:"run", inputs:[{url,sourceKind:"kerchunk",selection:"temp"}],
  irBytes:compileFormula("b0",{b0:0}), width:8,height:8, arenaBytes:1<<24, vmin:0,vmax:255,rampKind:0,slowMo:"off"};

test("gzip-compressed Kerchunk manifest renders ranged, whole, inline and typed fill through worker.js",
  {skip: !process.env.RG_VIRTUAL_WASM, timeout: 10000}, async t => {
  const bytes = await readFile(process.env.RG_VIRTUAL_WASM);
  const requests = [], pixels = new Uint8Array(256);

  const terminal = Promise.withResolvers();
  const scope = {location: new URL("https://tiles.test/worker.js"), postMessage(msg) {
    if (msg.type === "error") terminal.reject(Error(msg.message));
    if (msg.type === "done") terminal.resolve(msg);
  }};
  globalThis.self = scope;
  globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, {data, width, height}); } };
  globalThis.requestAnimationFrame = f => setImmediate(() => f(performance.now()));
  t.after(() => { delete globalThis.self; delete globalThis.ImageData; delete globalThis.requestAnimationFrame; });
  t.mock.method(globalThis, "fetch", async (href, opts) => {
    if (href.pathname.endsWith(".wasm")) return new Response(bytes, {headers: {"Content-Type":"application/wasm"}});
    requests.push([href.href, opts.method, new Headers(opts.headers).get("Range")]);
    if (href.href === url) {
      const encoded = gzipSync(manifest);
      assert.ok(encoded.length < Buffer.byteLength(manifest));
      // Model Fetch: the stream is decoded, but headers describe the wire bytes.
      const body = new Response(encoded).body.pipeThrough(new DecompressionStream("gzip"));
      return new Response(body, {headers:{
        "Content-Encoding":"gzip", "Content-Length":String(encoded.length), ETag:'"manifest"'
      }});
    }
    if (href.pathname.endsWith("/a.bin")) return new Response(chunk(10),
      {status:206, headers:{"Content-Range":"bytes 128-175/192", ETag:'"a"'}});
    return new Response(chunk(50), {headers:{ETag:'"b"'}});
  });
  await import("../host/worker.js?virtual");
  const send = data => scope.onmessage({data});
  const ctx = {fillRect() {}, putImageData({data,width,height},x,y) {
    for (let row = 0; row < height; row++)
      pixels.set(data.subarray(row * width * 4, (row+1) * width * 4), ((y+row)*8+x)*4);
  }};
  await send({type:"init",features:["format-virtual-zarr"],canvas:{getContext: type => type === "2d" ? ctx : null}});
  await send(render);
  await terminal.promise;
  verify(requests, pixels);
});

function verify(requests, pixels) {
  assert.deepEqual(requests.sort(), [
    [url,"GET",null],[url.replace("manifest.json","a.bin"),"GET","bytes=128-175"],
    [url.replace("manifest.json","b.bin"),"GET",null]
  ].sort());
  for (let i=0;i<64;i++) {
    const x=i%8, y=i>>3, base=y<4?(x<4?10:50):100;
    const v=x>=4 && y>=4?201:base+(y%4)*4+x%4;
    assert.deepEqual([...pixels.slice(i*4,i*4+4)], [v,v,v,255], "pixel "+i);
  }
}

/** Run a single virtual-Zarr render through a fresh worker.js module instance in Node. */
async function runWorkerMatrixCase(t, wasmBytes, tag, input, {
  width = 16,
  height = 16,
  window = null,
  overrides = {},
} = {}) {
  const requests = [];
  const pixels = new Uint8Array(width * height * 4);
  const terminal = Promise.withResolvers();
  const scope = {
    location: new URL("https://tiles.test/worker.js"),
    postMessage(msg) {
      if (msg.type === "error") terminal.reject(Error(msg.message));
      if (msg.type === "done") terminal.resolve(msg);
    },
  };
  globalThis.self = scope;
  globalThis.ImageData = class { constructor(data, w, h) { Object.assign(this, {data, width: w, height: h}); } };
  globalThis.requestAnimationFrame = f => setImmediate(() => f(performance.now()));
  t.after(() => { delete globalThis.self; delete globalThis.ImageData; delete globalThis.requestAnimationFrame; });

  t.mock.method(globalThis, "fetch", async (href, opts) => {
    if (href.pathname.endsWith(".wasm")) {
      return new Response(wasmBytes, {headers: {"Content-Type": "application/wasm"}});
    }
    const range = new Headers(opts.headers).get("Range");
    assert.equal(opts.redirect, "error", "virtual fetch must set redirect: error");
    const rel = href.pathname.replace(/^\/+/, "");
    const ov = overrides[rel];
    if (ov === "404") {
      requests.push([href.href, opts.method, range, 404]);
      return new Response(null, {status: 404});
    }
    let body;
    try {
      body = ov?.body ?? await readFile(join(FIXTURES, rel));
    } catch {
      requests.push([href.href, opts.method, range, 404]);
      return new Response(null, {status: 404});
    }
    const etag = ov?.etag ?? (rel.startsWith("ext/") ? '"ext-ok"' : `"${rel}"`);
    const lastMod = ov?.lastModified ?? "Tue, 14 Nov 2023 22:13:19 GMT"; // 1699999999 <= 1700000000
    if (range) {
      const m = /^bytes=(\d+)-(\d+)$/.exec(range);
      assert.ok(m, `unexpected Range: ${range}`);
      const start = Number(m[1]), end = Math.min(Number(m[2]), body.length - 1);
      const slice = body.subarray(start, end + 1);
      requests.push([href.href, opts.method, range, 206]);
      return new Response(slice, {
        status: 206,
        headers: {
          "Content-Range": `bytes ${start}-${end}/${body.length}`,
          "Content-Length": String(slice.length),
          ETag: etag,
          "Last-Modified": lastMod,
        },
      });
    }
    requests.push([href.href, opts.method, null, 200]);
    return new Response(body, {
      status: 200,
      headers: { ETag: etag, "Last-Modified": lastMod },
    });
  });

  await import(`../host/worker.js?vz_${tag}_${Date.now()}_${Math.random()}`);
  const send = data => scope.onmessage({data});
  const ctx = {
    fillRect() {},
    putImageData({data, width: w, height: h}, x, y) {
      for (let row = 0; row < h; row++) {
        pixels.set(data.subarray(row * w * 4, (row + 1) * w * 4), ((y + row) * width + x) * 4);
      }
    },
  };
  await send({type: "init", features: ["format-virtual-zarr"], canvas: {getContext: type => type === "2d" ? ctx : null}});
  await send({
    type: "run",
    inputs: [input],
    irBytes: compileFormula("b0", {b0: 0}),
    width,
    height,
    ...(window ? { window } : {}),
    arenaBytes: 1 << 24,
    vmin: 0,
    vmax: 255,
    rampKind: 0,
    slowMo: "off",
  });
  await terminal.promise;
  return { requests, pixels };
}

function assertPixelsMatch(pixels, expectedValues, width, height) {
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const v = expectedValues[y * 16 + x];
      assert.deepEqual([...pixels.slice(idx * 4, idx * 4 + 4)], [v, v, v, 255], `pixel (${x},${y})`);
    }
  }
}

test("9-way store x codec matrix: external Kerchunk, Icechunk v1 & v2 (Blosc, Zstd, gzip) + lazy manifests + validators",
  {skip: !process.env.RG_VIRTUAL_WASM, timeout: 60000}, async t => {
  const wasmBytes = await readFile(process.env.RG_VIRTUAL_WASM);
  const expected = JSON.parse(await readFile(join(FIXTURES, "expected.json"), "utf8"));

  // 1. External Kerchunk v1 across all 3 real codecs (with signed query propagation)
  for (const codec of ["blosc", "zstd", "gzip"]) {
    const { requests, pixels } = await runWorkerMatrixCase(t, wasmBytes, `kc_${codec}`, {
      url: "https://tiles.test/kerchunk-external/manifest.json?sig=s99",
      sourceKind: "kerchunk",
      selection: codec,
    });
    assertPixelsMatch(pixels, expected.main, 16, 16);
    assert.ok(requests.every(([u]) => u.endsWith("?sig=s99")), "signed query must survive relative resolution");
    assert.ok(requests.some(([u, , r]) => u.includes("/meta.bin") && r !== null), "ranged .zarray expected");
    assert.ok(requests.some(([u, , r]) => u.includes("/attrs.json") && r === null), "whole .zattrs expected");
  }

  // 2. Icechunk v1 across all 3 codecs (404 repo -> v1 fallback) + tag + explicit snapshot
  for (const codec of ["blosc", "zstd", "gzip"]) {
    const { requests, pixels } = await runWorkerMatrixCase(t, wasmBytes, `ic1_${codec}`, {
      url: "https://tiles.test/icechunk-v1/",
      sourceKind: "icechunk",
      selection: codec,
      branch: "main",
    });
    assertPixelsMatch(pixels, expected.main, 16, 16);
    assert.ok(requests.some(([u, , , st]) => u.endsWith("/icechunk-v1/repo") && st === 404));
    assert.ok(requests.some(([u]) => u.endsWith("/refs/branch.main/ref.json")));
  }

  // Icechunk v1 tag (distinct values + LastModified validator)
  {
    const { pixels } = await runWorkerMatrixCase(t, wasmBytes, "ic1_tag", {
      url: "https://tiles.test/icechunk-v1/",
      sourceKind: "icechunk",
      selection: "zstd",
      tag: "release-1",
    });
    assertPixelsMatch(pixels, expected.alt, 16, 16);
  }

  // Icechunk v1 explicit snapshot: ZERO refs/* requests!
  {
    const { requests, pixels } = await runWorkerMatrixCase(t, wasmBytes, "ic1_snap", {
      url: "https://tiles.test/icechunk-v1/",
      sourceKind: "icechunk",
      selection: "gzip",
      snapshot: expected.icechunk_v1.main_snapshot,
    });
    assertPixelsMatch(pixels, expected.main, 16, 16);
    assert.ok(!requests.some(([u]) => u.includes("/refs/")), "explicit snapshot must not fetch refs");
  }

  // 3. Icechunk v2 across all 3 codecs + alternate branch + lazy manifest pruning!
  for (const codec of ["blosc", "zstd", "gzip"]) {
    const { requests, pixels } = await runWorkerMatrixCase(t, wasmBytes, `ic2_${codec}`, {
      url: "https://tiles.test/icechunk-v2/",
      sourceKind: "icechunk",
      selection: codec,
      branch: "main",
    });
    assertPixelsMatch(pixels, expected.main, 16, 16);
    assert.ok(!requests.some(([u]) => u.includes("/refs/")), "v2 must never fall back to v1 refs");
  }

  // Icechunk v2 alternate branch produces distinct values
  {
    const { pixels } = await runWorkerMatrixCase(t, wasmBytes, "ic2_alt", {
      url: "https://tiles.test/icechunk-v2/",
      sourceKind: "icechunk",
      selection: "blosc",
      branch: "alt",
    });
    assertPixelsMatch(pixels, expected.alt, 16, 16);
  }

  // Icechunk v2 cropped top-half viewport: ONLY man_top fetched, NEVER man_bot!
  {
    const { requests, pixels } = await runWorkerMatrixCase(t, wasmBytes, "ic2_lazy", {
      url: "https://tiles.test/icechunk-v2/",
      sourceKind: "icechunk",
      selection: "zstd",
      branch: "main",
    }, { width: 16, height: 8, window: [0, 0, 16, 8] });
    assertPixelsMatch(pixels, expected.main, 16, 8);
    assert.ok(requests.some(([u]) => u.includes(expected.icechunk_v2.man_top)), "expected top manifest");
    assert.ok(!requests.some(([u]) => u.includes(expected.icechunk_v2.man_bot)), "must not fetch off-screen manifest");
  }

  // 4. Failure cases: wrong ETag, violated Last-Modified, malformed repo 200
  await assert.rejects(
    runWorkerMatrixCase(t, wasmBytes, "ic2_bad_etag", {
      url: "https://tiles.test/icechunk-v2/",
      sourceKind: "icechunk",
      selection: "zstd",
      branch: "main",
    }, { overrides: { "ext/icechunk-v2.bin": { etag: '"wrong-etag"' } } }),
    /validator|rejected/i
  );

  await assert.rejects(
    runWorkerMatrixCase(t, wasmBytes, "ic2_bad_lm", {
      url: "https://tiles.test/icechunk-v2/",
      sourceKind: "icechunk",
      selection: "zstd",
      branch: "alt",
    }, { overrides: { "ext/icechunk-v2.bin": { lastModified: "Wed, 15 Nov 2023 00:00:00 GMT" } } }),
    /validator|rejected/i
  );

  await assert.rejects(
    runWorkerMatrixCase(t, wasmBytes, "ic2_malformed_repo", {
      url: "https://tiles.test/icechunk-v2/",
      sourceKind: "icechunk",
      selection: "zstd",
      branch: "main",
    }, { overrides: { "icechunk-v2/repo": { body: Buffer.from("not-valid-repo") } } })
  );
});

test("dedicated browser worker publishes the same pixels to a transferred canvas",
  {skip: !process.env.RG_VIRTUAL_BROWSER || !process.env.RG_VIRTUAL_WASM, timeout: 30000}, async t => {
  const { chromium } = await import("playwright");
  const flags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
  const browser = await chromium.launch({args:[...flags, "--disable-gpu-compositing",
    "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]});
  t.after(() => browser.close());
  const page = await browser.newPage(), requests = [];
  await page.context().route("https://tiles.test/**", async route => {
    const request = route.request(), href = new URL(request.url());
    if (href.pathname === "/") return route.fulfill({contentType:"text/html",
      body:'<canvas width="8" height="8"></canvas>'});
    if (href.pathname.endsWith(".wasm")) return route.fulfill({
      contentType:"application/wasm", path:process.env.RG_VIRTUAL_WASM});
    if (href.pathname.startsWith("/data/")) {
      requests.push([href.href, request.method(), request.headers().range ?? null]);
      if (href.href === url) return route.fulfill({body:manifest});
      if (href.pathname.endsWith("/a.bin")) return route.fulfill({status:206,body:chunk(10),
        headers:{"Content-Range":"bytes 128-175/192",ETag:'"a"'}});
      return route.fulfill({body:chunk(50),headers:{ETag:'"b"'}});
    }
    if (!/^\/(host|geo|stac)\/[a-zA-Z0-9_/.]+\.m?js$/.test(href.pathname)) return route.abort();
    return route.fulfill({path:"dist"+href.pathname,contentType:"application/javascript"});
  });
  await page.goto("https://tiles.test/");
  const pixels = await page.evaluate(async msg => {
    const worker = new Worker("/host/worker.js", {type:"module"});
    const canvas = document.querySelector("canvas"), off = canvas.transferControlToOffscreen();
    await new Promise((resolve,reject) => {
      worker.onerror = e => reject(Error(e.message));
      worker.onmessage = ({data}) => {
        if (data.type === "ready") worker.postMessage(msg);
        if (data.type === "error") reject(Error(data.message));
        if (data.type === "done") resolve();
      };
      worker.postMessage({type:"init",features:["format-virtual-zarr"],canvas:off},[off]);
    });
    const ctx = new OffscreenCanvas(8,8).getContext("2d");
    // Canvas presentation can lag the engine's terminal event, and a progress
    // present can commit an earlier frame while another chunk is still clear (#0b0f17).
    let last;
    for (let frame=0;frame<120;frame++) {
      await new Promise(requestAnimationFrame);
      ctx.drawImage(canvas,0,0);
      const rgba = ctx.getImageData(0,0,8,8).data;
      last = rgba;
      let complete = rgba[0] === 10 && rgba[16] === 50 && rgba[128] === 100 && rgba[252] === 201;
      for (let i = 0; complete && i < rgba.length; i += 4) {
        if (rgba[i] === 11 && rgba[i + 1] === 15 && rgba[i + 2] === 23) complete = false;
      }
      if (complete) return [...rgba];
    }
    if (last) return [...last];
    throw Error("No complete frame presented");
  }, render);
  verify(requests,pixels);
});
