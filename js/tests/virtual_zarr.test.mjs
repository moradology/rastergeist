// Build with scripts/build-wasm.sh /tmp/virtual.wasm format-virtual-zarr,
// then set RG_VIRTUAL_WASM to that artifact for the optional worker witness.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { gzipSync } from "node:zlib";
import { compileFormula } from "../host/expr.js";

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
  await send({type:"init",canvas:{getContext: type => type === "2d" ? ctx : null}});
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
      worker.postMessage({type:"init",canvas:off},[off]);
    });
    const ctx = new OffscreenCanvas(8,8).getContext("2d");
    // Canvas presentation can lag the engine's terminal event.
    for (let frame=0;frame<120;frame++) {
      await new Promise(requestAnimationFrame);
      ctx.drawImage(canvas,0,0);
      const rgba = ctx.getImageData(0,0,8,8).data;
      if (rgba[0] === 10 && rgba[252] === 201) return [...rgba];
    }
    throw Error("No complete frame presented");
  }, render);
  verify(requests,pixels);
});
