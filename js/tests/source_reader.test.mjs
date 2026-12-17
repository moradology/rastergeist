import assert from "node:assert/strict";
import test from "node:test";
import { parseHttpDateSecs, responseHeaders, wholeReader } from "../host/fetch_timing.mjs";
import { Abi } from "../host/abi.js";

test("whole GET never accepts partial content or exposes an over-limit chunk", async () => {
  const read = reader => reader.read();
  assert.throws(() => wholeReader(new Response("x", {status:206}), 1n, read), /200/);
  const body = new ReadableStream({start(c) {
    c.enqueue(Uint8Array.of(1,2));
    c.enqueue(Uint8Array.of(3,4));
    c.close();
  }});
  const next = wholeReader(new Response(body), 3n, read);
  assert.deepEqual((await next()).value, Uint8Array.of(1,2));
  await assert.rejects(next(), /byte limit/);
});

test("a stale ABI cannot silently interpret an explicit selection as a COG", () => {
  const stale = { x: {}, sourceCapabilities: Abi.prototype.sourceCapabilities };
  assert.throws(() => Abi.prototype.resolveSource.call(stale, "a.json", 1,
    {sourceKind:"kerchunk",selection:"temp"}), /virtual Zarr/);
  assert.throws(() => Abi.prototype.resolveSource.call(stale, "repo/", 1,
    {sourceKind:"icechunk",selection:"temp",branch:"main"}), /virtual Zarr/);
  assert.throws(() => Abi.prototype.resolveSource.call(stale, "a.json", 1,
    {sourceKind:"kerchunk",selection:"temp",branch:"main"}), /Kerchunk/);
  assert.throws(() => Abi.prototype.resolveSource.call(stale, "repo/", 1,
    {sourceKind:"icechunk",selection:"temp",branch:"main",tag:"v1"}), /mutually exclusive/);
});

test("strictRange exposes independent validators and refuses synthesized CORS ranges", () => {
  const fakeCors206 = {
    status: 206,
    type: "cors",
    headers: new Headers({ ETag: '"e1"', "Last-Modified": "Tue, 14 Nov 2023 22:13:20 GMT" }),
  };
  assert.throws(() => responseHeaders(fakeCors206, 1n, 0n, 15n, { strictRange: true }), /Content-Range/);
  const valid206 = {
    status: 206,
    type: "cors",
    headers: new Headers({
      "Content-Range": "bytes 0-15/32",
      "Content-Length": "16",
      ETag: '"e1"',
      "Last-Modified": "Tue, 14 Nov 2023 22:13:20 GMT",
    }),
  };
  const h = responseHeaders(valid206, 1n, 0n, 15n, { strictRange: true });
  assert.equal(h.etag, '"e1"');
  assert.equal(h.lastModifiedSecs, 1700000000n);
});

test("parseHttpDateSecs strictly validates RFC 9110 HTTP-dates and rejects pre-1970 timestamps", () => {
  assert.equal(parseHttpDateSecs("Tue, 14 Nov 2023 22:13:20 GMT"), 1700000000n);
  assert.equal(parseHttpDateSecs("Sunday, 06-Nov-94 08:49:37 GMT"), 784111777n);
  assert.equal(parseHttpDateSecs("Sun Nov  6 08:49:37 1994"), 784111777n);
  // Pre-1970 must return null, NEVER wrap to a huge u64!
  assert.equal(parseHttpDateSecs("Wed, 31 Dec 1969 23:59:59 GMT"), null);
  // Non-HTTP-date strings and invalid calendar dates must be rejected.
  for (const bad of ["2023-11-14T22:13:20Z", "1700000000", "not-a-date", "Tue, 30 Feb 2023 00:00:00 GMT", ""]) {
    assert.equal(parseHttpDateSecs(bad), null, `expected null for ${bad}`);
  }
  assert.throws(() => Abi.prototype.virtualResponseHeaders.call(
    { run() {} },
    { fetchId: 1n, status: 200, crStart: null, crEnd: null, len: null, validator: null, completeLength: null, etag: null, lastModifiedSecs: -1n }
  ), RangeError);
});

test("signed GeoZarr uses Range, HEAD, then exact Range on the child object",
  {timeout: 10000}, async t => {
  const { readFile } = await import("node:fs/promises");
  const { compileFormula } = await import("../host/expr.js");
  const wasm = await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url));
  const root = "https://tiles.test/data.zarr";
  const doc = Buffer.from(JSON.stringify({
    zarr_format:3, node_type:"array", data_type:"uint16", shape:[1,1], dimension_names:["y","x"],
    fill_value:0, chunk_grid:{name:"regular",configuration:{chunk_shape:[1,1]}},
    chunk_key_encoding:{name:"v2"}, codecs:[{name:"bytes",configuration:{endian:"little"}}]
  }));
  const observed = [], done = Promise.withResolvers();
  const scope = {location:new URL("https://tiles.test/worker.js"), postMessage(msg) {
    if (msg.type === "error") done.reject(Error(msg.message));
    if (msg.type === "done") done.resolve();
  }};
  globalThis.self = scope;
  globalThis.requestAnimationFrame = f => setImmediate(() => f(performance.now()));
  // The worker needs a real drawing surface: a 2D context, which paints through ImageData.
  globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, {data, width, height}); } };
  t.after(() => { delete globalThis.self; delete globalThis.requestAnimationFrame; delete globalThis.ImageData; });
  t.mock.method(globalThis, "fetch", async (href, opts) => {
    if (href.pathname.endsWith(".wasm")) return new Response(wasm, {headers:{"Content-Type":"application/wasm"}});
    observed.push([href.href, opts.method, new Headers(opts.headers).get("Range")]);
    if (opts.method === "HEAD") return new Response(null, {headers:{"Content-Length":"2", ETag:'"child"'}});
    const metadata = href.pathname.endsWith("/zarr.json");
    const bytes = metadata ? doc : Uint8Array.of(42,0);
    return new Response(bytes, {status:206,headers:{
      "Content-Range":`bytes 0-${bytes.length-1}/${bytes.length}`,ETag:metadata?'"root"':'"child"'
    }});
  });
  await import("../host/worker.js?head");
  const send = data => scope.onmessage({data});
  await send({type:"init",canvas:{getContext:kind=>kind === "2d" ? {fillRect() {}, putImageData() {}} : null}});
  await send({type:"run",sources:[root+"?sig=abc"],irBytes:compileFormula("b0",{b0:0}),
    width:1,height:1,arenaBytes:1<<24,vmin:0,vmax:255,rampKind:0,slowMo:"off"});
  await done.promise;
  assert.deepEqual(observed,[
    [root+"/zarr.json?sig=abc","GET","bytes=0-4194303"],
    [root+"/0.0?sig=abc","HEAD",null],
    [root+"/0.0?sig=abc","GET","bytes=0-1"]
  ]);
});
