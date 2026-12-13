import assert from "node:assert/strict";
import { test } from "node:test";
import { HeaderPackClient, discoverHeaderPack, urlKey } from "../stac/header-pack.js";
import { LazyStacCatalog } from "../stac/mosaic.js";
import { responseHeaders } from "../host/fetch_timing.mjs";

function crc(data) {
  let c = -1;
  for (const byte of data) {
    c ^= byte;
    for (let i = 0; i < 8; i++) c = c >>> 1 ^ ((c & 1) ? 0x82f63b78 : 0);
  }
  return (~c) >>> 0;
}

// Three pages outside the directory GET. Page 2 spans the date line, page 3 is historical.
function directory() {
  const file = new Uint8Array(32768 + 3 * 80);
  const v = new DataView(file.buffer);
  file.set(new TextEncoder().encode("RGPK")); v.setUint16(4,1,true); v.setUint32(8,128,true);
  v.setUint32(12,3,true); v.setBigUint64(16,3n,true); v.setBigUint64(24,128n,true);
  v.setBigUint64(32,192n,true); v.setUint32(64,4326,true);
  const boxes = [[-5,-5,5,5],[175,-5,-175,5],[174,-6,-174,6]];
  boxes.forEach((box,index) => {
    const r = 128 + 64*index, off = 32768 + index*80;
    box.forEach((n,j) => v.setFloat32(r+4*j,n,true));
    v.setBigInt64(r+16,-86400000n,true); v.setBigInt64(r+24,index === 2 ? 0n : 86400000n,true);
    v.setBigUint64(r+32,BigInt(off),true); v.setBigUint64(r+40,80n,true);
    v.setUint32(r+48,1,true); file[off] = 20+index;
    v.setUint32(r+52,crc(file.subarray(off,off+80)),true);
  });
  v.setUint32(124,crc(file.subarray(0,124)),true);
  return file;
}
function store({change=false, corrupt=false} = {}) {
  const bytes = directory(), reads = [];
  return {reads, fetchImpl: async (_url,{headers}) => {
    assert.deepEqual(Object.keys(headers), ["Range"]);
    const [,s,e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e),bytes.length-1);
    reads.push([start,end]);
    const body = bytes.slice(start,end+1);
    if (corrupt && start) body[0] ^= 32;
    return new Response(body, {status:206, headers:{
      "Content-Range":`bytes ${start}-${end}/${bytes.length}`,
      ETag: change && start ? '"v2"' : '"v1"',
    }});
  }};
}
const viewport = [176,-2,179,2], datetime = "1970-01-01T01:00:00Z";

test("page client filters spatial and time hulls and delivers a standalone checksummed page", async () => {
  const {reads,fetchImpl} = store(), installed = [];
  const client = new HeaderPackClient("pack",{fetchImpl,install:(bytes,trust) => installed.push({bytes,trust})});
  assert.equal(await client.read(viewport,{datetime}),1);
  assert.deepEqual(reads,[[0,16383],[32848,32927]]);
  const {bytes,trust} = installed[0], v = new DataView(bytes.buffer);
  assert.equal(trust,"verified");
  assert.equal(v.getUint32(12,true),1); assert.equal(v.getBigUint64(160,true),192n);
  assert.equal(bytes[192],21);
  assert.equal(v.getUint32(124,true),crc(bytes.subarray(0,124)));
  assert.equal(v.getUint32(180,true),crc(bytes.subarray(192)));
});

test("changed validator and corrupt page are discarded before installation", async () => {
  for (const fault of [{change:true},{corrupt:true}]) {
    const {fetchImpl} = store(fault);
    let installs=0;
    const client = new HeaderPackClient("pack",{fetchImpl,install:() => installs++});
    await assert.rejects(client.read(viewport,{datetime}),/header pack/);
    assert.equal(installs,0);
  }
});

test("pack discovery is explicit and asset lookup ignores a signing query", () => {
  assert.equal(urlKey("https://bucket/key.tif?sig=secret#f"),"https://bucket/key.tif");
  assert.equal(discoverHeaderPack(undefined,{id:"scene",links:[]}),undefined);
  const collection = {id:"scene",links:[{rel:"self",href:"https://s/catalog/collection.json"},
    {rel:"rastergeist:header-pack",href:"cache/scene.rgpack"}]};
  assert.equal(discoverHeaderPack(undefined,collection),"https://s/catalog/cache/scene.rgpack");
  assert.equal(discoverHeaderPack(c => c.id + ".pack",collection),"https://s/catalog/scene.pack");
});

test("custom catalog backend supplies complete coverage without an HTTP search or pack probe", async () => {
  const requests=[];
  const backend={async search(req,opts) {
    requests.push(req);
    assert.ok(opts.signal);
    return {type:"FeatureCollection",features:[],complete:true};
  }};
  const cat = new LazyStacCatalog({backend, fetchImpl:() => {throw Error("unexpected HTTP request")}});
  const bounds=[1000,1000,2000,2000];
  await cat.readHeaderPacks(bounds,{},new AbortController().signal);
  assert.equal((await cat.ensureCoverage(bounds)).fetched,true);
  assert.ok(cat.isCovered(bounds));
  assert.equal(requests.length,1);
});

test("range headers preserve a 64-bit complete object length and a usable weak identity", () => {
  const h = (range,etag) => responseHeaders(new Response(null,{status:206,headers:{
    "Content-Range":range,ETag:etag,"Last-Modified":"Thu, 01 Jan 1970 00:00:02 GMT",
  }}),1n);
  assert.equal(h("bytes 2-3/9007199254740993",'"strong"').completeLength,9007199254740993n);
  assert.equal(h("bytes 2-3/4",'W/"weak"').validator,"Thu, 01 Jan 1970 00:00:02 GMT");
  assert.throws(() => h("bytes 2-3/*",'W/"weak"'), /Content-Range/);
});

test("page cache keyed by (pack_rev, page_idx) avoids re-fetching unchanged pages and invalidates on rev change", async () => {
  let revByte = 1;
  const reads = [];
  const fetchImpl = async (_url, {headers}) => {
    const bytes = directory();
    bytes[48] = revByte;
    new DataView(bytes.buffer).setUint32(124, crc(bytes.subarray(0, 124)), true);
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), bytes.length - 1);
    reads.push([start, end]);
    return new Response(bytes.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end}/${bytes.length}`,
        ETag: `"v${revByte}"`,
      },
    });
  };
  const installed = [];
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    install: (bytes, trust) => installed.push({bytes, trust}),
  });

  // First read: fetches prefix + page 1.
  assert.equal(await client.read(viewport, {datetime}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);

  // Second read with same pack_rev: fetches prefix only, serves page 1 from cache.
  assert.equal(await client.read(viewport, {datetime}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927], [0, 16383]]);

  // Third read after pack_rev changes: cache misses and re-fetches page 1.
  revByte = 2;
  assert.equal(await client.read(viewport, {datetime}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927], [0, 16383], [0, 16383], [32848, 32927]]);
  assert.equal(installed.length, 3);
});
