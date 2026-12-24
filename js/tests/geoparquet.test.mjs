import test from "node:test";
import assert from "node:assert/strict";
import { GeoParquetBackend } from "../stac/geoparquet.js";
import { LazyStacCatalog, StacApiBackend, bboxTo3857 } from "../stac/mosaic.js";
import { embeddedHeaderPack } from "../stac/header-pack.js";

const url = "https://catalog.example/items.parquet";
const bbox = [-2, -2, 2, 2], time = "2025-01-01/2025-12-31";
const stats = (low, high) => ({ min: low, max: high });
function partition() {
  const bytes = new Uint8Array(4096);
  bytes.set([80,65,82,49]); bytes.set([80,65,82,49], bytes.length-4);
  const view = new DataView(bytes.buffer);
  view.setUint32(bytes.length-8, 8, true);
  const reads = [], manifest = { partitions: [{url, size: bytes.length, validator:'"p1"'}] };
  let version = '"p1"';
  const fetchImpl = async (href, {headers, signal}) => {
    signal?.throwIfAborted();
    assert.equal(href, url);
    assert.deepEqual(Object.keys(headers), ["Range"]);
    const [,a,b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(a), end = Number(b);
    reads.push([start,end]);
    return new Response(bytes.slice(start, end+1), {status: 206, headers:{
      ETag: version, "Content-Range": `bytes ${a}-${b}/${bytes.length}`,
    }});
  };
  return {bytes, reads, manifest, fetchImpl, change(v) { version = v; }};
}

const item = (id, fields = {}) => ({
  id, collection: "optical", bbox: {xmin:-1,ymin:-1,xmax:1,ymax:1},
  geometry: {type:"Polygon",coordinates:[[[-1,-1],[1,-1],[1,1],[-1,-1]]]},
  datetime:new Date("2025-03-02T18:00:00Z"), "eo:cloud_cover":5,
  assets: {red:{href:"https://bucket.example/red.tif?sig=xyz","file:size":120,"file:etag":'"red-v1"'}},
  ...fields,
});
function snapshot() {
  const raw = new Uint8Array(40), v = new DataView(raw.buffer);
  raw[0] = 1; v.setUint32(4,28,true); v.setUint32(8,1,true); v.setUint32(24,4,true);
  raw.set([73,73,42,0],32);
  return raw;
}
function reader(rows, columns = ["id","collection","bbox","datetime","eo:cloud_cover","assets"]) {
  return {
    parses:0, calls:[],
    readFooter(b) {
      this.parses++;
      assert.equal(new TextDecoder().decode(b.slice(-4)), "PAR1");
      return {columns, rowGroups:[{rowStart:0,rowEnd:rows.length}]};
    },
    async readRows(file, _, window, projected) {
      this.calls.push({window, projected});
      const requests = [file.slice(4, 32), file.slice(32, 48)];
      if (projected.includes("rg:headers")) requests.push(file.slice(48,88));
      const data = await Promise.all(requests);
      return rows.slice(window.rowStart,window.rowEnd).map(row => projected.includes("rg:headers")
        ? {...row, "rg:headers":{red:new Uint8Array(data[2])}} : row);
    },
  };
}

test("partition, row group, indexed page and exact row pruning keep interval-valued STAC items", async () => {
  const store = partition();
  store.manifest.partitions.unshift({url:"bad-space",size:12,bbox:[45,40,70,60]},
    {url:"bad-time",size:12,datetime:["2001-01-01","2002-01-01"]});
  const rows = [
    item("group-space"),item("group-time"),item("group-cloud"),item("page-cloud"),item("page-space"),
    item("instant"),item("interval",{datetime:null,start_datetime:"2024-01-01",end_datetime:"2026-01-01"}),
    item("too-cloudy",{"eo:cloud_cover":35}),item("missing-cloud",{"eo:cloud_cover":null}),
    item("old",{datetime:"2024-01-01"}),item("elsewhere",{bbox:[150,0,160,5]}),item("foreign",{collection:"other"}),
  ];
  const api = reader(rows,["id","bbox","assets","datetime","collection","geometry","eo:cloud_cover","proj:code",
    "start_datetime","end_datetime","raster:bands","grid:code","rg:headers","irrelevant"]);
  const original = api.readFooter.bind(api);
  api.readFooter = b => ({...original(b), rowGroups:[
    {rowStart:0,rowEnd:1,stats:{"bbox.xmin":stats(60,65),"bbox.xmax":stats(70,80)}},
    {rowStart:1,rowEnd:2,stats:{datetime:{...stats("1991-01-01","1999-01-01"),nullCount:0}}},
    {rowStart:2,rowEnd:3,stats:{"eo:cloud_cover":stats(20,30)}},
    {rowStart:3,rowEnd:12,stats:{datetime:{...stats("2001-01-01","2002-01-01"),nullCount:1}}},
  ]});
  const pageReads = [];
  api.readPageIndex = async (file, _, group, columns) => {
    pageReads.push(group.rowStart);
    assert.ok(columns.includes("bbox.ymin"));
    await Promise.all([file.slice(160,176), file.slice(176,192)]);
    return [{rowStart:3,rowEnd:4,stats:{"eo:cloud_cover":stats(80,90)}},
      {rowStart:4,rowEnd:5,stats:{"bbox.ymin":stats(20,25)}},{rowStart:5,rowEnd:12}];
  };
  const backend = new GeoParquetBackend({...store,reader:api});
  const result = await backend.search({bbox, datetime:time, collections:["optical"],query:{"eo:cloud_cover":{lte:10}},limit:1});
  assert.equal(result.complete,true); assert.equal(result.numberMatched,2);
  assert.deepEqual(result.features.map(f=>f.id),["instant","interval"]);
  assert.equal(result.features[0].properties.datetime,"2025-03-02T18:00:00.000Z");
  assert.deepEqual(result.features[0].bbox,[-1,-1,1,1]);
  assert.equal(result.features[0].geometry.type,"Polygon");
  assert.deepEqual(pageReads,[3]); assert.deepEqual(api.calls[0].window,{rowStart:5,rowEnd:12});
  assert.deepEqual(api.calls[0].projected,["id","bbox","assets","datetime","collection","geometry","eo:cloud_cover","proj:code",
    "start_datetime","end_datetime","raster:bands","grid:code"]);
  assert.deepEqual(store.reads,[[4,4095],[160,191],[4,47]]);
});

test("footer cache reuses a pinned revision and reparses when the manifest validator changes", async () => {
  const store = partition(), api = reader([item("a")]);
  const backend = new GeoParquetBackend({...store,reader:api});
  await backend.search({bbox});
  await backend.search({bbox});
  assert.equal(api.parses,1); assert.deepEqual(store.reads.slice(2),[[4,47]]);
  store.manifest.partitions[0].validator = '"p2"'; store.change('"p2"');
  await backend.search({bbox});
  assert.equal(api.parses,2); assert.deepEqual(store.reads.slice(3),[[4,4095],[4,47]]);
});

test("without a manifest validator the trailer is rechecked before sharing the decoded footer", async () => {
  const store = partition(), api = reader([item("a")]);
  delete store.manifest.partitions[0].validator;
  const backend = new GeoParquetBackend({...store,reader:api});
  await backend.search({}); await backend.search({});
  assert.equal(api.parses,1); assert.deepEqual(store.reads.slice(2),[[4088,4095],[4,47]]);
  store.change('"p2"'); await backend.search({}); assert.equal(api.parses,2);
});

test("embedded asset payload reaches the pack installer in the projected row GET and complete suppresses gap fill", async () => {
  const store = partition(), api = reader([item("one")],["id","collection","bbox","assets","rg:headers"]);
  store.bytes.set(snapshot(),48);
  let calls = 0;
  class CountingBackend extends GeoParquetBackend {
    search(req,opts) { calls++; return super.search(req,opts); }
  }
  const installed = [], backend = new CountingBackend({...store,reader:api});
  const catalog = new LazyStacCatalog({backend,collections:["optical"],limit:1,padFraction:0,
    installHeaderPack:(bytes,trust) => installed.push({bytes,trust})});
  const bounds = bboxTo3857(bbox);
  assert.equal((await catalog.ensureCoverage(bounds)).totalCached,1);
  assert.equal(catalog.isCovered(bounds),true);
  assert.equal(calls,1); assert.equal(installed.length,1);
  const {bytes,trust} = installed[0], view = new DataView(bytes.buffer);
  assert.equal(trust,"verified"); assert.equal(new TextDecoder().decode(bytes.slice(0,4)),"RGPK");
  assert.equal(view.getBigUint64(192+32,true),120n);
  assert.equal(bytes[192+72],1);
  const strings = 192+view.getUint32(192+48,true), urlLen = view.getUint16(192+52,true);
  assert.equal(new TextDecoder().decode(bytes.slice(strings,strings+urlLen)),"https://bucket.example/red.tif");
  const offset = 192+view.getUint32(192+56,true);
  assert.deepEqual(bytes.slice(offset),snapshot());
  assert.deepEqual(store.reads,[[4,4095],[4,87]]);
  assert.equal(embeddedHeaderPack(item("x"),"red",new Uint8Array([0])),undefined);
});

test("unreadable footer retries through the configured API backend and preserves API completeness", async () => {
  const store = partition(), api = reader([]);
  store.bytes.fill(0,-4);
  let calls = 0;
  const fallbackBackend = new StacApiBackend("https://catalog.example/search",async (_,options) => {
    calls++;
    assert.deepEqual(JSON.parse(options.body),{bbox,limit:1});
    return Response.json({type:"FeatureCollection",features:[item("live")],links:[{rel:"next",href:"next"}]});
  });
  const req = {bbox,limit:1}, backend = new GeoParquetBackend({...store,reader:api,fallbackBackend});
  const page = await backend.search(req);
  assert.equal(calls,1); assert.equal(page.features[0].id,"live"); assert.equal(page.complete,undefined);
  await assert.rejects(new GeoParquetBackend({...store,reader:api}).search(req),/Parquet footer/);
  const controller = new AbortController(); controller.abort();
  await assert.rejects(backend.search(req,{signal:controller.signal}),{name:"AbortError"});
  assert.equal(calls,1);
});

test("URL manifest resolves relative partitions, and a crossing bbox survives inconclusive longitude statistics", async () => {
  const store = partition(), api = reader([item("date-line",{bbox:[176,-1,-175,1]})]);
  const original = api.readFooter.bind(api);
  api.readFooter = b => {
    const f = original(b);
    f.rowGroups[0].stats = {"bbox.xmin":stats(35,176),"bbox.xmax":stats(-175,38)};
    return f;
  };
  const manifest = "https://catalog.example/manifest.json";
  const backend = new GeoParquetBackend({reader:api,manifest,fetchImpl:(href,opts) =>
    href === manifest ? Promise.resolve(Response.json({partitions:[{...store.manifest.partitions[0],
      bbox:[175,-3,-170,3],url:"items.parquet"}]})) : store.fetchImpl(href,opts)});
  assert.deepEqual((await backend.search({bbox:[177,-1,179,1]})).features.map(f=>f.id),["date-line"]);
});

test("optional hyparquet peer decodes the native manifest fixture through the public backend", async t => {
  try { await import("hyparquet"); } catch (err) {
    if (err.code !== "ERR_MODULE_NOT_FOUND" || !err.message.includes("package 'hyparquet'")) throw err;
    t.skip("hyparquet optional peer is not installed");
    return;
  }
  const {readFile} = await import("node:fs/promises");
  const bytes = await readFile(new URL("../../crates/rg-index/tests/fixtures/catalog.parquet",import.meta.url));
  const reads = [];
  const backend = new GeoParquetBackend({
    manifest:{partitions:[{url,size:bytes.length,validator:'"v1"'}]},
    fetchImpl:async (_, {headers}) => {
      assert.deepEqual(Object.keys(headers),["Range"]);
      const [,a,b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
      const start = Number(a), end = Number(b);
      reads.push([start,end]);
      return new Response(bytes.subarray(start,end+1), {status:206,headers:{ETag:'"v1"',
        "Content-Range":`bytes ${start}-${end}/${bytes.length}`}});
    },
  });
  const fc = await backend.search({bbox:[-110,35,-101,41],datetime:"2023-01-01/2023-01-03",query:{"eo:cloud_cover":{lte:3}}});
  assert.deepEqual(fc.features.map(f => f.id),["scene-0"]);
  assert.deepEqual(fc.features[0].geometry,{type:"Point",coordinates:[-104,37.5]});
  assert.equal(fc.features[0].properties.datetime,"2023-01-01T00:00:00.000Z");
  assert.equal(fc.features[0].assets.red.href,"https://example.test/0.tif");
  assert.ok(reads.every(([start,end]) => end - start + 1 < bytes.length));
});

test("corrupt footer fallback routes LazyStacCatalog MultiPoint gap-fill through fallbackBackend", async () => {
  const store = partition(), api = reader([]);
  store.bytes.fill(0, -4);
  const requests = [];
  const fallbackBackend = new StacApiBackend("https://catalog.example/search", async (_, options) => {
    const body = JSON.parse(options.body);
    requests.push(body);
    if (requests.length === 1) {
      assert.ok(Array.isArray(body.bbox));
      return Response.json({
        type: "FeatureCollection",
        features: [item("west-half", { bbox: [-2, -2, 0, 2], geometry: undefined, datetime: "2025-03-02T18:00:00Z" })],
        links: [{ rel: "next", href: "https://catalog.example/search?page=2" }],
      });
    }
    assert.equal(body.intersects?.type, "MultiPoint");
    return Response.json({
      type: "FeatureCollection",
      features: [item("east-half", { bbox: [0, -2, 2, 2], geometry: undefined, datetime: "2025-03-01T18:00:00Z" })],
    });
  });
  const backend = new GeoParquetBackend({ ...store, reader: api, fallbackBackend });
  const catalog = new LazyStacCatalog({ backend, collections: ["optical"], limit: 1, padFraction: 0 });
  const bounds = bboxTo3857(bbox);
  const res = await catalog.ensureCoverage(bounds);
  assert.equal(requests.length, 2);
  assert.equal(requests[1].intersects.type, "MultiPoint");
  assert.equal(res.partial, false);
  assert.deepEqual(
    catalog.visibleItems(bounds).map(f => f.id).sort(),
    ["east-half", "west-half"],
  );
  // Without fallbackBackend, intersects still rejects with RangeError.
  const noFallback = new GeoParquetBackend({ ...store, reader: api });
  await assert.rejects(
    noFallback.search({ intersects: { type: "MultiPoint", coordinates: [[1, 0]] } }),
    RangeError,
  );
});

test("readRows and validator errors fall back to fallbackBackend while abort still rejects", async () => {
  const store = partition(), api = reader([item("ok")]);
  let fallbackCalls = 0;
  const fallbackBackend = new StacApiBackend("https://catalog.example/search", async () => {
    fallbackCalls++;
    return Response.json({ type: "FeatureCollection", features: [item("fallback-live")] });
  });

  // 1. readRows failure falls back to fallbackBackend.
  const failingRowsApi = {
    ...api,
    async readRows() { throw new Error("Parquet validator changed mid-read"); },
  };
  const backend = new GeoParquetBackend({ ...store, reader: failingRowsApi, fallbackBackend });
  const res = await backend.search({ bbox });
  assert.equal(fallbackCalls, 1);
  assert.equal(res.features[0].id, "fallback-live");

  // 2. Without fallbackBackend, readRows error propagates.
  await assert.rejects(
    new GeoParquetBackend({ ...store, reader: failingRowsApi }).search({ bbox }),
    /Parquet validator changed/,
  );

  // 3. partitions() failure falls back to fallbackBackend.
  const failingManifestBackend = new GeoParquetBackend({
    manifest: "https://catalog.example/bad-manifest.json",
    fetchImpl: async () => new Response("unavailable", { status: 503 }),
    reader: api,
    fallbackBackend,
  });
  const res2 = await failingManifestBackend.search({ bbox });
  assert.equal(fallbackCalls, 2);
  assert.equal(res2.features[0].id, "fallback-live");

  // 4. Aborted readRows still rejects with AbortError instead of falling back.
  const controller = new AbortController();
  const abortingApi = {
    ...api,
    async readRows() {
      controller.abort();
      throw new Error("aborted");
    },
  };
  await assert.rejects(
    new GeoParquetBackend({ ...store, reader: abortingApi, fallbackBackend }).search({ bbox }, { signal: controller.signal }),
    { name: "AbortError" },
  );
  assert.equal(fallbackCalls, 2);
});

test("sortby projects additional properties and sorts across groups after deduplication", async () => {
  const rows = [item("b", { rank: 2 }), item("z", { rank: 1 }), item("a", { rank: 2 }),
    item("absent"), item("a", { rank: 3 })];
  const api = reader(rows, ["id", "rank", "collection"]);
  api.readFooter = () => ({ columns: ["id", "rank", "collection"], rowGroups: [
    { rowStart: 0, rowEnd: 2 }, { rowStart: 2, rowEnd: 5 },
  ] });
  const backend = new GeoParquetBackend({ ...partition(), reader: api });
  const result = await backend.search({ sortby: [
    { field: "properties.rank", direction: "desc" }, { field: "id", direction: "asc" },
  ] });
  assert.deepEqual(result.features.map(f => f.id), ["a", "b", "z", "absent"]);
  assert.ok(api.calls.every(c => c.projected.includes("rank")));
});

test("datetime sort compares instants across offsets and leaves unsorted searches in file order", async () => {
  const api = reader([item("later", { datetime: "2025-02-01T01:00:00Z" }),
    item("earlier", { datetime: "2025-02-01T02:00:00+03:00" })]);
  const backend = new GeoParquetBackend({ ...partition(), reader: api });
  for (const direction of ["asc", "desc", undefined]) {
    const result = await backend.search(direction ? { sortby: [{ field: "properties.datetime", direction }] } : {});
    assert.deepEqual(result.features.map(f => f.id), direction === "asc" ? ["earlier", "later"] : ["later", "earlier"]);
  }
});

test("sort keys retain INT64 precision, fractional seconds and UTC offsets", async () => {
  for (const [field, later, earlier] of [
    ["rank", 10000000000000000n, 9999999999999999n],
    ["created", "2025-02-01T01:00:00Z", "2025-02-01T02:00:00+03:00"],
    ["datetime", "2025-02-01T01:00:00.000999Z", "2025-02-01T01:00:00.000001Z"],
  ]) {
    const api = reader([item("later", { [field]: later }), item("earlier", { [field]: earlier })], ["id", field]);
    const backend = new GeoParquetBackend({ ...partition(), reader: api });
    const result = await backend.search({ sortby: [{ field: "properties." + field, direction: "asc" }] });
    assert.deepEqual(result.features.map(f => f.id), ["earlier", "later"]);
    assert.doesNotThrow(() => JSON.stringify(result));
  }
});

test("a datetime below the millisecond prunes no partition or row group that holds it", async () => {
  const at = "2025-02-01T01:00:00";
  const store = partition(), api = reader([item("early", { datetime: `${at}.0001Z` }), item("late", { datetime: `${at}.0009Z` })]);
  store.manifest.partitions[0].datetime = [`${at}.0001Z`, `${at}.0009Z`];
  const original = api.readFooter.bind(api);
  api.readFooter = (b) => ({ ...original(b), rowGroups: [
    { rowStart: 0, rowEnd: 2, stats: { datetime: { ...stats(`${at}.0001Z`, `${at}.0009Z`), nullCount: 0 } } }] });
  const result = await new GeoParquetBackend({ ...store, reader: api }).search({ datetime: `${at}.0005Z/..` });
  assert.deepEqual(result.features.map(f => f.id), ["late"]);
});

test("footer tail-window hit completes in 1 RTT and large footer falls back to exact prefix range", async () => {
  // 1. Small footer fits inside a 64-byte tail window -> 1 RTT for footer.
  const smallBytes = new Uint8Array(1024);
  smallBytes.set([80, 65, 82, 49]);
  smallBytes.set([80, 65, 82, 49], smallBytes.length - 4);
  new DataView(smallBytes.buffer).setUint32(smallBytes.length - 8, 24, true);
  for (let i = 0; i < 24; i++) smallBytes[smallBytes.length - 8 - 24 + i] = i + 1;

  const smallReads = [];
  let parsedSmall;
  const smallBackend = new GeoParquetBackend({
    manifest: { partitions: [{ url, size: smallBytes.length, validator: '"s1"' }] },
    footerTailBytes: 64,
    fetchImpl: async (_, { headers }) => {
      const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
      const start = Number(a), end = Number(b);
      smallReads.push([start, end]);
      return new Response(smallBytes.slice(start, end + 1), {
        status: 206,
        headers: { ETag: '"s1"', "Content-Range": `bytes ${start}-${end}/${smallBytes.length}` },
      });
    },
    reader: {
      readFooter(b) {
        parsedSmall = b;
        return { columns: ["id", "collection"], rowGroups: [{ rowStart: 0, rowEnd: 1 }] };
      },
      async readRows() { return [item("small-hit")]; },
    },
  });
  const r1 = await smallBackend.search({});
  assert.deepEqual(r1.features.map(f => f.id), ["small-hit"]);
  assert.deepEqual(smallReads, [[960, 1023]]);
  assert.equal(parsedSmall.byteLength, 32);
  assert.equal(parsedSmall[0], 1);
  assert.equal(parsedSmall[23], 24);
  assert.equal(new TextDecoder().decode(parsedSmall.slice(-4)), "PAR1");

  // 2. Large footer (120 bytes + 8-byte trailer = 128 bytes > 64-byte tail) -> 2 RTTs, exact missing prefix only.
  const largeBytes = new Uint8Array(1024);
  largeBytes.set([80, 65, 82, 49]);
  largeBytes.set([80, 65, 82, 49], largeBytes.length - 4);
  new DataView(largeBytes.buffer).setUint32(largeBytes.length - 8, 120, true);
  for (let i = 0; i < 120; i++) largeBytes[largeBytes.length - 8 - 120 + i] = (i * 3) & 255;

  const largeReads = [];
  let parsedLarge;
  const largeBackend = new GeoParquetBackend({
    manifest: { partitions: [{ url, size: largeBytes.length, validator: '"l1"' }] },
    footerTailBytes: 64,
    fetchImpl: async (_, { headers }) => {
      const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
      const start = Number(a), end = Number(b);
      largeReads.push([start, end]);
      return new Response(largeBytes.slice(start, end + 1), {
        status: 206,
        headers: { ETag: '"l1"', "Content-Range": `bytes ${start}-${end}/${largeBytes.length}` },
      });
    },
    reader: {
      readFooter(b) {
        parsedLarge = b;
        return { columns: ["id", "collection"], rowGroups: [{ rowStart: 0, rowEnd: 1 }] };
      },
      async readRows() { return [item("large-fallback")]; },
    },
  });
  const r2 = await largeBackend.search({});
  assert.deepEqual(r2.features.map(f => f.id), ["large-fallback"]);
  // Tail read [960, 1023], then missing prefix [896, 959] (zero redundant overlap).
  assert.deepEqual(largeReads, [[960, 1023], [896, 959]]);
  assert.equal(parsedLarge.byteLength, 128);
  assert.deepEqual(parsedLarge, largeBytes.slice(896, 1024));
});

test("bounded concurrent partition reads preserve manifest-order duplicate precedence and support cancellation", async () => {
  const count = 6;
  const partBytes = new Uint8Array(256);
  partBytes.set([80, 65, 82, 49]);
  partBytes.set([80, 65, 82, 49], partBytes.length - 4);
  new DataView(partBytes.buffer).setUint32(partBytes.length - 8, 8, true);

  const partitions = Array.from({ length: count }, (_, i) => ({
    url: `https://catalog.example/p${i}.parquet`,
    size: partBytes.length,
    validator: `"v${i}"`,
  }));

  // Track concurrency and deliberately resolve later partitions BEFORE earlier ones.
  let inFlight = 0, maxInFlight = 0;
  const gates = Array.from({ length: count }, () => {
    let release;
    const promise = new Promise(r => { release = r; });
    return { promise, release };
  });
  const started = [];

  const fetchImpl = async (href, { headers, signal }) => {
    signal?.throwIfAborted();
    const idx = Number(/p(\d+)\.parquet$/.exec(href)[1]);
    started.push(idx);
    inFlight++;
    maxInFlight = Math.max(maxInFlight, inFlight);
    try {
      await gates[idx].promise;
      signal?.throwIfAborted();
      const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
      const start = Number(a), end = Number(b);
      return new Response(partBytes.slice(start, end + 1), {
        status: 206,
        headers: { ETag: `"v${idx}"`, "Content-Range": `bytes ${start}-${end}/${partBytes.length}` },
      });
    } finally {
      inFlight--;
    }
  };

  const rowsByUrl = new Map(partitions.map((p, i) => [p.url, [
    item("shared", { sourcePartition: i }),
    item(`only-${i}`, { sourcePartition: i }),
  ]]));
  const customReader = {
    readFooter() { return { columns: ["id", "collection", "sourcePartition"], rowGroups: [{ rowStart: 0, rowEnd: 2 }] }; },
    async readRows(file) { return rowsByUrl.get(file.url); },
  };

  const backend = new GeoParquetBackend({ manifest: { partitions }, reader: customReader, fetchImpl, concurrency: 4 });
  const searchPromise = backend.search({});
  // Allow microtasks to schedule the first wave of 4 workers.
  await new Promise(r => setTimeout(r, 10));
  assert.equal(inFlight, 4);
  assert.equal(maxInFlight, 4);
  assert.deepEqual(started, [0, 1, 2, 3]);

  // Complete partition 3 and 2 BEFORE partition 0 and 1!
  gates[3].release();
  gates[2].release();
  await new Promise(r => setTimeout(r, 10));
  assert.equal(maxInFlight, 4);
  // Release the rest.
  gates[5].release();
  gates[4].release();
  gates[1].release();
  gates[0].release();

  const res = await searchPromise;
  // Manifest-order commitment: "shared" must come from partition 0, and items appear in manifest order.
  assert.deepEqual(res.features.map(f => f.id), ["shared", "only-0", "only-1", "only-2", "only-3", "only-4", "only-5"]);
  assert.equal(res.features[0].properties.sourcePartition, 0);

  // Cancellation mid-flight aborts in-flight partition signals and never invokes fallbackBackend.
  const controller = new AbortController();
  let abortedSignals = 0, fallbackCalls = 0;
  const hangingBackend = new GeoParquetBackend({
    manifest: { partitions },
    reader: customReader,
    concurrency: 4,
    fallbackBackend: { search: async () => { fallbackCalls++; return { type: "FeatureCollection", features: [] }; } },
    fetchImpl: (_href, { signal }) => new Promise((_resolve, reject) => {
      signal.addEventListener("abort", () => {
        abortedSignals++;
        reject(signal.reason);
      }, { once: true });
    }),
  });
  const pending = hangingBackend.search({}, { signal: controller.signal });
  await new Promise(r => setTimeout(r, 10));
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
  assert.equal(abortedSignals, 4);
  assert.equal(fallbackCalls, 0);
});

test("#16d: aborting during header installation stops subsequent installs and rejects instead of returning complete", async () => {
  const partBytes = new Uint8Array(256);
  partBytes.set([80, 65, 82, 49]);
  partBytes.set([80, 65, 82, 49], partBytes.length - 4);
  new DataView(partBytes.buffer).setUint32(partBytes.length - 8, 8, true);

  const mkEmbedded = (tag) => {
    const raw = new Uint8Array(16);
    new DataView(raw.buffer).setUint32(0, 0x4b504752, true); // RGPK magic
    raw[4] = tag;
    return raw;
  };

  const partUrl = "https://catalog.example/headers.parquet";
  const makeBackend = (installHeaderPack) => new GeoParquetBackend({
    manifest: { partitions: [{ url: partUrl, size: partBytes.length, validator: '"h1"' }] },
    fetchImpl: async (_href, { headers }) => {
      const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
      const start = Number(a), end = Number(b);
      return new Response(partBytes.slice(start, end + 1), {
        status: 206,
        headers: { ETag: '"h1"', "Content-Range": `bytes ${start}-${end}/${partBytes.length}` },
      });
    },
    reader: {
      readFooter() {
        return {
          columns: ["id", "collection", "assets", "rg:headers"],
          rowGroups: [{ rowStart: 0, rowEnd: 2 }],
        };
      },
      async readRows() {
        return [
          {
            ...item("scene-1"),
            assets: { red: { href: "https://data.example/1.tif" } },
            "rg:headers": { red: mkEmbedded(1) },
          },
          {
            ...item("scene-2"),
            assets: { red: { href: "https://data.example/2.tif" } },
            "rg:headers": { red: mkEmbedded(2) },
          },
        ];
      },
    },
    installHeaderPack,
  });

  // Case 1: Abort fires synchronously during the first header install.
  const ac1 = new AbortController();
  const reason1 = new Error("abort during install 1");
  let installs1 = 0;
  const backend1 = makeBackend(async () => {
    installs1++;
    ac1.abort(reason1);
  });
  await assert.rejects(backend1.search({}, { signal: ac1.signal }), (err) => err === reason1);
  assert.equal(installs1, 1);

  // Case 2: Hung header install rejects promptly when caller aborts.
  const ac2 = new AbortController();
  const reason2 = new Error("abort hung install");
  let installs2 = 0;
  const backend2 = makeBackend(() => {
    installs2++;
    return new Promise(() => {});
  });
  const pending2 = backend2.search({}, { signal: ac2.signal });
  await new Promise(r => setTimeout(r, 10));
  assert.equal(installs2, 1);
  ac2.abort(reason2);
  await assert.rejects(pending2, (err) => err === reason2);
  assert.equal(installs2, 1);
});

test("#16d: hung readRows rejects promptly on timeoutMs without falling back", async () => {
  const partBytes = new Uint8Array(256);
  partBytes.set([80, 65, 82, 49]);
  partBytes.set([80, 65, 82, 49], partBytes.length - 4);
  new DataView(partBytes.buffer).setUint32(partBytes.length - 8, 8, true);

  let fallbackCalls = 0;
  const backend = new GeoParquetBackend({
    manifest: { partitions: [{ url: "https://catalog.example/hung.parquet", size: partBytes.length, validator: '"t1"' }] },
    fallbackBackend: { search: async () => { fallbackCalls++; return { type: "FeatureCollection", features: [] }; } },
    fetchImpl: async (_href, { headers }) => {
      const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
      const start = Number(a), end = Number(b);
      return new Response(partBytes.slice(start, end + 1), {
        status: 206,
        headers: { ETag: '"t1"', "Content-Range": `bytes ${start}-${end}/${partBytes.length}` },
      });
    },
    reader: {
      readFooter() {
        return { columns: ["id", "collection"], rowGroups: [{ rowStart: 0, rowEnd: 1 }] };
      },
      readRows() {
        return new Promise(() => {}); // uncooperative hung reader
      },
    },
  });

  const startedAt = Date.now();
  await assert.rejects(backend.search({}, { timeoutMs: 30 }), { name: "TimeoutError" });
  assert.ok(Date.now() - startedAt < 1000, "timeoutMs should reject promptly");
  assert.equal(fallbackCalls, 0);
});
