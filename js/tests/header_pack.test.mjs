import assert from "node:assert/strict";
import { test } from "node:test";
import { HeaderPackClient, discoverHeaderPack, embeddedHeaderPack, urlKey } from "../stac/header-pack.js";
import { createRequestContext } from "../host/request_context.js";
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

test("warm directory and page cache avoid re-fetching prefix or unchanged pages and invalidate on rev change", async () => {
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
  assert.equal(await client.read(viewport, {datetime, revision: '"v1"'}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);
  assert.equal(installed.length, 1);

  // Second warm read with same revision: 0 HTTP fetches (directory + page cached) and deduped install.
  assert.equal(await client.read(viewport, {datetime, revision: '"v1"'}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);
  assert.equal(installed.length, 1);

  // Third read after revision changes: invalidates directory + page cache, re-fetches prefix + page 1, and re-installs.
  revByte = 2;
  assert.equal(await client.read(viewport, {datetime, revision: '"v2"'}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927], [0, 16383], [32848, 32927]]);
  assert.equal(installed.length, 2);
});

test("warm directory cache serves another viewport page without re-fetching prefix and handles invalidate()", async () => {
  const {reads, fetchImpl} = store();
  const installed = [];
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    revision: '"v1"',
    install: (bytes, trust) => installed.push({bytes, trust}),
  });

  // Viewport 1 hits page 1 (antimeridian). Fetches prefix + page 1.
  assert.equal(await client.read(viewport, {datetime}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);
  assert.equal(installed.length, 1);

  // Viewport 2 hits page 0 ([-5, -5, 5, 5]). Reuses cached directory: only fetches page 0!
  assert.equal(await client.read([-1, -1, 1, 1], {datetime}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927], [32768, 32847]]);
  assert.equal(installed.length, 2);

  // Explicit invalidate() forces prefix + page re-fetch and re-install.
  client.invalidate();
  assert.equal(await client.read(viewport, {datetime}), 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927], [32768, 32847], [0, 16383], [32848, 32927]]);
  assert.equal(installed.length, 3);
});

test("per-session install dedup isolates sessions, coalesces concurrent reads, and retries after install error", async () => {
  const {reads, fetchImpl} = store();
  const sessionAInstalls = [], sessionBInstalls = [];
  const sessionA = { id: "engine-a" };
  const sessionB = { id: "engine-b" };

  let failOnce = true;
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    revision: '"v1"',
    install: async (bytes, trust) => {
      if (failOnce) {
        failOnce = false;
        throw new Error("transient install failure");
      }
      sessionAInstalls.push({bytes, trust});
    },
  });

  // Failed install does not poison session dedup; retry succeeds from cached directory + page with 0 extra RTTs.
  await assert.rejects(client.read(viewport, {datetime, session: sessionA}), /transient install failure/);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);
  assert.equal(sessionAInstalls.length, 0);

  // Concurrent reads for the same session install the page exactly once.
  await Promise.all([
    client.read(viewport, {datetime, session: sessionA}),
    client.read(viewport, {datetime, session: sessionA}),
  ]);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);
  assert.equal(sessionAInstalls.length, 1);

  // A distinct destination session still receives the install, with 0 extra HTTP fetches.
  assert.equal(
    await client.read(viewport, {
      datetime,
      session: sessionB,
      install: (bytes, trust) => sessionBInstalls.push({bytes, trust}),
    }),
    1,
  );
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);
  assert.equal(sessionBInstalls.length, 1);

  // Repeat read for sessionB is deduped.
  assert.equal(
    await client.read(viewport, {
      datetime,
      session: sessionB,
      install: (bytes, trust) => sessionBInstalls.push({bytes, trust}),
    }),
    1,
  );
  assert.equal(sessionBInstalls.length, 1);
});

test("unversioned read detects remote v1 -> v2 revision change on a fresh session", async () => {
  let revByte = 1;
  const reads = [];
  const fetchImpl = async (_url, {headers}) => {
    const bytes = directory();
    bytes[48] = revByte;
    bytes[32848] = 21 + revByte;
    const v = new DataView(bytes.buffer);
    v.setUint32(128 + 64 + 52, crc(bytes.subarray(32848, 32928)), true);
    v.setUint32(124, crc(bytes.subarray(0, 124)), true);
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
  const sessionA = { id: "a" };
  const sessionB = { id: "b" };
  const installedA = [], installedB = [];
  const client = new HeaderPackClient("pack", { fetchImpl });

  // Unversioned read on sessionA sees v1.
  assert.equal(
    await client.read(viewport, { datetime, session: sessionA, install: (bytes) => installedA.push(bytes) }),
    1,
  );
  assert.equal(installedA.length, 1);
  assert.equal(installedA[0][48], 1);
  assert.equal(installedA[0][192], 22);

  // Remote pack switches from v1 -> v2; fresh sessionB without explicit revision must detect v2.
  revByte = 2;
  assert.equal(
    await client.read(viewport, { datetime, session: sessionB, install: (bytes) => installedB.push(bytes) }),
    1,
  );
  assert.equal(installedB.length, 1);
  assert.equal(installedB[0][48], 2);
  assert.equal(installedB[0][192], 23);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927], [0, 16383], [32848, 32927]]);
});

test("explicit v1 -> v2 -> v1 rollback re-installs v1 cleanly on the same session", async () => {
  let revByte = 1;
  const fetchImpl = async (_url, {headers}) => {
    const bytes = directory();
    bytes[48] = revByte;
    bytes[32848] = 21 + revByte;
    const v = new DataView(bytes.buffer);
    v.setUint32(128 + 64 + 52, crc(bytes.subarray(32848, 32928)), true);
    v.setUint32(124, crc(bytes.subarray(0, 124)), true);
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), bytes.length - 1);
    return new Response(bytes.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end}/${bytes.length}`,
        ETag: `"v${revByte}"`,
      },
    });
  };
  const session = { id: "engine-rollback" };
  const installed = [];
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    session,
    install: (bytes) => installed.push(bytes[48]),
  });

  assert.equal(await client.read(viewport, { datetime, revision: '"v1"' }), 1);
  assert.deepEqual(installed, [1]);

  revByte = 2;
  assert.equal(await client.read(viewport, { datetime, revision: '"v2"' }), 1);
  assert.deepEqual(installed, [1, 2]);

  // Roll back to v1 on the same session: must re-install v1 rather than skipping.
  revByte = 1;
  assert.equal(await client.read(viewport, { datetime, revision: '"v1"' }), 1);
  assert.deepEqual(installed, [1, 2, 1]);

  // Subsequent v1 read is deduped again.
  assert.equal(await client.read(viewport, { datetime, revision: '"v1"' }), 1);
  assert.deepEqual(installed, [1, 2, 1]);
});

test("concurrent cold reads coalesce to 1 prefix GET, 1 page GET, and 1 install", async () => {
  const bytes = directory();
  const reads = [];
  let releasePage;
  const pageGate = new Promise(resolve => { releasePage = resolve; });
  let pageRequests = 0;

  const fetchImpl = async (_url, {headers}) => {
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), bytes.length - 1);
    reads.push([start, end]);
    if (start > 0) {
      pageRequests++;
      await pageGate;
    }
    return new Response(bytes.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end}/${bytes.length}`,
        ETag: '"v1"',
      },
    });
  };

  let installs = 0;
  const session = { id: "cold-concurrent" };
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    session,
    install: async () => { installs++; },
  });

  const p1 = client.read(viewport, { datetime });
  const p2 = client.read(viewport, { datetime });
  // Yield until the single page GET is in flight.
  for (let i = 0; i < 10 && pageRequests === 0; i++) await Promise.resolve();
  assert.equal(pageRequests, 1);
  releasePage();

  assert.deepEqual(await Promise.all([p1, p2]), [1, 1]);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);
  assert.equal(installs, 1);
});

test("fetched pages stay within a byte budget, least recently used first out", async () => {
  const {reads, fetchImpl} = store();
  const client = new HeaderPackClient("pack", {fetchImpl, revision: '"v1"'});
  client._pageBudget = 160; // two of the three 80-byte pages
  const area = [[-1, -1, 1, 1], [176, -2, 179, 2], [174.2, -2, 174.8, 2]]; // pages 0, 1 and 2
  const at = area.map(() => 0);
  const read = async (i, session) => {
    // Page 2 is historical, so `datetime` keeps it out of page 1's area.
    await client.read(area[i], {session, datetime: i === 2 ? undefined : datetime, install: () => { at[i]++; }});
    const held = [...client.pageCache.values()].reduce((n, page) => n + page.byteLength, 0);
    assert.ok(held <= 160, `${held} bytes retained`);
  };
  await read(0, "a");
  await read(2, "a");
  await read(0, "b"); // a second session is served from the cache and refreshes page 0
  assert.equal(reads.length, 3); // the directory and two pages
  await read(1, "a");
  assert.deepEqual([...client.pageCache.keys()].map(k => k.split(":").at(-1)), ["0", "1"]);
  await read(0, "c");
  assert.equal(reads.length, 4);
  assert.deepEqual(at, [3, 1, 1]);

  // Dropping every page, on request or for a changed revision, returns the whole budget.
  const refill = async (session) => {
    await read(0, session);
    await read(1, session);
    assert.equal(client.pageCache.size, 2);
    assert.equal(client._pageBytes, 160);
  };
  client.invalidate();
  assert.equal(client._pageBytes, 0);
  await refill("d");
  client._cachedRev = "an older revision";
  client._directoryCache.clear();
  await refill("e");

  // A page larger than the whole budget is installed but not retained.
  client.invalidate();
  client._pageBudget = 79;
  await read(0, "a");
  assert.equal(at[0], 6);
  assert.equal(client.pageCache.size, 0);
});

test("#14: invalidation during directory load does not populate new generation pageCache or install", async () => {
  const bytes = directory();
  let releasePrefix;
  let prefixCalls = 0;
  const prefixGate = new Promise(resolve => { releasePrefix = resolve; });

  const fetchImpl = async (_url, {headers}) => {
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), bytes.length - 1);
    if (start === 0) {
      prefixCalls++;
      if (prefixCalls === 1) await prefixGate;
    }
    return new Response(bytes.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end}/${bytes.length}`,
        ETag: '"v1"',
      },
    });
  };

  let installs = 0;
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    install: () => { installs++; return true; },
  });

  const staleRead = client.read(viewport, { datetime });
  for (let i = 0; i < 5 && prefixCalls === 0; i++) await Promise.resolve();
  assert.equal(prefixCalls, 1);

  // Invalidate while directory prefix load is in flight.
  client.invalidate();
  releasePrefix();
  assert.equal(await staleRead, 0);
  assert.equal(client.pageCache.size, 0);
  assert.equal(installs, 0);

  // Subsequent read in the new generation populates cache and installs cleanly.
  assert.equal(await client.read(viewport, { datetime }), 1);
  assert.equal(client.pageCache.size, 1);
  assert.equal(installs, 1);
});

test("#14: aborting first of two shared readers does not abort second reader", async () => {
  const bytes = directory();
  let releasePrefix, releasePage;
  const prefixGate = new Promise(resolve => { releasePrefix = resolve; });
  const pageGate = new Promise(resolve => { releasePage = resolve; });
  const signals = [];

  const fetchImpl = async (_url, {headers, signal}) => {
    signals.push(signal);
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), bytes.length - 1);
    if (start === 0) await prefixGate;
    else await pageGate;
    signal?.throwIfAborted();
    return new Response(bytes.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end}/${bytes.length}`,
        ETag: '"v1"',
      },
    });
  };

  let installs = 0;
  const session = { id: "shared-abort" };
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    session,
    install: async () => { installs++; return true; },
  });

  const ac1 = new AbortController();
  const ac2 = new AbortController();
  const reason1 = new Error("reader 1 cancelled");

  const p1 = client.read(viewport, { datetime, signal: ac1.signal });
  const p2 = client.read(viewport, { datetime, signal: ac2.signal });
  for (let i = 0; i < 5 && signals.length === 0; i++) await Promise.resolve();
  assert.equal(signals.length, 1);

  // Abort reader 1 while directory load is in flight: reader 1 rejects, shared fetch stays alive.
  ac1.abort(reason1);
  await assert.rejects(p1, (err) => err === reason1);
  assert.equal(signals[0].aborted, false);

  releasePrefix();
  releasePage();
  assert.equal(await p2, 1);
  assert.equal(installs, 1);

  // Also verify independent waiter cancellation during shared page transfer + install.
  let releasePage0;
  const page0Gate = new Promise(resolve => { releasePage0 = resolve; });
  let page0Signal = null;
  client.fetchImpl = async (_url, {headers, signal}) => {
    page0Signal = signal;
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), bytes.length - 1);
    await page0Gate;
    signal?.throwIfAborted();
    return new Response(bytes.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Range": `bytes ${start}-${end}/${bytes.length}`,
        ETag: '"v1"',
      },
    });
  };

  const ac3 = new AbortController();
  const ac4 = new AbortController();
  const reason3 = new Error("reader 3 cancelled");
  const p3 = client.read([-1, -1, 1, 1], { datetime, revision: '"v1"', signal: ac3.signal });
  const p4 = client.read([-1, -1, 1, 1], { datetime, revision: '"v1"', signal: ac4.signal });
  for (let i = 0; i < 10 && !page0Signal; i++) await Promise.resolve();
  assert.ok(page0Signal);

  ac3.abort(reason3);
  await assert.rejects(p3, (err) => err === reason3);
  assert.equal(page0Signal.aborted, false);

  releasePage0();
  assert.equal(await p4, 1);
  assert.equal(installs, 2);
});

test("#14: installer returning false is treated as unsuccessful and retried on next read", async () => {
  const {reads, fetchImpl} = store();
  let calls = 0;
  const session = { id: "false-install-retry" };
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    revision: '"v1"',
    session,
    install: () => {
      calls++;
      return calls > 1;
    },
  });

  // First read: installer returns false -> must NOT cache installed=true.
  assert.equal(await client.read(viewport, { datetime }), 1);
  assert.equal(calls, 1);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);

  // Second read: retried from warm caches with 0 extra HTTP fetches, succeeds and caches true.
  assert.equal(await client.read(viewport, { datetime }), 1);
  assert.equal(calls, 2);
  assert.deepEqual(reads, [[0, 16383], [32848, 32927]]);

  // Third read: now deduped.
  assert.equal(await client.read(viewport, { datetime }), 1);
  assert.equal(calls, 2);
});

test("#14: abandoned directory and page fetches resolving late cannot overwrite a successful retry", async () => {
  const makePack = (revByte) => {
    const b = directory();
    b[48] = revByte;
    b[32848] = 20 + revByte;
    const v = new DataView(b.buffer);
    v.setUint32(128 + 64 + 52, crc(b.subarray(32848, 32928)), true);
    v.setUint32(124, crc(b.subarray(0, 124)), true);
    return b;
  };
  const packV1 = makePack(1);
  const packV2 = makePack(2);

  let releaseStalePrefix;
  const stalePrefixGate = new Promise(resolve => { releaseStalePrefix = resolve; });
  let prefixAttempt = 0;

  // Fetch implementation deliberately ignores AbortSignal on attempt 1 so it resolves late.
  const fetchImpl = async (_url, {headers}) => {
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), packV1.length - 1);
    if (start === 0) {
      prefixAttempt++;
      if (prefixAttempt === 1) {
        await stalePrefixGate;
        return new Response(packV1.slice(start, end + 1), {
          status: 206,
          headers: { "Content-Range": `bytes ${start}-${end}/${packV1.length}`, ETag: '"v1"' },
        });
      }
    }
    return new Response(packV2.slice(start, end + 1), {
      status: 206,
      headers: { "Content-Range": `bytes ${start}-${end}/${packV2.length}`, ETag: '"v2"' },
    });
  };

  const installedRevs = [];
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    install: (bytes) => { installedRevs.push(bytes[48]); return true; },
  });

  // Start reader 1 and abort it (last waiter abandoned -> opSignal aborts, removed from _directoryInFlight).
  const ac1 = new AbortController();
  const p1 = client.read(viewport, { datetime, signal: ac1.signal });
  for (let i = 0; i < 5 && prefixAttempt === 0; i++) await Promise.resolve();
  assert.equal(prefixAttempt, 1);
  ac1.abort(new Error("abandoned"));
  await assert.rejects(p1, /abandoned/);

  // Retry succeeds with v2 and caches v2 directory + page.
  assert.equal(await client.read(viewport, { datetime }), 1);
  assert.deepEqual(installedRevs, [2]);
  assert.equal(client._directoryCache.get("pack").validator, '"v2"');

  // Now release the abandoned v1 prefix fetch that ignored abort: must NOT overwrite v2 cache.
  releaseStalePrefix();
  for (let i = 0; i < 10; i++) await Promise.resolve();
  assert.equal(client._directoryCache.get("pack").validator, '"v2"');
  assert.equal(client.pageCache.size, 1);
  const cachedKey = [...client.pageCache.keys()][0];
  assert.ok(cachedKey.startsWith('"v2":'));
});

test("#14: aborting during in-flight install rejects waiter immediately without allowing duplicate concurrent installs", async () => {
  const {fetchImpl} = store();
  let releaseInstall;
  const installGate = new Promise(resolve => { releaseInstall = resolve; });
  let installCalls = 0;
  const session = { id: "cancel-during-install" };

  const client = new HeaderPackClient("pack", {
    fetchImpl,
    revision: '"v1"',
    session,
    install: async () => {
      installCalls++;
      await installGate;
      return true;
    },
  });

  const ac1 = new AbortController();
  const reason1 = new Error("abort during install");
  const p1 = client.read(viewport, { datetime, signal: ac1.signal });
  for (let i = 0; i < 20 && installCalls === 0; i++) await Promise.resolve();
  assert.equal(installCalls, 1);

  // Abort waiter 1 while install() is already running: rejects immediately, keeps install pending.
  ac1.abort(reason1);
  await assert.rejects(p1, (err) => err === reason1);

  // Reader 2 arrives while install #1 is still in flight: must join it rather than starting install #2.
  const p2 = client.read(viewport, { datetime });
  for (let i = 0; i < 10; i++) await Promise.resolve();
  assert.equal(installCalls, 1);

  releaseInstall();
  assert.equal(await p2, 1);
  assert.equal(installCalls, 1);

  // Subsequent read is deduped.
  assert.equal(await client.read(viewport, { datetime }), 1);
  assert.equal(installCalls, 1);
});

test("#16c: rev-1 suspended page completing after rev-2 force-refresh does not install or corrupt pageCache", async () => {
  const makePack = (revByte) => {
    const b = directory();
    b[48] = revByte;
    b[32848] = 20 + revByte;
    const v = new DataView(b.buffer);
    v.setUint32(128 + 64 + 52, crc(b.subarray(32848, 32928)), true);
    v.setUint32(124, crc(b.subarray(0, 124)), true);
    return b;
  };
  const packV1 = makePack(1);
  const packV2 = makePack(2);

  let releaseV1Page;
  const v1PageGate = new Promise(resolve => { releaseV1Page = resolve; });
  let v1PageStarted = false;
  let activePack = packV1;
  let activeEtag = '"v1"';

  const fetchImpl = async (_url, {headers}) => {
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), activePack.length - 1);
    const pack = activePack;
    const etag = activeEtag;
    if (etag === '"v1"' && start > 0) {
      v1PageStarted = true;
      await v1PageGate;
    }
    return new Response(pack.slice(start, end + 1), {
      status: 206,
      headers: { "Content-Range": `bytes ${start}-${end}/${pack.length}`, ETag: etag },
    });
  };

  const installedRevs = [];
  const session = { id: "rev-fence" };
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    session,
    install: (bytes) => { installedRevs.push(bytes[48]); return true; },
  });

  // 1. Reader 1 loads rev-1 directory, then suspends on rev-1 page fetch.
  const p1 = client.read(viewport, { datetime });
  for (let i = 0; i < 20 && !v1PageStarted; i++) await Promise.resolve();
  assert.equal(v1PageStarted, true);

  // 2. Server advances to rev-2; Reader 2 force-refreshes and installs rev-2 cleanly.
  activePack = packV2;
  activeEtag = '"v2"';
  assert.equal(await client.read(viewport, { datetime, forceRefresh: true }), 1);
  assert.deepEqual(installedRevs, [2]);
  assert.equal(client.pageCache.size, 1);
  assert.ok([...client.pageCache.keys()][0].startsWith('"v2":'));

  // 3. Release suspended rev-1 page: must NOT install after rev-2 or corrupt pageCache.
  releaseV1Page();
  assert.equal(await p1, 0);
  assert.deepEqual(installedRevs, [2]);
  assert.equal(client.pageCache.size, 1);
  assert.ok([...client.pageCache.keys()][0].startsWith('"v2":'));
});

test("#16c P1: suspended v1 directory fetch finishing after v2 force-refresh cannot roll back v2", async () => {
  const makePack = (revByte) => {
    const b = directory();
    b[48] = revByte;
    b[32848] = 20 + revByte;
    const v = new DataView(b.buffer);
    v.setUint32(128 + 64 + 52, crc(b.subarray(32848, 32928)), true);
    v.setUint32(124, crc(b.subarray(0, 124)), true);
    return b;
  };
  const packV1 = makePack(1);
  const packV2 = makePack(2);

  let releaseV1Dir;
  const v1DirGate = new Promise(resolve => { releaseV1Dir = resolve; });
  let v1DirStarted = false;
  let activePack = packV1;
  let activeEtag = '"v1"';

  const fetchImpl = async (_url, {headers}) => {
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), activePack.length - 1);
    const pack = activePack;
    const etag = activeEtag;
    if (etag === '"v1"' && start === 0) {
      v1DirStarted = true;
      await v1DirGate;
    }
    return new Response(pack.slice(start, end + 1), {
      status: 206,
      headers: { "Content-Range": `bytes ${start}-${end}/${pack.length}`, ETag: etag },
    });
  };

  const installedRevs = [];
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    install: (bytes) => { installedRevs.push(bytes[48]); return true; },
  });

  // 1. Reader 1 starts loading v1 directory and suspends before receiving prefix.
  const p1 = client.read(viewport, { datetime });
  for (let i = 0; i < 20 && !v1DirStarted; i++) await Promise.resolve();
  assert.equal(v1DirStarted, true);

  // 2. Server moves to v2; Reader 2 force-refreshes and commits v2.
  activePack = packV2;
  activeEtag = '"v2"';
  assert.equal(await client.read(viewport, { datetime, forceRefresh: true }), 1);
  assert.deepEqual(installedRevs, [2]);
  assert.equal(client._directoryCache.get("pack").validator, '"v2"');

  // 3. Release suspended v1 directory response: must NOT overwrite v2 cache or install v1.
  releaseV1Dir();
  assert.equal(await p1, 0);
  assert.deepEqual(installedRevs, [2]);
  assert.equal(client._directoryCache.get("pack").validator, '"v2"');
  assert.equal(client.pageCache.size, 1);
  assert.ok([...client.pageCache.keys()][0].startsWith('"v2":'));
});

test("#16c P2: A->B->A revision cycle starts a fresh install instead of joining a stale A op", async () => {
  const makePack = (revByte) => {
    const b = directory();
    b[48] = revByte;
    b[32848] = 20 + revByte;
    const v = new DataView(b.buffer);
    v.setUint32(128 + 64 + 52, crc(b.subarray(32848, 32928)), true);
    v.setUint32(124, crc(b.subarray(0, 124)), true);
    return b;
  };
  const packA = makePack(1);
  const packB = makePack(2);

  let releaseStaleAPage;
  const staleAPageGate = new Promise(resolve => { releaseStaleAPage = resolve; });
  let aPageCalls = 0;
  let activePack = packA;
  let activeEtag = '"vA"';

  const fetchImpl = async (_url, {headers}) => {
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    const start = Number(s), end = Math.min(Number(e), activePack.length - 1);
    const pack = activePack;
    const etag = activeEtag;
    if (etag === '"vA"' && start > 0) {
      aPageCalls++;
      if (aPageCalls === 1) await staleAPageGate;
    }
    return new Response(pack.slice(start, end + 1), {
      status: 206,
      headers: { "Content-Range": `bytes ${start}-${end}/${pack.length}`, ETag: etag },
    });
  };

  const installedRevs = [];
  const sessionA = { id: "session-A" };
  const sessionB = { id: "session-B" };
  const client = new HeaderPackClient("pack", {
    fetchImpl,
    install: (bytes) => { installedRevs.push(bytes[48]); return true; },
  });

  // 1. Reader 1 starts rev A on sessionA and suspends on its page fetch.
  const pA1 = client.read(viewport, { datetime, session: sessionA });
  for (let i = 0; i < 20 && aPageCalls === 0; i++) await Promise.resolve();
  assert.equal(aPageCalls, 1);

  // 2. Server switches to rev B; Reader 2 force-refreshes rev B on sessionB.
  activePack = packB;
  activeEtag = '"vB"';
  assert.equal(await client.read(viewport, { datetime, session: sessionB, forceRefresh: true }), 1);
  assert.deepEqual(installedRevs, [2]);

  // 3. Server rolls back to rev A; Reader 3 force-refreshes rev A on sessionA.
  // Must NOT join pA1's still-suspended op (which would deadlock until staleAPageGate releases).
  activePack = packA;
  activeEtag = '"vA"';
  assert.equal(await client.read(viewport, { datetime, session: sessionA, forceRefresh: true }), 1);
  assert.deepEqual(installedRevs, [2, 1]);
  assert.equal(aPageCalls, 2);

  // 4. Releasing the obsolete first rev-A page resolves pA1 with 0 and does not re-install.
  releaseStaleAPage();
  assert.equal(await pA1, 0);
  assert.deepEqual(installedRevs, [2, 1]);
});

// ---------------------------------------------------------------------------------------------
// Access scopes and versioned identity (#264)
// ---------------------------------------------------------------------------------------------

const packedUrl = pack => {
  const v = new DataView(pack.buffer, pack.byteOffset, pack.byteLength);
  return new TextDecoder().decode(pack.subarray(192 + 80, 192 + 80 + v.getUint16(192 + 52, true)));
};

test("versioned assets keep their version selector in the claim key; signatures never enter it", () => {
  assert.equal(urlKey("https://b/k.tif?X-Amz-Signature=SECRET&versionId=2#f"), "https://b/k.tif?versionId=2");
  assert.equal(urlKey("https://b/k.tif?sig=s&snapshot=t&generation=7"), "https://b/k.tif?generation=7&snapshot=t");
  assert.equal(urlKey("https://b/k.tif?VersionId=3&se=x"), "https://b/k.tif?VersionId=3");
  const item = (href) => ({ id: "item", assets: { data: { href } } });
  const header = { payload: new Uint8Array(16), size: 4096, validator: '"e"' };
  const v1 = embeddedHeaderPack(item("https://b/k.tif?versionId=1&X-Amz-Signature=SECRET"), "data", header);
  const v2 = embeddedHeaderPack(item("https://b/k.tif?versionId=2&X-Amz-Signature=SECRET"), "data", header);
  const plain = embeddedHeaderPack(item("https://b/k.tif?X-Amz-Signature=SECRET"), "data", header);
  assert.equal(packedUrl(v1), "https://b/k.tif?versionId=1");
  assert.equal(packedUrl(v2), "https://b/k.tif?versionId=2");
  assert.equal(packedUrl(plain), "https://b/k.tif");
  for (const pack of [v1, v2, plain]) assert.ok(!new TextDecoder().decode(pack).includes("SECRET"));
});

test("a scoped pack client installs with its scope, bypasses the HTTP cache when protected, and closes decisively", async () => {
  const bytes = directory(), inits = [], installed = [];
  let gate = Promise.resolve();
  const fetchImpl = async (_url, init) => {
    inits.push(init);
    const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
    const start = Number(s), end = Math.min(Number(e), bytes.length - 1);
    if (start) await gate;
    return new Response(bytes.slice(start, end + 1), { status: 206, headers: {
      "Content-Range": `bytes ${start}-${end}/${bytes.length}`, ETag: '"v1"' } });
  };
  const requests = createRequestContext({ routes: [{ id: "tenant", match: "https://private.example/" }] });
  const client = new HeaderPackClient("https://private.example/pack", { fetchImpl, requests,
    install: (b, trust, scope) => installed.push({ trust, scope }) });
  // First read completes: the install carries the scope id; every request bypasses the HTTP cache.
  assert.equal(await client.read(viewport, { datetime }), 1);
  assert.deepEqual(installed, [{ trust: "verified", scope: { scopeId: requests.scopeId } }]);
  assert.ok(inits.every(init => init.cache === "no-store"));
  assert.ok(client.pageCache.size > 0);

  // A read stalled mid-page when the scope closes rejects, caches nothing and installs nothing.
  let stall;
  gate = new Promise(resolve => { stall = resolve; });
  const pending = client.read([-4, -4, 4, 4], { datetime, forceRefresh: true });
  const settled = pending.then(() => "resolved", e => e.name);
  await new Promise(r => setImmediate(r));
  const closing = requests.close();
  stall();
  assert.notEqual(await settled, "resolved");
  await closing;
  assert.equal(client.pageCache.size, 0);
  assert.equal(installed.length, 1);
  await assert.rejects(client.read(viewport, { datetime }), { name: "RequestContextClosedError" });
  assert.throws(() => new HeaderPackClient("https://private.example/pack", { fetchImpl, requests, install() {} }),
    { name: "RequestContextClosedError" });
});
