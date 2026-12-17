// Request hooks (#265): route matching, exact-operation signing, single-flight 401/403 refresh,
// the worker-side agent and its MessagePort broker, and caller-thread discovery (STAC search,
// GeoParquet, header packs) across several origins.
// Run: node --test js/tests/request_hooks.test.mjs

import assert from "node:assert/strict";
import { test, describe } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import {
  createRequestContext, findRoute, RequestAuthError, RequestRejectedError, isRequestDenial, validatePatch,
} from "../host/request_context.js";
import { RequestAgent, decoderRequests } from "../host/request_broker.js";
import { searchStac, LazyStacCatalog } from "../stac/mosaic.js";
import { GeoParquetBackend } from "../stac/geoparquet.js";
import { HeaderPackClient } from "../stac/header-pack.js";

const SECRET = "SENTINEL-265";
const lower = (h) => Object.fromEntries(Object.entries(h ?? {}).map(([k, v]) => [k.toLowerCase(), v]));

/** A mock AWS/GCS-style signer bound to method + path + exact range. */
function sign({ method, url, range = "", reason }) {
  const u = new URL(url);
  return `${method}:${u.pathname}:${range}:${reason}`.replace(/[^A-Za-z0-9]/g, "_");
}

/** A recording fetch: `respond(url, init, n)` returns a Response; every call is logged. */
function recorder(respond) {
  const calls = [];
  const fetchImpl = async (url, init = {}) => {
    const call = { url: String(url), method: init.method ?? "GET", headers: lower(init.headers),
      credentials: init.credentials, redirect: init.redirect, cache: init.cache, body: init.body };
    calls.push(call);
    init.signal?.throwIfAborted();
    return respond(call, calls.length);
  };
  return { calls, fetchImpl };
}

const ok = (body = "ok", init = {}) => new Response(body, { status: 200, ...init });
const partial = (bytes, start, total) => new Response(bytes, { status: 206,
  headers: { "Content-Range": `bytes ${start}-${start + bytes.length - 1}/${total}`, ETag: '"v1"' } });

describe("routes", () => {
  test("origin + segment-wise pathPrefix + kinds; protected routes are HTTPS and carry no public credentials", () => {
    const ctx = createRequestContext({ routes: [
      { id: "stac", origin: "https://stac.example", kinds: ["stac-search"], headers: { Authorization: "Bearer s" } },
      { id: "tiles", origin: "https://data.example", pathPrefix: "/tenant-a", kinds: ["raster", "child"] },
      { id: "local", origin: "http://127.0.0.1:8080" },
      { id: "open", match: "https://open.example/", access: "public" },
    ] });
    const r = (url, kind) => findRoute(ctx.routes, url, kind)?.id ?? null;
    assert.equal(r("https://stac.example/search", "stac-search"), "stac");
    assert.equal(r("https://stac.example/search", "raster"), null, "a STAC route never owns rasters");
    assert.equal(r("https://data.example/tenant-a/x.tif", "raster"), "tiles");
    assert.equal(r("https://data.example/tenant-a", "child"), "tiles");
    assert.equal(r("https://data.example/tenant-ab/x.tif", "raster"), null, "segment-wise, not string prefix");
    assert.equal(r("https://data.example/tenant-a/../tenant-b/x.tif", "raster"), null, "dot segments normalize first");
    assert.equal(r("https://data.example/tenant-a%2F..%2Ftenant-b/x.tif", "raster"), null, "encoded separators never match");
    assert.equal(r("https://data.example/tenant-a/x.tif", "stac-search"), null);
    assert.equal(r("http://127.0.0.1:8080/a.tif", "raster"), "local");
    assert.equal(ctx.routes.find((x) => x.id === "tiles").prefetch, false, "protected routes skip prefetch by default");
    assert.equal(ctx.routes.find((x) => x.id === "open").prefetch, true);
    assert.equal(ctx.routes[0].credentials, "omit", "configured routes default to credentials: omit");
    const wire = ctx.wire();
    assert.doesNotThrow(() => structuredClone(wire));
    assert.equal(wire.routes[0].headers.Authorization, "Bearer s");
    for (const routes of [
      [{ id: "a", origin: "http://data.example" }],
      [{ id: "a", match: "http://data.example/" }],
      [{ id: "a", origin: "https://u:p@data.example" }],
      [{ id: "a", origin: "https://data.example/path" }],
      [{ id: "a", origin: "https://data.example", pathPrefix: "/a/../b" }],
      [{ id: "a", pathPrefix: "/a" , match: "https://x.example/" }],
      [{ id: "a", origin: "https://data.example", kinds: ["tiles"] }],
      [{ id: "a", origin: "https://data.example", access: "public", headers: { Authorization: "x" } }],
      [{ id: "a", origin: "https://data.example", access: "public", credentials: "include" }],
      [{ id: "a", origin: "https://data.example", access: "public", transformRequest: () => ({}) }],
      [{ id: "a", origin: "https://data.example", headers: { Range: "bytes=0-1" } }],
      [{ id: "a", origin: "https://data.example", headers: { "If-None-Match": "x" } }],
      [{ id: "a", origin: "https://data.example", headers: { "X-Bad": "a\r\nInjected: 1" } }],
      [{ id: "a", origin: "https://data.example", refreshScope: "tile" }],
    ]) {
      assert.throws(() => createRequestContext({ routes }), TypeError, JSON.stringify(routes));
    }
  });

  test("updateHeaders rotates a protected route in place and never promotes a public one", () => {
    const ctx = createRequestContext({ routes: [
      { id: "tiles", origin: "https://data.example" },
      { id: "open", origin: "https://open.example", access: "public" },
    ] });
    ctx.updateHeaders("tiles", { Authorization: "Bearer 2" }, { expiresAtMs: 5 });
    const w = ctx.wire().routes[0];
    assert.deepEqual([w.headers, w.gen, w.expiresAtMs], [{ Authorization: "Bearer 2" }, 2, 5]);
    assert.throws(() => ctx.updateHeaders("open", { Authorization: "x" }), TypeError);
    assert.throws(() => ctx.updateHeaders("nope", {}), TypeError);
    assert.throws(() => ctx.updateHeaders("tiles", { Host: "evil" }), TypeError);
    assert.equal(ctx.resolve("https://open.example/a.tif").access, "public", "still public");
  });

  test("patches may change only the query: no origin, path, version or engine-header mutation", () => {
    const req = { url: "https://data.example/a/b.tif?versionId=3" };
    assert.equal(validatePatch({ url: "https://data.example/a/b.tif?versionId=3&sig=x" }, req).url,
      "https://data.example/a/b.tif?versionId=3&sig=x");
    const code = (patch) => { try { validatePatch(patch, req); return null; } catch (e) { return e.code; } };
    assert.equal(code({ url: "https://evil.example/a/b.tif?versionId=3" }), "cross-origin");
    assert.equal(code({ url: "https://data.example/a/c.tif?versionId=3" }), "path-mutation");
    assert.equal(code({ url: "https://data.example/a/b.tif?versionId=4" }), "version-mutation");
    assert.equal(code({ url: "https://u:p@data.example/a/b.tif?versionId=3" }), "userinfo");
    assert.equal(code({ headers: { Range: "bytes=0-0" } }), "invalid-patch");
    assert.equal(code({ headers: { "if-match": '"x"' } }), "invalid-patch");
    assert.equal(code({ headers: { Host: "x" } }), "invalid-patch");
    assert.equal(code({ method: "POST" }), "invalid-patch");
    assert.equal(code({ redirect: "follow" }), "invalid-patch");
    assert.equal(code({ expiresAtMs: "soon" }), "invalid-patch");
    assert.equal(code({ headers: { "x-amz-date": "20260101T000000Z" }, expiresAtMs: 1 }), null);
  });
});

describe("caller-thread fetcher", () => {
  test("static bearer + cookies on the route only; public and foreign destinations untouched", async () => {
    const ctx = createRequestContext({ routes: [
      { id: "tiles", origin: "https://data.example", headers: { Authorization: `Bearer ${SECRET}` }, credentials: "include" },
    ] });
    const { calls, fetchImpl } = recorder(() => ok());
    const f = ctx.fetcher("header-pack", fetchImpl);
    await f("https://data.example/pack.rgpack", { headers: { Range: "bytes=0-9" } });
    await f("https://elsewhere.example/pack.rgpack", { headers: { Range: "bytes=0-9" } });
    assert.deepEqual(calls[0], { url: "https://data.example/pack.rgpack", method: "GET",
      headers: { range: "bytes=0-9", authorization: `Bearer ${SECRET}` }, credentials: "include", redirect: "error",
      cache: "no-store", body: undefined });
    assert.deepEqual(calls[1].headers, { range: "bytes=0-9" });
    assert.equal(calls[1].credentials, undefined, "unrouted reads keep the caller's own fetch defaults");
  });

  test("protected redirects, userinfo and plain HTTP are rejected before or after the wire", async () => {
    const ctx = createRequestContext({ routes: [{ id: "tiles", origin: "https://data.example", headers: { Authorization: "Bearer t" } },
      { id: "regex", match: /^http:\/\/plain\.example\//, headers: { Authorization: "Bearer t" } }] });
    let cancelled = 0;
    const body = () => new ReadableStream({ cancel() { cancelled++; } });
    const responses = [
      () => Object.defineProperty(ok(body()), "redirected", { value: true }),
      () => new Response(null, { status: 302, headers: { Location: "https://evil.example/" } }),
      () => Object.defineProperty(ok(body()), "url", { value: "https://evil.example/x" }),
    ];
    const { calls, fetchImpl } = recorder((_, n) => responses[n - 1]());
    const f = ctx.fetcher("raster", fetchImpl);
    for (let i = 0; i < 3; i++) {
      await assert.rejects(f("https://data.example/a.tif"), (e) => e instanceof RequestRejectedError && e.code === "redirect");
    }
    assert.equal(cancelled, 2, "a rejected redirect body is cancelled unread");
    await assert.rejects(f("https://u:p@data.example/a.tif"), (e) => e.code === "userinfo");
    await assert.rejects(f("http://plain.example/a.tif"), (e) => e.code === "insecure");
    assert.equal(calls.length, 3, "rejected targets never reach the wire");
    assert.ok(isRequestDenial(new RequestRejectedError("x")) && isRequestDenial(new RequestAuthError(401)));
  });

  test("method + range bound signer: distinct HEAD/GET, whole, range and resume signatures", async () => {
    const seen = [];
    const ctx = createRequestContext({ routes: [{ id: "s3", origin: "https://bucket.example",
      transformRequest: async (r) => {
        seen.push({ ...r, signal: undefined });
        assert.ok(r.signal instanceof AbortSignal);
        await sleep(1);
        return { url: `${r.url}${r.url.includes("?") ? "&" : "?"}X-Amz-Signature=${sign(r)}`, headers: { "x-amz-date": "20261216T000000Z" } };
      } }] });
    const { calls, fetchImpl } = recorder((c) => ok());
    const f = ctx.fetcher("child", fetchImpl);
    const url = "https://bucket.example/store/c/0.0?versionId=7";
    await f(url, { method: "HEAD" });
    await f(url);
    await f(url, { headers: { Range: "bytes=0-99" } });
    await f(url, { headers: { Range: "bytes=50-99", "If-Match": '"e"' } });
    const sigs = calls.map((c) => new URL(c.url).searchParams.get("X-Amz-Signature"));
    assert.equal(new Set(sigs).size, 4, "every operation is signed on its own");
    assert.deepEqual(seen.map((r) => [r.method, r.mode, r.range ?? null, r.ifMatch ?? null]), [
      ["HEAD", "head", null, null], ["GET", "whole", null, null], ["GET", "range", "bytes=0-99", null], ["GET", "range", "bytes=50-99", '"e"'],
    ]);
    assert.ok(calls.every((c) => new URL(c.url).searchParams.get("versionId") === "7"));
    assert.equal(calls[3].headers["if-match"], '"e"', "engine conditionals survive signing");
  });

  test("a Request input keeps its method, headers, body and signal unless init overrides them", async () => {
    let token = "old";
    const signed = [];
    const ctx = createRequestContext({ routes: [{ id: "stac", origin: "https://stac.example", kinds: ["stac-search"],
      transformRequest: (r) => { signed.push({ method: r.method, mode: r.mode, body: r.body }); return { headers: { Authorization: `Bearer ${token}` } }; },
      refresh: async () => { token = "new"; return "retry"; } }] });
    const { calls, fetchImpl } = recorder((c) => c.headers.authorization === "Bearer new"
      ? Response.json({ type: "FeatureCollection", features: [] }) : new Response(null, { status: 401 }));
    const f = ctx.fetcher("stac-search", fetchImpl);
    const body = JSON.stringify({ collections: ["c"] });
    const res = await f(new Request("https://stac.example/search", { method: "POST", body,
      headers: { "Content-Type": "application/json", "X-Trace": "t1" } }));
    assert.equal(res.status, 200);
    assert.equal(calls.length, 2, "the inherited POST replays once after the refresh");
    for (const c of calls) {
      assert.equal(c.method, "POST");
      assert.equal(c.body, body);
      assert.equal(c.headers["content-type"], "application/json");
      assert.equal(c.headers["x-trace"], "t1");
    }
    assert.deepEqual(signed[0], { method: "POST", mode: "json", body }, "the signer sees the real operation");

    // init fields win over the Request's, as with `new Request(input, init)`.
    await f(new Request("https://stac.example/search", { method: "POST", body: "{}", headers: { "X-Trace": "t2" } }),
      { method: "GET", body: null, headers: { "X-Other": "o" } });
    const last = calls.at(-1);
    assert.deepEqual([last.method, last.body, last.headers["x-trace"], last.headers["x-other"]], ["GET", undefined, undefined, "o"]);

    // The Request's own signal still cancels it.
    const ctrl = new AbortController();
    ctrl.abort(new Error("caller cancelled"));
    const before = calls.length;
    await assert.rejects(f(new Request("https://stac.example/search", { signal: ctrl.signal })), /caller cancelled/);
    assert.equal(calls.length, before, "an aborted Request never reaches the wire");
    await ctx.close();
  });

  test("close() fences an in-flight read that has no caller signal", async () => {
    const ctx = createRequestContext({ routes: [{ id: "tiles", origin: "https://data.example", headers: { Authorization: "Bearer t" } }] });
    let release, seen = null;
    const gate = new Promise((resolve) => { release = resolve; });
    let cancelled = 0;
    // A fetch that ignores its signal and completes 200 after the close.
    const fetchImpl = async (_url, init) => {
      seen = init.signal;
      await gate;
      return ok(new ReadableStream({ cancel() { cancelled++; } }));
    };
    const read = ctx.fetcher("header-pack", fetchImpl)("https://data.example/pack.rgpack");
    await sleep(1);
    assert.ok(seen instanceof AbortSignal && !seen.aborted, "the wire request carries the context's signal");
    await ctx.close();
    assert.ok(seen.aborted, "close() aborts the wire request");
    release();
    await assert.rejects(read, (e) => e.name === "RequestContextClosedError");
    assert.equal(cancelled, 1, "the late response body is cancelled unread");
  });
});

describe("single-flight refresh", () => {
  function staleRoute({ refresh, providerTimeoutMs, refreshScope } = {}) {
    let token = "stale";
    const prepares = [];
    let refreshes = 0;
    const ctx = createRequestContext({ providerTimeoutMs, routes: [{ id: "tiles", origin: "https://data.example", refreshScope,
      transformRequest: (r) => { prepares.push({ attempt: r.attempt, reason: r.reason, range: r.range }); return { headers: { Authorization: `Bearer ${token}` } }; },
      refresh: async (r, status) => { refreshes++; return refresh ? refresh(r, status, (t) => { token = t; }) : (await sleep(10), token = "fresh", "retry"); } }] });
    const { calls, fetchImpl } = recorder((c) => c.headers.authorization === "Bearer fresh" ? partial(new Uint8Array(4), 0, 4) : new Response("denied " + SECRET, { status: 401 }));
    return { ctx, calls, fetchImpl, prepares, refreshes: () => refreshes };
  }

  test("16 simultaneous stale reads trigger exactly one refresh and individually re-signed retries", async () => {
    const h = staleRoute();
    const f = h.ctx.fetcher("raster", h.fetchImpl);
    const responses = await Promise.all(Array.from({ length: 16 }, (_, i) =>
      f("https://data.example/a.tif", { headers: { Range: `bytes=${i * 10}-${i * 10 + 9}` } })));
    assert.ok(responses.every((r) => r.status === 206));
    assert.equal(h.refreshes(), 1);
    const retries = h.prepares.filter((p) => p.reason === "refresh");
    assert.equal(retries.length, 16, "each waiter is re-signed");
    assert.deepEqual(retries.map((p) => p.range).sort(), Array.from({ length: 16 }, (_, i) => `bytes=${i * 10}-${i * 10 + 9}`).sort(),
      "with its exact range");
    assert.ok(retries.every((p) => p.attempt === 1));
    assert.equal(h.calls.length, 32);
  });

  test("second denial, ordinary 403, thrown provider and timeout settle without loops or anonymous replays", async () => {
    // A provider that approves but whose credential still fails: one replay, then a clean denial.
    const again = staleRoute({ refresh: async () => "retry" });
    const f = again.ctx.fetcher("raster", again.fetchImpl);
    await assert.rejects(f("https://data.example/a.tif"), (e) => e instanceof RequestAuthError && e.status === 401 && !e.message.includes(SECRET));
    assert.equal(again.refreshes(), 1);
    assert.equal(again.calls.length, 2);
    assert.ok(again.calls.every((c) => c.headers.authorization), "never downgraded to anonymous");

    // An ordinary 403 (no expiry evidence) never calls the provider.
    const plain = staleRoute();
    const { fetchImpl } = recorder(() => new Response(null, { status: 403 }));
    await assert.rejects(plain.ctx.fetcher("raster", fetchImpl)("https://data.example/a.tif"), (e) => e.status === 403);
    assert.equal(plain.refreshes(), 0);

    // A 403 with positive expiry evidence does refresh.
    let n = 0;
    const exp = createRequestContext({ routes: [{ id: "t", origin: "https://data.example",
      transformRequest: (r) => ({ url: `${r.url}?sv=${r.attempt}`, expiresAtMs: r.attempt ? Date.now() + 3600e3 : Date.now() - 1 }),
      refresh: async () => { n++; return "retry"; } }] });
    const r403 = recorder((c) => c.url.endsWith("sv=0") ? new Response(null, { status: 403 }) : ok());
    assert.equal((await exp.fetcher("raster", r403.fetchImpl)("https://data.example/a.tif")).status, 200);
    assert.equal(n, 1);

    const thrown = staleRoute({ refresh: async () => { throw new Error(`provider leaked ${SECRET}`); } });
    await assert.rejects(thrown.ctx.fetcher("raster", thrown.fetchImpl)("https://data.example/a.tif"),
      (e) => e instanceof RequestAuthError && !e.message.includes(SECRET));

    const slow = staleRoute({ providerTimeoutMs: 20, refresh: (r) => new Promise((resolve) => r.signal.addEventListener("abort", () => resolve("retry"))) });
    const started = Date.now();
    await assert.rejects(slow.ctx.fetcher("raster", slow.fetchImpl)("https://data.example/a.tif"), RequestAuthError);
    assert.ok(Date.now() - started < 1000, "the provider deadline is finite");

    const slowSign = createRequestContext({ providerTimeoutMs: 20, routes: [{ id: "t", origin: "https://data.example", transformRequest: () => new Promise(() => {}) }] });
    await assert.rejects(slowSign.fetcher("raster", fetchImpl)("https://data.example/a.tif"), (e) => e.code === "provider-timeout");
  });

  test("single-waiter and all-waiter cancellation during a refresh settle cleanly", async () => {
    let release;
    const gate = new Promise((resolve) => { release = resolve; });
    const h = staleRoute({ refresh: async (_r, _s, set) => { await gate; set("fresh"); return "retry"; } });
    const f = h.ctx.fetcher("raster", h.fetchImpl);
    const one = new AbortController();
    const reads = [f("https://data.example/a.tif", { signal: one.signal, headers: { Range: "bytes=0-3" } }),
      f("https://data.example/a.tif", { headers: { Range: "bytes=4-7" } })];
    await sleep(5);
    one.abort(new Error("cancelled"));
    release();
    const [a, b] = await Promise.allSettled(reads);
    assert.equal(a.status, "rejected");
    assert.equal(b.status, "fulfilled");
    assert.equal(h.refreshes(), 1);
    assert.equal(h.calls.filter((c) => c.headers.range === "bytes=0-3").length, 1, "a cancelled waiter is never replayed");

    // Every waiter cancels: the shared refresh still settles, and a later read reuses its result.
    let release2;
    const gate2 = new Promise((resolve) => { release2 = resolve; });
    const all = staleRoute({ refresh: async (_r, _s, set) => { await gate2; set("fresh"); return "retry"; } });
    const g = all.ctx.fetcher("raster", all.fetchImpl);
    const ctrl = new AbortController();
    const waiting = Array.from({ length: 4 }, () => g("https://data.example/a.tif", { signal: ctrl.signal }));
    await sleep(5);
    const cancelledAt = Date.now();
    ctrl.abort();
    assert.ok((await Promise.allSettled(waiting)).every((r) => r.status === "rejected"));
    assert.ok(Date.now() - cancelledAt < 500, "cancelled waiters leave the shared refresh at once");
    release2();
    await sleep(5);
    assert.equal((await g("https://data.example/a.tif")).status, 206);
    assert.equal(all.refreshes(), 1);
  });

  test("object-scoped grants refresh per logical object", async () => {
    const h = staleRoute({ refreshScope: "object", refresh: async (r, _s, set) => { await sleep(5); set("fresh"); return "retry"; } });
    const f = h.ctx.fetcher("raster", h.fetchImpl);
    await Promise.all(["a", "a", "b", "b"].map((o) => f(`https://data.example/${o}.tif?sig=1`)));
    assert.equal(h.refreshes(), 2, "one refresh per object, shared by its waiters");
  });

  test("a read-only STAC POST search replays once after an approved refresh", async () => {
    let token = "old";
    const ctx = createRequestContext({ routes: [{ id: "stac", origin: "https://stac.example", kinds: ["stac-search"],
      transformRequest: () => ({ headers: { Authorization: `Bearer ${token}` } }), refresh: async () => { token = "new"; return "retry"; } }] });
    const { calls, fetchImpl } = recorder((c) => c.headers.authorization === "Bearer new"
      ? Response.json({ type: "FeatureCollection", features: [] }) : new Response(null, { status: 401 }));
    const fc = await searchStac("https://stac.example/search", { collections: ["c"], bbox: [0, 0, 1, 1] }, fetchImpl, { requests: ctx });
    assert.deepEqual(fc.features, []);
    assert.equal(calls.length, 2);
    assert.equal(calls[0].body, calls[1].body, "the identical body is replayed");
    assert.equal(calls[1].headers["content-type"], "application/json");
    // Other POSTs never replay.
    const once = recorder(() => new Response(null, { status: 401 }));
    await assert.rejects(ctx.fetcher("stac-search", once.fetchImpl)("https://stac.example/search", { method: "POST", body: new Blob(["{}"]) }), RequestAuthError);
    assert.equal(once.calls.length, 1);
  });
});

describe("worker agent and broker", () => {
  test("static routes prepare locally with zero round trips; hooked routes RPC with keyed attempts", async () => {
    const signed = [];
    const ctx = createRequestContext({ routes: [
      { id: "static", origin: "https://static.example", headers: { Authorization: "Bearer s" } },
      { id: "hooked", origin: "https://hooked.example", transformRequest: (r) => { signed.push(r); return { url: `${r.url}?sig=${r.attempt}` }; } },
    ] });
    const broker = ctx.openBroker({ workerGen: 3 });
    const posted = [];
    const send = broker.port.postMessage.bind(broker.port);
    broker.port.postMessage = (m, t) => { posted.push(structuredClone(m)); return send(m, t); };
    const agent = new RequestAgent({ scope: ctx.wire(), port: broker.port, workerGen: 3 });
    const route = agent.route("https://static.example/a.tif", "raster");
    const p = await agent.prepare(route, { kind: "raster", url: "https://static.example/a.tif", method: "GET", mode: "range", range: "bytes=0-1" });
    assert.deepEqual(p.headers, { Authorization: "Bearer s" });
    assert.equal(posted.length, 0, "a static route needs no round trip");
    assert.equal(agent.route("https://public.example/a.tif", "raster"), null, "public reads never consult the agent");
    const hooked = agent.route("https://hooked.example/a.tif", "raster");
    const q = await agent.prepare(hooked, { kind: "raster", url: "https://hooked.example/a.tif", method: "GET", mode: "range", range: "bytes=0-1", attempt: 0 }, { fetchId: 42n });
    assert.equal(q.url, "https://hooked.example/a.tif?sig=0");
    assert.equal(posted.length, 1);
    assert.deepEqual(Object.keys(posted[0].key).sort(), ["attempt", "fetchId", "requestId", "scopeId", "workerGen"]);
    assert.deepEqual([posted[0].key.scopeId, posted[0].key.workerGen, posted[0].key.fetchId], [ctx.scopeId, 3, "42"]);
    assert.ok(!JSON.stringify(posted).includes("Bearer"), "the worker never ships secrets back");
    // Rotation reaches the worker before any later preparation.
    ctx.updateHeaders("static", { Authorization: "Bearer s2" });
    await sleep(5);
    assert.deepEqual((await agent.prepare(route, { kind: "raster", url: "https://static.example/a.tif", method: "GET", mode: "range" })).headers,
      { Authorization: "Bearer s2" });
    // A replaced worker incarnation is ignored by the broker: the call settles on its own deadline.
    const stale = new RequestAgent({ scope: { ...ctx.wire(), providerTimeoutMs: 10 }, port: ctx.openBroker({ workerGen: 4 }).port, workerGen: 3 });
    await assert.rejects(stale.prepare(stale.route("https://hooked.example/a.tif", "raster"),
      { kind: "raster", url: "https://hooked.example/a.tif", method: "GET", mode: "range" }), (e) => e.code === "provider-timeout");
    assert.equal(signed.length, 1);
    broker.close();
    agent.close();
    await ctx.close();
  });

  test("decoders prepare through the planner agent; refreshes single-flight across decoders and the planner", async () => {
    let token = "stale", refreshes = 0;
    const ctx = createRequestContext({ routes: [{ id: "t", origin: "https://data.example",
      transformRequest: () => ({ headers: { Authorization: `Bearer ${token}` } }),
      refresh: async () => { refreshes++; await sleep(10); token = "fresh"; return "retry"; } }] });
    const broker = ctx.openBroker({ workerGen: 1 });
    const agent = new RequestAgent({ scope: ctx.wire(), port: broker.port, workerGen: 1 });
    const lanes = Array.from({ length: 2 }, () => {
      const lane = {};
      const client = decoderRequests((m) => queueMicrotask(() => agent.serveDecoder(m, (reply) => queueMicrotask(() => client.receive(reply)), lane)));
      return client;
    });
    const { calls, fetchImpl } = recorder((c) => c.headers.authorization === "Bearer fresh" ? partial(new Uint8Array(2), 0, 2) : new Response(null, { status: 401 }));
    const route = agent.route("https://data.example/a.tif", "raster");
    const req = (i) => ({ kind: "raster", url: "https://data.example/a.tif", method: "GET", mode: "range", range: `bytes=${i}-${i}` });
    const reads = [
      ...Array.from({ length: 8 }, (_, i) => lanes[i % 2].fetch({ routeId: "t" }, req(i), { fetch: fetchImpl, engineHeaders: { Range: `bytes=${i}-${i}` }, fetchId: String(i) })),
      ...Array.from({ length: 8 }, (_, i) => agent.fetch(route, req(8 + i), { fetch: fetchImpl, engineHeaders: { Range: `bytes=${8 + i}-${8 + i}` } })),
    ];
    assert.ok((await Promise.all(reads)).every((r) => r.status === 206));
    assert.equal(refreshes, 1, "16 stale reads across two decoders and the planner: one refresh");
    assert.equal(calls.filter((c) => c.headers.authorization === "Bearer fresh").length, 16);
    broker.close();
    agent.close();
  });

  test("a concurrent 403 without expiry evidence never turns a 401's refresh into a denial", async () => {
    let token = "stale", refreshes = 0;
    const ctx = createRequestContext({ routes: [{ id: "t", origin: "https://data.example",
      transformRequest: () => ({ headers: { Authorization: `Bearer ${token}` } }),
      refresh: async (_r, status) => { refreshes++; assert.equal(status, 401); await sleep(10); token = "fresh"; return "retry"; } }] });
    const broker = ctx.openBroker({ workerGen: 1 });
    const agent = new RequestAgent({ scope: ctx.wire(), port: broker.port, workerGen: 1 });
    const url = "https://data.example/a.tif";
    const route = agent.route(url, "raster");
    const req = (i) => ({ kind: "raster", url, method: "GET", mode: "range", range: `bytes=${i}-${i}` });

    // Directly: the 403 asks first and is denied on its own; the 401 still reaches the provider.
    const prepared = await agent.prepare(route, req(0));
    const [v403, v401] = await Promise.all([
      agent.refresh(route, req(0), 403, prepared.gen, false),
      agent.refresh(route, req(1), 401, prepared.gen, true),
    ]);
    assert.deepEqual([v403, v401], ["deny", "retry"]);
    assert.equal(refreshes, 1, "the 401 called the provider");

    // End to end on a fresh generation: the 401 read succeeds, the ordinary 403 is denied.
    token = "stale";
    ctx.updateHeaders("t", null);
    await sleep(5);
    const { calls, fetchImpl } = recorder((c) => c.headers.authorization === "Bearer fresh" ? partial(new Uint8Array(1), 0, 1)
      : new Response(null, { status: c.headers.range === "bytes=0-0" ? 403 : 401 }));
    const [r403, r401] = await Promise.allSettled([0, 1].map((i) =>
      agent.fetch(route, req(i), { fetch: fetchImpl, engineHeaders: { Range: `bytes=${i}-${i}` } })));
    assert.ok(r403.status === "rejected" && r403.reason instanceof RequestAuthError && r403.reason.status === 403);
    assert.equal(r401.status, "fulfilled");
    assert.equal(r401.value.status, 206);
    assert.equal(refreshes, 2);
    assert.equal(calls.length, 3, "two stale attempts, one replay of the 401");
    broker.close();
    agent.close();
    await ctx.close();
  });
});

describe("multi-origin discovery", () => {
  test("STAC + GeoParquet + header pack + raster: exact headers and credential mode per destination", async () => {
    const ctx = createRequestContext({ routes: [
      { id: "stac", origin: "https://stac.example", kinds: ["stac-search"], headers: { Authorization: `Bearer stac-${SECRET}` } },
      { id: "parquet", origin: "https://parquet.example", pathPrefix: "/catalog", kinds: ["parquet-manifest", "parquet-range"],
        transformRequest: (r) => ({ url: `${r.url}?sv=2026&sig=${sign(r)}` }) },
      { id: "packs", origin: "https://packs.example", kinds: ["header-pack"], credentials: "include" },
      { id: "tiles", origin: "https://tiles.example", kinds: ["raster"], headers: { Authorization: "Bearer tiles" } },
    ] });
    const parquetBytes = new Uint8Array(64);
    parquetBytes.set([80, 65, 82, 49]); parquetBytes.set([80, 65, 82, 49], 60);
    new DataView(parquetBytes.buffer).setUint32(56, 8, true);
    const asset = "https://tiles.example/scene/red.tif";
    const { calls, fetchImpl } = recorder((c) => {
      const u = new URL(c.url);
      if (u.origin === "https://stac.example") return Response.json({ type: "FeatureCollection", features: [
        { type: "Feature", id: "s1", collection: "c", bbox: [0, 0, 1, 1], geometry: null, properties: { datetime: "2025-01-01T00:00:00Z" },
          assets: { red: { href: asset } } }] });
      if (u.pathname === "/catalog/manifest.json") return Response.json({ partitions: [{ url: "part-0.parquet", size: 64 }] });
      if (u.pathname === "/catalog/part-0.parquet") {
        const [, a, b] = /bytes=(\d+)-(\d+)/.exec(c.headers.range);
        return partial(parquetBytes.slice(+a, +b + 1), +a, 64);
      }
      return new Response(null, { status: 404 });
    });
    const fc = await searchStac("https://stac.example/search", { collections: ["c"], bbox: [0, 0, 1, 1] }, fetchImpl, { requests: ctx });
    const backend = new GeoParquetBackend({ manifest: "https://parquet.example/catalog/manifest.json", fetchImpl, requests: ctx,
      reader: { readFooter: () => ({ columns: ["id", "bbox", "assets"], rowGroups: [{ rowStart: 0, rowEnd: 0 }] }), readRows: async () => [] } });
    await backend.search({ bbox: [0, 0, 1, 1], limit: 1 });
    const pack = new HeaderPackClient("https://packs.example/c.rgpack", { fetchImpl, requests: ctx, install: () => true });
    await assert.rejects(pack.read([0, 0, 1, 1]));
    const byHost = (host) => calls.filter((c) => new URL(c.url).host === host);
    const [stac] = byHost("stac.example");
    assert.equal(stac.headers.authorization, `Bearer stac-${SECRET}`);
    assert.equal(stac.credentials, "omit");
    assert.equal(stac.redirect, "error");
    for (const c of byHost("parquet.example")) {
      assert.equal(c.headers.authorization, undefined, "the catalog token never travels to other origins");
      assert.equal(new URL(c.url).searchParams.get("sig"), sign({ method: "GET", url: c.url.split("?")[0], range: c.headers.range, reason: "initial" }));
      assert.equal(c.credentials, "omit");
    }
    assert.ok(byHost("parquet.example").length >= 2, "manifest and partition ranges are both signed");
    const [packCall] = byHost("packs.example");
    assert.deepEqual([packCall.credentials, packCall.headers.authorization, packCall.redirect], ["include", undefined, "error"]);
    // The raster asset discovered through the private catalog is routed on its own: tiles get the
    // tiles token (worker side) and never the catalog's.
    assert.equal(fc.features[0].assets.red.href, asset);
    const agent = new RequestAgent({ scope: ctx.wire() });
    const tiles = agent.route(asset, "raster");
    assert.deepEqual((await agent.prepare(tiles, { kind: "raster", url: asset, method: "GET", mode: "range" })).headers, { Authorization: "Bearer tiles" });
    assert.equal(agent.route("https://stac.example/search", "raster"), null);
    assert.equal(agent.route("https://elsewhere.example/scene/blue.tif", "raster"), null, "a foreign asset link gets nothing");
    assert.equal(agent.allowsPrefetch(asset), false, "protected rasters skip speculative prefetch by default");
    assert.equal(agent.allowsPrefetch("https://elsewhere.example/scene/blue.tif"), true);
  });

  test("disallowed links and protected redirects stop discovery; auth denial never falls back", async () => {
    const ctx = createRequestContext({ routes: [
      { id: "parquet", origin: "https://parquet.example", kinds: ["parquet-manifest", "parquet-range"], headers: { Authorization: "Bearer p" } },
    ] });
    let fallbacks = 0;
    const fallbackBackend = { search: async () => { fallbacks++; return { type: "FeatureCollection", features: [] }; } };
    const reader = { readFooter: () => ({ columns: ["id"], rowGroups: [] }), readRows: async () => [] };
    // A manifest linking a partition with userinfo on the protected origin: rejected, no fallback.
    const linked = recorder((c) => c.url.endsWith("manifest.json")
      ? Response.json({ partitions: [{ url: "https://u:p@parquet.example/p.parquet", size: 64 }] }) : partial(new Uint8Array(8), 0, 64));
    await assert.rejects(new GeoParquetBackend({ manifest: "https://parquet.example/manifest.json", fetchImpl: linked.fetchImpl, reader,
      fallbackBackend, requests: ctx }).search({ bbox: [0, 0, 1, 1] }), (e) => e.code === "userinfo");
    // A protected manifest that redirects: rejected, no fallback.
    const redirect = recorder(() => new Response(null, { status: 301, headers: { Location: "https://evil.example/m.json" } }));
    await assert.rejects(new GeoParquetBackend({ manifest: "https://parquet.example/manifest.json", fetchImpl: redirect.fetchImpl, reader,
      fallbackBackend, requests: ctx }).search({ bbox: [0, 0, 1, 1] }), (e) => e.code === "redirect");
    // Denied: the error carries no URL or body, and the fallback backend is never consulted.
    const denied = recorder(() => new Response(`no ${SECRET}`, { status: 401 }));
    await assert.rejects(new GeoParquetBackend({ manifest: "https://parquet.example/manifest.json", fetchImpl: denied.fetchImpl, reader,
      fallbackBackend, requests: ctx }).search({ bbox: [0, 0, 1, 1] }), (e) => e.status === 401 && !e.message.includes(SECRET) && !e.message.includes("parquet.example"));
    assert.equal(fallbacks, 0);
    // An ordinary failure on an unrouted manifest still falls back as before.
    const broken = recorder(() => new Response(null, { status: 500 }));
    await new GeoParquetBackend({ manifest: "https://open.example/manifest.json", fetchImpl: broken.fetchImpl, reader, fallbackBackend, requests: ctx })
      .search({ bbox: [0, 0, 1, 1] });
    assert.equal(fallbacks, 1);
  });

  test("LazyStacCatalog signs its default backend and closes cleanly", async () => {
    const ctx = createRequestContext({ routes: [{ id: "stac", origin: "https://stac.example", kinds: ["stac-search"], headers: { Authorization: "Bearer c" } }] });
    const { calls, fetchImpl } = recorder(() => Response.json({ type: "FeatureCollection", features: [] }));
    const catalog = new LazyStacCatalog({ endpoint: "https://stac.example/search", fetchImpl, requests: ctx, timeoutMs: 0 });
    await catalog.ensureCoverage([0, 0, 1000, 1000]);
    assert.ok(calls.length >= 1 && calls.every((c) => c.headers.authorization === "Bearer c" && c.redirect === "error"));
    await ctx.close();
    await assert.rejects(catalog.ensureCoverage([0, 0, 1000, 1000]), (e) => e.name === "RequestContextClosedError");
  });
});
