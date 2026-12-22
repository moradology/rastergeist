// Request hooks hardening (unit, nothing built): object refresh generations reach planners
// attached after a refresh; origin cooldowns gate async signing and newly admitted decoders.
// Run: node --test js/tests/request_hooks_hardening.test.mjs

import assert from "node:assert/strict";
import test from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { DecodePool } from "../host/decode_pool.js";
import { OriginCooldowns } from "../host/fetch_timing.mjs";
import { authorizedFetch, createRequestContext } from "../host/request_context.js";
import { RequestAgent } from "../host/request_broker.js";

const ORIGIN = "https://a.test";
const URL_A = `${ORIGIN}/data/a.tif`;
const request = { kind: "raster", url: URL_A, method: "GET", mode: "range", range: "bytes=0-9" };
const ok = () => new Response("x", { status: 206, headers: { "Content-Range": "bytes 0-9/100" } });

test("MEDIUM-8: a planner attached after an object-scoped refresh signs at the advanced generation", async (t) => {
  let cookie = "stale", refreshes = 0;
  const ctx = createRequestContext({ routes: [{ id: "c", origin: ORIGIN, kinds: ["raster"], credentials: "include",
    refreshScope: "object", refresh: async () => { refreshes++; cookie = "fresh"; return "retry"; } }] });
  const agents = [];
  t.after(() => { for (const a of agents) a.close(); return ctx.close(); });
  const attach = (workerGen) => {
    const { port } = ctx.openBroker({ workerGen });
    const agent = new RequestAgent({ scope: ctx.wire(), port, workerGen });
    agents.push(agent);
    return agent;
  };
  // The server accepts a request once the cookie jar was refreshed (simulated by `cookie`).
  const server = async () => new Response(null, { status: cookie === "fresh" ? 206 : 401 });
  const route = (a) => a.route(URL_A, "raster");
  const p1 = attach(1);
  const first = await p1.fetch(route(p1), request, { fetch: server });
  assert.equal(first.status, 206);
  assert.equal(refreshes, 1);
  // The cookie expires again; a planner attached now must start at the advanced generation.
  cookie = "stale";
  const p2 = attach(2);
  assert.equal(p2.genOf(route(p2), URL_A), p1.genOf(route(p1), URL_A), "attach carries object generations");
  const second = await p2.fetch(route(p2), request, { fetch: server });
  assert.equal(second.status, 206, "the 401 reaches the provider instead of retrying a stale generation");
  assert.equal(refreshes, 2, "exactly one provider refresh for the new 401");
});

test("MEDIUM-8: a refresh reply carries the object's generation to a planner that missed the broadcast", async (t) => {
  const ctx = createRequestContext({ routes: [{ id: "c", origin: ORIGIN, kinds: ["raster"], credentials: "include",
    refreshScope: "object", refresh: async () => "retry" }] });
  // A planner built from a wire snapshot taken before the refresh (object generation 0).
  const stale = ctx.wire();
  const other = ctx.openBroker({ workerGen: 2 });
  const p2 = new RequestAgent({ scope: ctx.wire(), port: other.port, workerGen: 2 });
  t.after(() => { p2.close(); other.close(); return ctx.close(); });
  const r2 = p2.route(URL_A, "raster");
  assert.equal(await p2.refresh(r2, request, 401, p2.genOf(r2, URL_A), true), "retry");
  // Attached after the refresh broadcast: only the refreshed reply can tell it the generation.
  const { port } = ctx.openBroker({ workerGen: 1 });
  const p1 = new RequestAgent({ scope: stale, port, workerGen: 1 });
  t.after(() => p1.close());
  const r1 = p1.route(URL_A, "raster");
  assert.equal(p1.genOf(r1, URL_A), "1.0");
  assert.equal(await p1.refresh(r1, request, 401, "1.0", true), "retry");
  assert.equal(p1.genOf(r1, URL_A), p2.genOf(r2, URL_A), "the refreshed reply synchronized the object generation");
});

test("updateHeaders resets object generations on both sides, so the next 401 still reaches the provider", async (t) => {
  let cookie = "stale", refreshes = 0;
  const ctx = createRequestContext({ routes: [{ id: "c", origin: ORIGIN, kinds: ["raster"], credentials: "include",
    headers: { "X-Key": "one" }, refreshScope: "object",
    refresh: async () => { refreshes++; cookie = "fresh"; return "retry"; } }] });
  const { port } = ctx.openBroker({ workerGen: 1 });
  const agent = new RequestAgent({ scope: ctx.wire(), port, workerGen: 1 });
  t.after(() => { agent.close(); return ctx.close(); });
  const server = async () => new Response(null, { status: cookie === "fresh" ? 206 : 401 });
  const route = agent.route(URL_A, "raster");
  assert.equal((await agent.fetch(route, request, { fetch: server })).status, 206);
  assert.equal(refreshes, 1);
  ctx.updateHeaders("c", { "X-Key": "two" });
  for (let i = 0; i < 100 && !agent.genOf(route, URL_A).startsWith("2."); i++) await new Promise((r) => setTimeout(r, 1));
  const fresh = new RequestAgent({ scope: ctx.wire(), port: null, workerGen: 2 });
  assert.equal(agent.genOf(route, URL_A), fresh.genOf(fresh.route(URL_A, "raster"), URL_A), "both sides hold one generation");
  cookie = "stale";
  assert.equal((await agent.fetch(route, request, { fetch: server })).status, 206);
  assert.equal(refreshes, 2);
});

test("MEDIUM-9: a cooldown that opens while an async signer runs stops the fetch", async () => {
  let t = 1_000_000;
  const cooldowns = new OriginCooldowns(() => t);
  const sent = [], signs = [];
  const res = await authorizedFetch({
    request, secure: true, cooldowns, now: () => t, rng: () => 0.5,
    http: { maxTransientRetries: 2, maxWaitMs: 10_000 },
    prepare: async (r) => {
      signs.push(t);
      // Another read of this origin is throttled while this signer is awaiting.
      if (signs.length === 1) cooldowns.note(ORIGIN, t + 500, 429);
      return { url: r.url, headers: null, credentials: "omit", expiresAtMs: null, gen: "1" };
    },
    sleep: async (ms) => { t += ms; },
    fetch: async (url) => { sent.push(t); return ok(); },
  });
  assert.equal(res.status, 206);
  assert.equal(sent.length, 1);
  assert.ok(sent[0] >= 1_000_500, "the fetch waited out the cooldown that arrived during signing");
  assert.equal(signs.length, 2, "re-signed after the wait");
});

test("MEDIUM-9: a newly admitted decoder lane is seeded with active origin cooldowns", async () => {
  const posted = [];
  class FakePort { postMessage(m) { posted.push(m); } start() {} close() {} set onmessage(_) {} }
  const until = Date.now() + 60_000;
  const pool = new DecodePool({
    module: {}, cap: 1, epoch: 1, spawn: () => ({}), activate: () => true, lost() {}, consume() {},
    seed: () => [{ type: "cooldown", origin: ORIGIN, until, status: 503 }],
  });
  const lane = { worker: 0, port: new FakePort(), ready: false, started: 0, generation: pool.generation, onReady: null };
  pool.lanes.set(0, lane);
  await pool.receive(lane, { type: "ready", caps: {}, memBytes: 1 });
  assert.ok(lane.ready, "the lane was admitted");
  assert.deepEqual(posted.filter((m) => m.type === "cooldown"), [{ type: "cooldown", origin: ORIGIN, until, status: 503 }]);
  pool.armIdle = () => {};
});

// ---------------------------------------------------------------------------------------------
// MEDIUM-10: range resumes keep strict validation and their typed error
// ---------------------------------------------------------------------------------------------

function interrupted(type = "basic", headers = { "Content-Range": "bytes 0-9/100", ETag: '"v1"' }) {
  let sent = false;
  const body = new ReadableStream({
    pull(c) { if (!sent) { sent = true; c.enqueue(new Uint8Array(4)); } else c.error(new TypeError("network error")); },
  });
  return { status: 206, type, headers: new Headers(headers), body };
}

test("MEDIUM-10: a strict read's resume refuses a CORS-hidden Content-Range as range-invalid, never source-changed", async () => {
  const { rangeReader, responseHeaders } = await import("../host/fetch_timing.mjs");
  const response = interrupted();
  const initial = responseHeaders(response, 7n, 0n, 9n, { strictRange: true });
  const changed = [];
  const hidden = { status: 206, type: "cors", headers: new Headers({ ETag: '"v1"' }), body: new ReadableStream() };
  const read = rangeReader(response, initial, new AbortController().signal, {
    strictRange: true, read: (r) => r.read(), resume: async () => hidden, changed: (h) => changed.push(h) });
  await read();
  await assert.rejects(read(), (e) => e.name === "RequestHttpError" && e.code === "range-invalid" && e.phase === "resume");
  assert.deepEqual(changed, [], "the engine is never told the source changed");
});

test("MEDIUM-10: a 412 or changed-ETag resume rejects with source-changed even when the engine notification throws", async () => {
  const { rangeReader, responseHeaders } = await import("../host/fetch_timing.mjs");
  for (const resumed of [
    () => new Response(null, { status: 412 }),
    () => new Response("x", { status: 206, headers: { "Content-Range": "bytes 4-9/100", ETag: '"v2"', "Content-Length": "6" } }),
  ]) {
    const response = interrupted();
    const initial = responseHeaders(response, 7n, 0n, 9n);
    let notified = 0;
    const read = rangeReader(response, initial, new AbortController().signal, {
      read: (r) => r.read(), resume: async () => resumed(),
      changed: () => { notified++; throw new Error("validator changed (AbiError)"); } });
    await read();
    await assert.rejects(read(), (e) => e.name === "RequestHttpError" && e.code === "source-changed" && e.phase === "resume");
    assert.equal(notified, 1, "the engine was still notified");
  }
});
