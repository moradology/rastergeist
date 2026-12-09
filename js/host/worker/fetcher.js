// Worker host: HTTP range fetches feeding the engine. Per-origin transport
// hints (HTTP/1.1 vs HTTP/2 connection pools), header and idle deadlines,
// sliced ingestion into the engine, network timing samples and failure causes.

import { timingTracker, networkSample } from "../fetch_timing.mjs";
import { DEFAULT_HEADER_TIMEOUT_MS, DEFAULT_IDLE_TIMEOUT_MS, deadline, FetchTimeoutError } from "../scheduler.js";
import { INGEST_SLAB_BYTES } from "./engine.js";
import { throttleDelay } from "./slowmo.js";

function parseContentRangeStart(header) {
  if (!header) return null;
  const m = /^bytes\s+(\d+)-/.exec(header);
  return m ? BigInt(m[1]) : null;
}
function originOf(url) {
  try { return new URL(url, self.location.href).origin; } catch { return ""; }
}
// The browser exposes no protocol before a response. A previous same-URL entry
// still identifies the origin's pool for a GET whose headers just arrived.
function latestEntry(url) {
  const entries = performance.getEntriesByName?.(url, "resource");
  return entries?.length ? entries[entries.length - 1] : null;
}

// Install startFetch / failFetch / configureTransport on the worker runtime `rt`.
export function createFetcher(rt) {
  const timings = timingTracker(performance);
  // Network deadlines; a query may override them with `fetchTimeouts`.
  rt.fetchTimeouts = { headerMs: DEFAULT_HEADER_TIMEOUT_MS, idleMs: DEFAULT_IDLE_TIMEOUT_MS };
  // Fail a fetch in the engine, carrying the host's cause when there is one.
  function failFetch(fetchId, reason) {
    if (reason && rt.wasm.rg_fetch_fail) {
      const bytes = new TextEncoder().encode(reason);
      rt.withWasmArray(Uint8Array, bytes, (ptr) => rt.wasm.rg_fetch_fail(rt.handle, fetchId, ptr, bytes.length));
    } else {
      rt.wasm.rg_fetch_end(rt.handle, fetchId, 0);
    }
  }
  // Revisions and distinct source URLs can share a browser connection pool.
  const originIds = new Map();
  const originProto = new Map();
  function guessProto(url) {
    const origin = originOf(url);
    if (originProto.has(origin)) return originProto.get(origin);
    try {
      const host = new URL(url, self.location.href).hostname.toLowerCase();
      if (host.endsWith(".amazonaws.com") || host.endsWith(".blob.core.windows.net")) return "h1";
    } catch {}
    return "h2";
  }
  function observeProto(url, entry) {
    const proto = entry?.nextHopProtocol;
    if (!proto) return null;
    const kind = proto === "h2" || proto === "h3" || proto.startsWith("h3-") ? "h2" : "h1";
    originProto.set(originOf(url), kind);
    return kind;
  }
  // The origin's transport drives the engine's cost model and per-origin connection
  // limit. With a fetch ID, it also sets that physical GET's cancellation tail budget.
  function configureTransport(url, sourceId, fetchId) {
    if (!rt.wasm || !rt.handle) return;
    const origin = originOf(url);
    if (!originIds.has(origin)) originIds.set(origin, originIds.size + 1);
    const kind = guessProto(url);
    rt.wasm.rg_set_transport(rt.handle, sourceId, originIds.get(origin), kind === "h1" ? 6 : 0);
    if (fetchId !== undefined) rt.wasm.rg_set_fetch_transport(rt.handle, fetchId, kind === "h2");
  }
  // Fetch IDs belong to the engine, while rendering and pacing belong to the current
  // query. Hard cancellation aborts every signal before an engine handle can be reused.
  // Only unpaced transfers measure the network. A later paced run can still own the body.
  //
  // Deadlines: `fetchTimeouts.headerMs` bounds fetch() until response headers and
  // `fetchTimeouts.idleMs` bounds every body read. The idle clock only runs while
  // awaiting the network, never while this worker deliberately parks the reader
  // on backpressure (PaceGate, frame slices, step/throttle pacing). An expired
  // deadline aborts the request and fails it through rg_fetch_fail with the cause.
  async function startFetch(fetchId, sourceId, offset, len, noStore, measureNetwork) {
    const url = rt.sourceIdToUrl.get(sourceId);
    const epoch = rt.generation, ctrl = new AbortController();
    const { headerMs, idleMs } = rt.fetchTimeouts;
    let timedOut = null;
    const expire = (error) => { timedOut = error; ctrl.abort(error); };
    const stale = () => epoch !== rt.generation || (ctrl.signal.aborted && !timedOut);
    // Transport-level cause of this fetch's failure, handed to the engine with it
    // (per fetch, so concurrent failures on different scenes never clobber each other).
    let cause = "";
    rt.activeControllers.get(fetchId)?.abort();
    rt.activeControllers.set(fetchId, ctrl);
    let ticket;
    let measure = measureNetwork;
    try {
      const href = new URL(url, self.location.href);
      href.hash = "";
      const started = performance.now();
      const pending = fetch(href, {
        headers: { Range: `bytes=${offset}-${offset + len - 1n}` },
        cache: noStore ? "no-store" : "default",
        signal: ctrl.signal,
      });
      ticket = timings.track(href.href, started, performance.now());
      const resp = await deadline(pending, headerMs, "headers", href.href, expire);
      if (ctrl.signal.aborted) return;
      const headersAt = performance.now();
      ctrl.receivedHeaders = true;
      observeProto(url, latestEntry(href.href));
      configureTransport(url, sourceId, fetchId);
      const crStart = parseContentRangeStart(resp.headers.get("Content-Range"));
      if (rt.wasm.rg_response_begin(rt.handle, fetchId, resp.status, crStart !== null ? 1 : 0, crStart ?? 0n) !== 0) {
        cause = resp.status === 200
          ? "HTTP 200: the server ignored the Range header"
          : resp.status !== 206 ? `HTTP ${resp.status} ${resp.statusText}`.trim() : rt.lastErrorText() || "Range response rejected";
        throw Error("Range response rejected");
      }

      rt.currentRun?.pump(); // Headers can release sibling ranges while the first body streams.
      const reader = resp.body.getReader();
      while (!stale()) {
        // The idle deadline covers only this network wait.
        const { value, done } = await deadline(reader.read(), idleMs, "body", href.href, expire);
        if (stale()) return;
        if (done) break;

        let pos = 0;
        while (pos < value.byteLength) {
          if (stale()) return;
          const available = Math.min(INGEST_SLAB_BYTES, value.byteLength - pos);
          const owned = rt.wasm.rg_foreground_bytes(rt.handle, fetchId, available);
          const run = owned ? rt.currentRun : null;
          if (run && !run.measureNetwork) measure = false;
          if (run) {
            await run.waitForSlice();
            if (stale()) return;
            if (rt.currentRun !== run) continue;
          } else {
            // Background (retained) bytes decode too: keep them inside frame slices.
            while (rt.slice.exhausted) await rt.slice.turn();
            if (stale()) return;
          }
          const n = run ? Math.min(owned, run.maxSlice) : available;
          new Uint8Array(rt.memory.buffer, rt.ingestPtr, n).set(value.subarray(pos, pos + n));
          const ingestStart = performance.now();
          rt.wasm.rg_set_clock_ms?.(rt.handle, ingestStart);
          const ok = rt.wasm.rg_ingest_bytes(rt.handle, fetchId, rt.ingestPtr, n);
          const ingestMs = performance.now() - ingestStart;
          rt.wasmCpuMs += ingestMs;
          rt.slice.charge(ingestMs);
          if (ok !== 0) { cause = "range decode failed: " + (rt.lastErrorText() || "invalid block data"); throw Error(cause); }
          pos += n;
          run?.onBytes(n);
          rt.currentRun?.pump();
          if (stale()) return;
          const bytesPerMs = run?.bytesPerMs;
          if (bytesPerMs && n / bytesPerMs >= 1) {
            await throttleDelay(n / bytesPerMs, ctrl.signal);
          }
        }
      }

      if (ctrl.signal.aborted) return;
      const entry = timings.entry(ticket);
      if (observeProto(url, entry ?? latestEntry(href.href))) configureTransport(url, sourceId);
      const sample = measure && networkSample(entry, href.origin === self.location.origin,
        started, headersAt, performance.now(), noStore);
      if (sample && sample.rtt > 0 && sample.end > sample.start) {
        rt.wasm.rg_observe_fetch(rt.handle, fetchId, sample.rtt, BigInt(sample.start), BigInt(sample.end));
      }
      rt.wasm.rg_fetch_end(rt.handle, fetchId, 1);
      rt.currentRun?.pump();
    } catch (err) {
      if (stale()) return;
      // fetch() rejects with a bare TypeError on DNS, TLS and CORS failures.
      const timeout = timedOut ?? (err instanceof FetchTimeoutError ? err : null);
      if (timeout) cause = timeout.message;
      // fetch() rejects with a bare TypeError on DNS, TLS and CORS failures.
      else if (err?.name === "TypeError") cause = `network or CORS error: ${err.message}`;
      else cause ||= err?.message ?? String(err);
      ctrl.abort();
      failFetch(fetchId, `${url}: ${cause}`);
      rt.currentRun?.pump();
    } finally {
      if (ticket) timings.release(ticket);
      // A replacement engine may already have issued this numeric ID again.
      if (rt.activeControllers.get(fetchId) === ctrl) rt.activeControllers.delete(fetchId);
    }
  }

  Object.assign(rt, { configureTransport, startFetch });
}
