// A Range header is not exposed in PerformanceResourceTiming. Only attribute a
// fetch if its synchronous issue window identifies exactly one resource entry.
export function matchFetchTiming(entries, started, issued, sharedStart = false, sharedEnd = false) {
  const matches = entries.filter(e => e.initiatorType === "fetch" &&
    e.startTime >= started && e.startTime <= issued &&
    !(sharedStart && e.startTime === started) && !(sharedEnd && e.startTime === issued));
  return matches.length === 1 ? matches[0] : null;
}

export function networkSample(entry, sameOrigin, started, headersAt, ended, bypassedCache = false) {
  if (!entry) return null;
  // Without TAO, transferSize and all detailed timestamps are redacted to zero.
  const disclosed = sameOrigin || entry.requestStart > 0 || entry.encodedBodySize > 0;
  if (entry.deliveryType === "cache") return null;
  // A redacted zero on a cacheable request cannot prove either provenance.
  // A no-store fetch can still provide wall-clock TTFB on such origins.
  if (entry.transferSize === 0 && disclosed) return null;
  if (!(entry.transferSize > 0) && !bypassedCache) return null;
  const rtt = entry.requestStart > 0
    ? entry.responseStart - entry.requestStart : headersAt - started;
  const start = entry.responseStart > 0 ? entry.responseStart : headersAt;
  const end = entry.responseEnd > 0 ? entry.responseEnd : ended;
  return { rtt: Math.round(rtt), start: Math.round(start), end: Math.round(end) };
}

// Preserve active requests' entries across buffer rotation. A coarse timer can
// give concurrent issues a shared boundary. Entries on that boundary are ambiguous.
export function timingTracker(perf) {
  const active = new Set();
  let lastIssued = -1;
  const atBoundary = new Map();
  function entries(t) {
    return (perf.getEntriesByName?.(t.url, "resource") ?? []).filter(e =>
      e.initiatorType === "fetch" && e.startTime >= t.started && e.startTime <= t.issued);
  }
  perf.setResourceTimingBufferSize?.(1024);
  perf.addEventListener?.("resourcetimingbufferfull", () => {
    for (const t of active) t.saved.push(...entries(t));
    perf.clearResourceTimings();
  });
  return {
    track(url, started, issued) {
      const t = { url, started, issued, saved: [], sharedStart: false, sharedEnd: false };
      const previous = atBoundary.get(url);
      if (previous && lastIssued === started) previous.sharedEnd = t.sharedStart = true;
      if (issued !== lastIssued) atBoundary.clear();
      lastIssued = issued;
      atBoundary.set(url, t);
      active.add(t);
      return t;
    },
    entry(t) {
      return matchFetchTiming([...t.saved, ...entries(t)], t.started, t.issued, t.sharedStart, t.sharedEnd);
    },
    release(t) {
      active.delete(t);
      t.saved.length = 0;
    },
  };
}

function unsigned(value) {
  if (!/^\d+$/.test(value)) throw new Error("invalid HTTP range length");
  const n = BigInt(value);
  if (n > 0xffffffffffffffffn) throw new Error("oversized HTTP range length");
  return n;
}

function strongETag(tag) {
  return /^"[\x21\x23-\x7e\x80-\xff]*"$/.test(tag);
}

export function rangeHeaders(start, end, validator, sendIfMatch = false) {
  const headers = { Range: `bytes=${start}-${end}` };
  if (sendIfMatch && strongETag(validator)) headers["If-Match"] = validator;
  return headers;
}

/** Fields used by the same Rust range contract on both sides of dispatch. */
export function responseHeaders(response, fetchId, start, end, { strictRange = false } = {}) {
  const h = response.headers;
  const raw = h.get("Content-Range");
  const range = /^bytes (\d+)-(\d+)\/(\d+)$/i.exec(raw ?? "");
  let crStart = null, crEnd = null, completeLength = null;
  if (response.status === 206) {
    if (range) {
      crStart = unsigned(range[1]);
      crEnd = unsigned(range[2]);
      completeLength = unsigned(range[3]);
      if (crStart > crEnd || crEnd >= completeLength) throw new Error("invalid Content-Range");
    } else if (!strictRange && response.type === "cors" && raw === null && start != null && end != null) {
      // CORS may hide the header. Require the full requested body in this case.
      crStart = start;
      crEnd = end;
    } else {
      throw new Error("missing or invalid Content-Range");
    }
  }
  const etag = h.get("ETag"), modified = Date.parse(h.get("Last-Modified") ?? "");
  const lastModifiedSecs = Number.isFinite(modified) ? BigInt(Math.floor(modified / 1000)) : null;
  const validator = strongETag(etag) ? etag :
    Number.isFinite(modified) ? new Date(modified).toUTCString() : etag;
  return { fetchId, status: response.status,
    completeLength, crStart, crEnd,
    len: h.has("Content-Length") ? unsigned(h.get("Content-Length")) : null,
    validator, etag, lastModifiedSecs };
}

// Both workers consume a chunk completely before requesting the next one.
// Keep the original decoder and cursor alive across one conditional suffix GET.
export function rangeReader(response, initial, signal, { read, resume, changed }) {
  let reader = response.body.getReader(), cursor = initial.crStart, retried = false;
  return async () => {
    let part;
    try {
      part = await read(reader);
      if (part.done && cursor <= initial.crEnd && !retried && strongETag(initial.validator))
        throw new Error("premature EOF");
    } catch (error) {
      if (signal.aborted || retried || !strongETag(initial.validator) ||
          cursor > initial.crEnd || error?.name === "AbortError") throw error;
      retried = true;
      const next = await resume(rangeHeaders(cursor, initial.crEnd, initial.validator, true));
      signal.throwIfAborted();
      const h = responseHeaders(next, initial.fetchId, cursor, initial.crEnd);
      if (h.status === 412 || (h.status === 206 &&
          (h.validator !== initial.validator || h.completeLength !== initial.completeLength))) {
        changed(h);
        throw new Error("source changed during range resume");
      }
      if (h.status !== 206 || h.crStart !== cursor || h.crEnd !== initial.crEnd ||
          (h.len != null && h.len !== h.crEnd - cursor + 1n))
        throw new Error("invalid resumed Content-Range");
      reader = next.body.getReader();
      part = await read(reader);
    }
    if (!part.done) cursor += BigInt(part.value.byteLength);
    return part;
  };
}

// Whole bodies never use byte cursors, range cache entries or suffix retries.
export function wholeReader(response, maxBytes, read) {
  if (response.status !== 200 || response.headers.has("Content-Range"))
    throw new Error("Expected a whole HTTP 200 response");
  const reader = response.body?.getReader();
  let received = 0n;
  return async () => {
    const part = reader ? await read(reader) : { done: true };
    if (!part.done && (received += BigInt(part.value.byteLength)) > maxBytes) {
      void reader.cancel().catch(() => {});
      throw new Error("Whole object exceeds byte limit");
    }
    return part;
  };
}
