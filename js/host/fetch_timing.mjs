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

/** Fields used by the same Rust range contract on both sides of dispatch. */
export function responseHeaders(response, fetchId) {
  const h = response.headers;
  const range = /^bytes (\d+)-(\d+)\/(\d+|\*)$/i.exec(h.get("Content-Range") ?? "");
  const etag = h.get("ETag"), modified = Date.parse(h.get("Last-Modified") ?? "");
  const validator = etag && !etag.startsWith("W/") ? etag :
    Number.isFinite(modified) ? new Date(modified).toUTCString() : etag;
  return { fetchId, status:response.status,
    completeLength:range && range[3] !== "*" ? BigInt(range[3]) : null,
    crStart:range ? BigInt(range[1]) : null, crEnd:range ? BigInt(range[2]) : null,
    len:h.has("Content-Length") ? BigInt(h.get("Content-Length")) : null,
    validator };
}
