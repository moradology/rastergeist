import { RequestHttpError, classifyResponse } from "./redact.js";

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

const HTTP_MONTHS = {
  Jan: 0, Feb: 1, Mar: 2, Apr: 3, May: 4, Jun: 5,
  Jul: 6, Aug: 7, Sep: 8, Oct: 9, Nov: 10, Dec: 11,
};

/**
 * Strictly parse an RFC 9110 §5.6.7 HTTP-date (IMF-fixdate, obsolete RFC 850, or asctime)
 * into non-negative Unix seconds (`BigInt`), or `null` if invalid or pre-1970.
 */
export function parseHttpDateSecs(raw) {
  if (typeof raw !== "string") return null;
  const s = raw.trim();
  let year, month, day, hour, min, sec;
  let m = /^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), (\d{2}) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (\d{4}) (\d{2}):(\d{2}):(\d{2}) GMT$/.exec(s);
  if (m) {
    day = Number(m[1]); month = HTTP_MONTHS[m[2]]; year = Number(m[3]);
    hour = Number(m[4]); min = Number(m[5]); sec = Number(m[6]);
  } else if ((m = /^(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), (\d{2})-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-(\d{2}) (\d{2}):(\d{2}):(\d{2}) GMT$/.exec(s))) {
    day = Number(m[1]); month = HTTP_MONTHS[m[2]];
    const yy = Number(m[3]);
    year = yy >= 70 ? 1900 + yy : 2000 + yy;
    hour = Number(m[4]); min = Number(m[5]); sec = Number(m[6]);
  } else if ((m = /^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) ( \d|\d{2}) (\d{2}):(\d{2}):(\d{2}) (\d{4})$/.exec(s))) {
    month = HTTP_MONTHS[m[1]]; day = Number(m[2].trim());
    hour = Number(m[3]); min = Number(m[4]); sec = Number(m[5]); year = Number(m[6]);
  } else {
    return null;
  }
  if (hour > 23 || min > 59 || sec > 59 || day < 1 || day > 31) return null;
  const ms = Date.UTC(year, month, day, hour, min, sec);
  if (!Number.isFinite(ms) || ms < 0) return null;
  const d = new Date(ms);
  if (d.getUTCFullYear() !== year || d.getUTCMonth() !== month || d.getUTCDate() !== day) {
    return null;
  }
  const secs = BigInt(Math.floor(ms / 1000));
  return secs <= 0xffffffffffffffffn ? secs : null;
}

/** Fields used by the same Rust range contract on both sides of dispatch. */
export function responseHeaders(response, fetchId, start, end, { strictRange = false } = {}) {
  try {
    return parseResponseHeaders(response, fetchId, start, end, strictRange);
  } catch (error) {
    if (error?.name === "RequestHttpError") throw error;
    throw new RequestHttpError("range-invalid", { status: response.status, message: error?.message });
  }
}

function parseResponseHeaders(response, fetchId, start, end, strictRange) {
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
  const etag = h.get("ETag");
  const lastModifiedSecs = parseHttpDateSecs(h.get("Last-Modified"));
  const validator = strongETag(etag) ? etag :
    lastModifiedSecs != null ? new Date(Number(lastModifiedSecs) * 1000).toUTCString() : etag;
  return { fetchId, status: response.status,
    completeLength, crStart, crEnd,
    len: h.has("Content-Length") ? unsigned(h.get("Content-Length")) : null,
    validator, etag, lastModifiedSecs };
}

// Both workers consume a chunk completely before requesting the next one.
// Keep the original decoder and cursor alive across one conditional suffix GET.
// `strictRange` applies the initial read's range policy to the resume: a suffix 206 whose
// Content-Range CORS hid is then range-invalid, never a source change.
export function rangeReader(response, initial, signal, { read, resume, changed, strictRange = false }) {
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
      // A 401/403/429/503 is never a validator change: classify it before reading any header.
      const denied = classifyResponse(next, 2, parseRetryAfter(next.headers?.get?.("Retry-After") ?? null));
      if (denied) {
        try { await next.body?.cancel(); } catch {}
        denied.phase = "resume";
        throw denied;
      }
      let h;
      try {
        h = responseHeaders(next, initial.fetchId, cursor, initial.crEnd, { strictRange });
      } catch (error) {
        try { await next.body?.cancel(); } catch {}
        error.phase = "resume";
        error.attempt = 2;
        throw error;
      }
      if (h.status === 412 || (h.status === 206 &&
          (h.validator !== initial.validator || h.completeLength !== initial.completeLength))) {
        try { await next.body?.cancel(); } catch {}
        // Notifying the engine may itself reject the new validator: the typed, classified
        // error below is what the read reports either way.
        try { changed(h); } catch {}
        throw new RequestHttpError("source-changed", { status: h.status, phase: "resume", attempt: 2,
          message: "source changed during range resume" });
      }
      if (h.status !== 206 || h.crStart !== cursor || h.crEnd !== initial.crEnd ||
          (h.len != null && h.len !== h.crEnd - cursor + 1n)) {
        try { await next.body?.cancel(); } catch {}
        const code = h.status === 200 ? "range-ignored" : h.status === 416 ? "range-unavailable" : "range-invalid";
        throw new RequestHttpError(code, { status: h.status, phase: "resume", attempt: 2,
          ...(code === "range-invalid" ? { message: "invalid resumed Content-Range" } : {}) });
      }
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


// ---------------------------------------------------------------------------------------------
// Transient throttling (429/503): Retry-After, backoff and per-origin cooldowns
// ---------------------------------------------------------------------------------------------

/** Physical attempts one logical read may spend across auth refresh, throttle retries and resume. */
export const MAX_ATTEMPTS = 4;
const BACKOFF_BASE_MS = 250;
const BACKOFF_CAP_MS = 4000;

/**
 * The delay (ms) a visible `Retry-After` asks for: delta-seconds or an HTTP-date. `null` when the
 * header is hidden (CORS), missing or invalid; a date in the past is `0`.
 */
export function parseRetryAfter(raw, nowMs = Date.now()) {
  if (typeof raw !== "string") return null;
  const s = raw.trim();
  if (/^\d{1,9}$/.test(s)) return Number(s) * 1000;
  const secs = parseHttpDateSecs(s);
  return secs == null ? null : Math.max(0, Number(secs) * 1000 - nowMs);
}

/** Capped exponential backoff with full jitter for the `n`th (0-based) transient retry. */
export function backoffMs(n, rng = Math.random, capMs = BACKOFF_CAP_MS) {
  return Math.floor(rng() * Math.min(Math.max(0, capMs), BACKOFF_CAP_MS, BACKOFF_BASE_MS * 2 ** n));
}

/** Sleep `ms`, rejecting with the signal's reason (and freeing the timer) as soon as it aborts. */
export function sleepAbortable(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(signal.reason); return; }
    const onAbort = () => { clearTimeout(timer); reject(signal.reason); };
    const timer = setTimeout(() => { signal?.removeEventListener("abort", onAbort); resolve(); }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Shared per-origin cooldowns of one access scope. A 429/503 on an origin pauses every
 * configured read of that origin (planner and decoders alike) without stalling other origins.
 * `onNote(origin, untilMs, status)` fires when a cooldown is extended (not for `silent` notes).
 */
export class OriginCooldowns {
  constructor(now = Date.now) {
    this.now = now;
    this.entries = new Map();
    this.onNote = null;
  }
  note(origin, untilMs, status, silent = false) {
    const prev = this.entries.get(origin);
    if (prev && prev.until >= untilMs) return false;
    this.entries.set(origin, { until: untilMs, status });
    if (!silent) this.onNote?.(origin, untilMs, status);
    return true;
  }
  /** `{ ms, status }` still to wait for `origin` (`ms` is 0 when it is not cooling down). */
  remaining(origin) {
    const entry = this.entries.get(origin);
    if (!entry) return { ms: 0, status: 0 };
    const ms = entry.until - this.now();
    if (ms <= 0) { this.entries.delete(origin); return { ms: 0, status: 0 }; }
    return { ms, status: entry.status };
  }
  /** `[{ origin, until, status }]` of every origin still cooling down (to seed a new peer). */
  active() {
    const t = this.now();
    const out = [];
    for (const [origin, { until, status }] of this.entries) {
      if (until > t) out.push({ origin, until, status });
      else this.entries.delete(origin);
    }
    return out;
  }
  clear() {
    this.entries.clear();
  }
}
