// Source-level redaction and logical source identity.
//
// Diagnostics, telemetry, error messages and share links carry at most a redacted URL:
// `origin + pathname`, never a query, fragment or userinfo. Protected URLs (those of a
// protected access route, or any URL that carries credentials) are omitted entirely.
// Raw server bodies, request headers, validators and hook error strings never reach a
// diagnostic: callers report a status code or a fixed phrase instead.
//
// Logical identity separates *which object* a URL names from *how the request was
// authorized*: the path plus its version selectors (S3 `versionId`, Azure
// `versionid`/`snapshot`, GCS `generation`). A rotated signature keeps the logical identity;
// a different version does not. `identityKey` mirrors `identity_key` in
// `crates/rg-session/src/registry.rs` byte for byte.

/** Query parameter names that carry credentials or signatures (case-insensitive). */
export const SIGNED_PARAM = /^(x-amz-signature|x-amz-credential|x-amz-security-token|x-goog-signature|x-goog-credential|sig|signature|policy|key-pair-id|awsaccesskeyid|token|access_token|id_token|api_key|apikey|x-api-key|secret|password|auth|authorization|credential)$/i;

/** Query parameter names that select a distinct object version (case-insensitive). */
export const VERSION_PARAMS = Object.freeze(["versionid", "generation", "snapshot"]);

const isVersionParam = (name) => VERSION_PARAMS.includes(String(name).toLowerCase());

function parse(url, base) {
  try {
    return base === undefined ? new URL(String(url)) : new URL(String(url), base);
  } catch {
    try { return new URL(String(url), globalThis.location?.href); } catch { return null; }
  }
}

/** True when `url` carries userinfo or a credential/signature query parameter. */
export function hasCredentials(url, base) {
  const u = parse(url, base);
  if (!u) return /[?&](x-amz-signature|x-goog-signature|sig|signature|token)=/i.test(String(url)) ||
    /^[a-z][a-z0-9+.-]*:\/\/[^/?#]*@/i.test(String(url));
  if (u.username || u.password) return true;
  for (const name of u.searchParams.keys()) if (SIGNED_PARAM.test(name)) return true;
  return false;
}

/**
 * A URL safe for diagnostics: `origin + pathname`, without query, fragment or userinfo.
 * Unparseable input is cut at its first `?`/`#` and stripped of a userinfo prefix.
 */
export function redactUrl(url, base) {
  const u = parse(url, base);
  if (!u) {
    return String(url ?? "").split(/[?#]/, 1)[0].replace(/^([a-z][a-z0-9+.-]*:\/\/)[^/@]*@/i, "$1");
  }
  if (u.protocol === "blob:" || u.protocol === "data:") return u.protocol;
  return u.origin === "null" ? u.protocol : u.origin + u.pathname;
}

/** The diagnostic form of `url` under `access`: omitted ("[protected]") or redacted. */
export function diagnosticUrl(url, access = "public") {
  return access === "protected" || hasCredentials(url) ? "[protected]" : redactUrl(url);
}

const URL_IN_TEXT = /\b[a-z][a-z0-9+.-]*:\/\/[^\s"'<>()`]+/gi;

/**
 * Redact every URL embedded in free text (error messages from fetch, timeouts, engines): a URL
 * with credentials, or whose redacted form is in `protectedUrls`, becomes "[protected]"; any
 * other keeps only its origin and path.
 */
export function redactText(text, protectedUrls) {
  return String(text ?? "").replace(URL_IN_TEXT, (match) => {
    const trail = /[.,;:!]+$/.exec(match)?.[0] ?? "";
    const url = trail ? match.slice(0, -trail.length) : match;
    const bare = redactUrl(url);
    return (hasCredentials(url) || protectedUrls?.has(bare) ? "[protected]" : bare) + trail;
  });
}

/**
 * Logical identity of a raw URL string: the part before `?`/`#` plus the sorted version
 * selectors. Mirrors the engine's `identity_key` (header-pack claims and source identity).
 */
export function identityKey(href) {
  const s = String(href);
  const noHash = s.slice(0, s.includes("#") ? s.indexOf("#") : s.length);
  const q = noHash.indexOf("?");
  if (q < 0) return noHash;
  const kept = noHash.slice(q + 1).split("&").filter((pair) => isVersionParam(pair.split("=", 1)[0]));
  if (!kept.length) return noHash.slice(0, q);
  kept.sort();
  return noHash.slice(0, q) + "?" + kept.join("&");
}

/**
 * Logical source URL: the parsed HTTP(S) URL without userinfo, fragment, signatures or any
 * other query parameter except the version selectors. Null for unparseable input.
 */
export function logicalUrl(url, base) {
  const u = parse(url, base);
  if (!u) return null;
  return identityKey(u.origin + u.pathname + u.search);
}

/**
 * Signature metadata that rotates with every presigned URL without selecting a different
 * object (expiry, signing date, algorithm, signed headers, Azure SAS fields).
 */
export const SIGNING_PARAM = /^(x-amz-date|x-amz-expires|x-amz-algorithm|x-amz-signedheaders|x-amz-content-sha256|x-goog-date|x-goog-expires|x-goog-algorithm|x-goog-signedheaders|expires|se|st|sp|sv|sr|spr|ss|srt|sip|si|skoid|sktid|skt|ske|sks|skv|sdd)$/i;

/**
 * Representation identity of a URL: origin + path plus every query parameter that is neither
 * a credential (`SIGNED_PARAM`) nor rotating signature metadata (`SIGNING_PARAM`), in a
 * stable order. Unlike `logicalUrl` it keeps selectors such as `?tenant=red`, so two
 * representations of one path never share an engine source. Null for unparseable input.
 */
export function representationUrl(url, base) {
  const u = parse(url, base);
  if (!u) return null;
  const kept = [...u.searchParams].filter(([name]) => !SIGNED_PARAM.test(name) && !SIGNING_PARAM.test(name));
  kept.sort(([a, x], [b, y]) => (a < b ? -1 : a > b ? 1 : x < y ? -1 : x > y ? 1 : 0));
  const query = new URLSearchParams(kept).toString();
  return u.origin + u.pathname + (query ? "?" + query : "");
}

/** True when the URL names a specific object version (S3, GCS or Azure selectors). */
export function isVersioned(url, base) {
  const u = parse(url, base);
  if (!u) return false;
  for (const name of u.searchParams.keys()) if (isVersionParam(name)) return true;
  return false;
}

// ---------------------------------------------------------------------------------------------
// Typed, redacted network diagnostics (`RequestError`)
// ---------------------------------------------------------------------------------------------

const REQUEST_ERROR_MESSAGES = Object.freeze({
  unauthorized: "HTTP 401: access denied",
  forbidden: "HTTP 403: access denied",
  "rate-limited": "HTTP 429: too many requests",
  unavailable: "HTTP 503: service unavailable",
  "network-or-cors": "network or CORS error: the request failed before a response was readable",
  provider: "credential provider failed",
  "range-ignored": "HTTP 200: the server ignored the Range header",
  "range-unavailable": "HTTP 416: the requested byte range is not satisfiable",
  "range-invalid": "the server sent an invalid or missing Content-Range",
  truncated: "the response ended before the requested range",
  "source-changed": "the source changed while it was being read",
});

/** The `RequestError.code` a response status maps to when it is a classified failure. */
export function statusCode(status) {
  if (status === 401) return "unauthorized";
  if (status === 403) return "forbidden";
  if (status === 429) return "rate-limited";
  if (status === 503) return "unavailable";
  if (status === 416) return "range-unavailable";
  return "http";
}

/**
 * A failed HTTP exchange or range contract. Carries only a classified `code`, the status, the
 * visible `Retry-After` (ms) and the 1-based physical `attempt`: never a URL, header or body.
 */
export class RequestHttpError extends Error {
  constructor(code, { status, retryAfterMs, attempt = 1, phase, message } = {}) {
    super(message ?? REQUEST_ERROR_MESSAGES[code] ?? (status != null ? `HTTP ${status}` : "request failed"));
    this.name = "RequestHttpError";
    this.code = code;
    if (status != null) this.status = status;
    if (retryAfterMs != null) this.retryAfterMs = retryAfterMs;
    this.attempt = attempt;
    if (phase) this.phase = phase;
  }
}

/** A readable 401/403/429/503, or null. Classified before any header parsing or cache write. */
export function classifyResponse(response, attempt = 1, retryAfterMs) {
  const status = response?.status;
  if (status !== 401 && status !== 403 && status !== 429 && status !== 503) return null;
  return new RequestHttpError(statusCode(status), { status, retryAfterMs, attempt });
}

/**
 * The redacted `RequestError` for a failed request, or null when `error` is no network failure
 * (a cancellation, a closed scope, a decode error). `ctx`: { requestId, kind, phase, method,
 * attempt, origin, sourceRef, queryId, seq }. An opaque Fetch `TypeError` never gets a status.
 */
export function requestErrorFor(error, ctx = {}) {
  const name = error?.name;
  let code = null, status, retryAfterMs, phase = ctx.phase ?? "headers", attempt = ctx.attempt ?? 1, message;
  if (name === "RequestHttpError") {
    ({ code, status, retryAfterMs } = error);
    attempt = error.attempt ?? attempt;
    if (error.phase) phase = error.phase;
    message = error.message;
  } else if (name === "RequestAuthError") {
    status = error.status;
    code = statusCode(status);
    if (code !== "unauthorized" && code !== "forbidden") code = "http";
    if (error.attempt != null) attempt = error.attempt;
  } else if (name === "RequestRejectedError") {
    if (/^provider/.test(error.code ?? "")) { code = "provider"; phase = "prepare"; }
    else if (error.code === "redirect") code = "http";
    else if (error.code === "aborted" || error.code === "cancelled") return null;
    else { code = "http"; phase = "prepare"; }
    message = code === "provider" ? REQUEST_ERROR_MESSAGES.provider : `request rejected: ${error.code ?? "invalid"}`;
  } else if (name === "TimeoutError" && (error.phase === "headers" || error.phase === "body")) {
    code = "timeout";
    phase = error.phase;
    message = error.phase === "headers"
      ? "timed out waiting for response headers" : "stalled: no response bytes before the idle deadline";
  } else if (name === "TypeError") {
    code = "network-or-cors";
  } else {
    return null;
  }
  // A suffix resume keeps its phase whatever failed inside it.
  if (ctx.phase === "resume") phase = "resume";
  const out = {
    name: "RequestError",
    message: message ?? REQUEST_ERROR_MESSAGES[code] ?? (status != null ? `HTTP ${status}` : "request failed"),
    code,
    requestId: ctx.requestId ?? "",
    kind: ctx.kind ?? "raster",
    phase,
    method: ctx.method ?? "GET",
    attempt,
  };
  if (status != null && code !== "network-or-cors") out.status = status;
  if (retryAfterMs != null) out.retryAfterMs = retryAfterMs;
  for (const key of ["origin", "sourceRef", "queryId", "seq"]) if (ctx[key] != null) out[key] = ctx[key];
  return out;
}

/** The `RequestError` for an unsuccessful (already readable) response of a catalog read. */
export function statusRequestError(status, ctx = {}) {
  const code = statusCode(status);
  return requestErrorFor(new RequestHttpError(code, { status, retryAfterMs: ctx.retryAfterMs, attempt: ctx.attempt ?? 1 }), ctx);
}

/**
 * Attach the redacted `RequestError` of `error` as `error.network` (catalog errors). The error
 * itself is returned unchanged otherwise.
 */
export function withNetwork(error, ctx = {}) {
  if (error && typeof error === "object" && !error.network) {
    const network = requestErrorFor(error, ctx);
    if (network) error.network = network;
  }
  return error;
}

let catalogSerial = 0;

/** A request id for a caller-thread (catalog) read, unique within this realm. */
export function catalogRequestId() {
  return `cat${++catalogSerial}`;
}

/**
 * An `Error(message)` for an unsuccessful catalog response, carrying the redacted
 * `RequestError` as `error.network`. `ctx`: { kind, method, origin?, retryAfterMs? }.
 */
export function httpFailure(message, status, ctx = {}) {
  const error = new Error(message);
  const network = statusRequestError(status, { phase: "headers", requestId: catalogRequestId(), ...ctx });
  if (network) error.network = network;
  return error;
}

/** `withNetwork` for a thrown fetch failure of a catalog read (an opaque `TypeError`, a typed error). */
export function catalogFailure(error, ctx = {}) {
  return withNetwork(error, { phase: "headers", requestId: catalogRequestId(), ...ctx });
}
