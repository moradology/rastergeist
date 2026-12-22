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

/** Signature metadata recognizable by name alone: like a credential, never part of an identity. */
const SIGNING_PARAM = /^x-(amz|goog)-(date|expires|algorithm|signedheaders)$/i;

/**
 * Presigning schemes whose other parameters have names that could also select an object. One counts
 * only when each `need` parameter is present exactly once and each `may` parameter at most once
 * (exact case), every value has the shape its signers emit, and `rest` holds. It then owns those
 * names. `keep` names are no part of the signature itself: they stay in every identity, and only
 * `readsObject` ignores the ones a hook added.
 */
const COUNT = /^\d{1,11}$/, BASE64 = /^[A-Za-z0-9+/]{27,}={0,2}$/, URL_BASE64 = /^[\w~-]{40,}$/;
const DATE = /^\d{4}-\d\d-\d\d$/, TIME = /^\d{4}-\d\d-\d\d(T\d\d:\d\d(:\d\d(\.\d+)?)?(Z|[+-]\d\d:\d\d))?$/;
const GUID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;
const DELEGATED = { skoid: GUID, sktid: GUID, skt: TIME, ske: TIME, sks: /^b$/, skv: DATE };
const SIGNING_SCHEMES = [
  // Constants the AWS SDK for JavaScript v3 adds to a presigned S3 GetObject.
  { need: { "X-Amz-Algorithm": /^AWS4-HMAC-SHA256$/, "X-Amz-Credential": /^.+\/\d{8}\/[^/]+\/s3\/aws4_request$/,
    "X-Amz-Date": /^\d{8}T\d{6}Z$/, "X-Amz-Expires": COUNT, "X-Amz-SignedHeaders": /^[a-z0-9-]+(;[a-z0-9-]+)*$/,
    "X-Amz-Signature": /^[0-9a-f]{64}$/i },
  may: { "X-Amz-Content-Sha256": /^(UNSIGNED-PAYLOAD|[0-9a-f]{64})$/, "x-amz-checksum-mode": /^ENABLED$/, "x-id": /^GetObject$/ },
  keep: ["X-Amz-Content-Sha256", "x-amz-checksum-mode", "x-id"] },
  // AWS V2, Google Cloud Storage V2, CloudFront (canned policy) and Google Cloud CDN.
  { need: { AWSAccessKeyId: /^\w{16,}$/, Expires: COUNT, Signature: BASE64 } },
  { need: { GoogleAccessId: /^[\w.@-]+$/, Expires: COUNT, Signature: BASE64 }, keep: ["GoogleAccessId"] },
  { need: { "Key-Pair-Id": /^[A-Z0-9]{10,}$/, Expires: COUNT, Signature: URL_BASE64 } },
  { need: { KeyName: /./, Expires: COUNT, Signature: /^[\w-]{27}=?$/ }, keep: ["KeyName"] },
  // Azure SAS: what it grants stays.
  { need: { sig: /^[A-Za-z0-9+/]{43}=$/, sv: DATE },
    may: { sp: /^[a-z]+$/, si: /./, st: TIME, se: TIME, sr: /^(b|bv|bs|c|d|f|s)$/, ss: /^[bfqt]+$/, srt: /^[sco]+$/,
      spr: /^https(,http)?$/, sip: /^[\d.]+(-[\d.]+)?$/, sdd: /^\d+$/, ...DELEGATED },
    keep: ["sv", "sp", "si", "sr", "ss", "srt", "spr", "sip", "sdd"],
    rest: (has) => (has("si") || (has("sp") && has("se"))) && (has("sr") ? !has("ss") && !has("srt") : has("ss") && has("srt")) &&
      new Set(Object.keys(DELEGATED).map(has)).size === 1 },
];

/** The query pairs of an absolute URL without fragment: `{ raw, name, value }` in their original order. */
function queryPairs(href) {
  const q = href.indexOf("?");
  return q < 0 ? [] : href.slice(q + 1).split("&").map((raw) => {
    // One leading "?" is dropped by URLSearchParams: give it one, so a name keeps its own.
    const [[name, value] = ["", ""]] = new URLSearchParams("?" + raw);
    return { raw, name, value };
  });
}

/**
 * The names `scheme` owns among `pairs`, or null when the URL is not (exactly) signed by it. Given
 * the `unsigned` URL's names, it also owns every `keep` name that is not among them.
 */
function signedNames({ need, may = {}, keep = [], rest }, pairs, unsigned) {
  const found = new Set();
  for (const [name, shape] of Object.entries({ ...need, ...may })) {
    const values = pairs.filter((p) => p.name === name);
    if (values.length > 1 || (values.length ? !shape.test(values[0].value) : name in need)) return null;
    if (values.length) found.add(name);
  }
  return rest && !rest((name) => found.has(name)) ? null : [...found].filter((name) =>
    !keep.includes(name) || (unsigned && !unsigned.has(name)));
}

/**
 * Identity of the object a URL reads, or null for unparseable input: the URL as sent (every query
 * pair in its original order and encoding: a server may tell `a+b` from `a%20b`, or `b=1&b=2` from
 * `b=2&b=1`) without fragment, userinfo, credentials (`SIGNED_PARAM`), their `SIGNING_PARAM`
 * metadata and what one complete signature of a known scheme owns. Anything else may select an
 * object and stays. `unsigned` (names, see `signedNames`) serves `readsObject` only: its result is
 * never a key.
 */
export function objectUrl(url, base, unsigned) {
  const u = parse(url, base);
  if (!u) return null;
  u.username = u.password = u.hash = "";
  const q = u.href.indexOf("?");
  if (q < 0) return u.href;
  const pairs = queryPairs(u.href);
  const schemes = SIGNING_SCHEMES.map((scheme) => signedNames(scheme, pairs, unsigned)).filter(Boolean);
  const owned = new Set(schemes.length === 1 ? schemes[0] : []);
  const kept = pairs.filter((p) => !owned.has(p.name) && !SIGNED_PARAM.test(p.name) && !SIGNING_PARAM.test(p.name));
  return u.href.slice(0, q) + (kept.length ? "?" + kept.map((p) => p.raw).join("&") : "");
}

// Request headers that authorize a request without selecting what it reads. Any other may select.
const AUTH_HEADER = /^(authorization|x-api-key|x-amz-(date|security-token|content-sha256)|x-goog-(date|content-sha256)|x-ms-(date|version))$/i;

/** True when every header (a plain record, or null) only authorizes: none may select an object. */
export function onlyAuthorizes(headers) {
  return Object.keys(headers ?? {}).every((name) => AUTH_HEADER.test(name));
}

/**
 * True when a prepared (signed) request still reads exactly the object `logical` identifies: signing
 * added nothing but a signature, with the `keep` parameters of its scheme, and authorizing headers.
 */
export function readsObject(prepared, logical) {
  return objectUrl(prepared.url, undefined, new Set(queryPairs(String(logical)).map((p) => p.name))) === logical &&
    onlyAuthorizes(prepared.headers);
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
